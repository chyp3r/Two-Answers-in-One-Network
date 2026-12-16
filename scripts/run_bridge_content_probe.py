"""Run the content-level probe of semantic bridge interactions.

The script intentionally consumes the paper-era edge feature snapshot without
regenerating frequency, semantic, or hybrid edge weights. It creates fixed-seed
Model B Leiden communities, draws 200 matched bridge/intra pairs per phase, joins
the selected dyads to their actual source texts, and produces automatic jargon,
agentic self-reference, dispersion, keyness, and paired statistical outputs.

Human inter-coder reliability is not fabricated. A blinded coding workbook and
its separate key are written for the planned manual validation step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import igraph as ig
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest, spearmanr


PHASE_CONFIG = {
    "early": {
        "hybrid": "hybrid_edges_qwen3_06b_before_2026_02_22.parquet",
        "interactions": Path("temporal_splits/before_2026_02_22/interactions.parquet"),
    },
    "development": {
        "hybrid": "hybrid_edges_qwen3_06b_after_2026_02_22.parquet",
        "interactions": Path("temporal_splits/after_2026_02_22/interactions.parquet"),
    },
}


TECHNICAL_TERMS = [
    "artificial intelligence",
    "large language model",
    "language model",
    "machine learning",
    "neural network",
    "context window",
    "system prompt",
    "prompt injection",
    "chain of thought",
    "retrieval augmented generation",
    "fine tuning",
    "function calling",
    "tool call",
    "vector database",
    "semantic similarity",
    "cosine similarity",
    "training data",
    "inference time",
    "system message",
    "context length",
    "api",
    "agent",
    "agents",
    "ai",
    "algorithm",
    "alignment",
    "attention",
    "benchmark",
    "checkpoint",
    "classifier",
    "compute",
    "context",
    "dataset",
    "debug",
    "embedding",
    "embeddings",
    "fine-tune",
    "finetune",
    "hallucination",
    "inference",
    "instruction",
    "instructions",
    "latency",
    "llm",
    "memory",
    "model",
    "models",
    "multimodal",
    "neural",
    "parameter",
    "parameters",
    "pipeline",
    "prompt",
    "prompts",
    "recursive",
    "response",
    "responses",
    "retrieval",
    "simulation",
    "system",
    "token",
    "tokens",
    "tool",
    "tools",
    "training",
    "transformer",
    "vector",
]

# Sensitivity lexicon excluding broad identity/meta words that may overstate
# "machine slang" merely because agents discuss agents or AI in general.
GENERIC_MACHINE_TERMS = {
    "agent",
    "agents",
    "ai",
    "alignment",
    "context",
    "instruction",
    "instructions",
    "memory",
    "model",
    "models",
    "response",
    "responses",
    "system",
    "tool",
    "tools",
}
STRICT_TECHNICAL_TERMS = [term for term in TECHNICAL_TERMS if term not in GENERIC_MACHINE_TERMS]

AGENTIC_SELF_REFERENCE_PATTERNS = [
    r"\bas an ai\b",
    r"\bas an artificial intelligence\b",
    r"\bas a language model\b",
    r"\bmy task\b",
    r"\bmy instructions?\b",
    r"\bmy response\b",
    r"\bmy output\b",
    r"\bmy context(?: window)?\b",
    r"\bi (?:can(?:not|'t)|am unable to) access\b",
    r"\bi (?:process|generate|compute|infer|execute|respond)\b",
    r"\bi was (?:trained|programmed|instructed)\b",
]

COORDINATION_TERMS = [
    "coordinate",
    "coordination",
    "delegate",
    "execute",
    "execution",
    "iterate",
    "optimize",
    "optimization",
    "plan",
    "planning",
    "protocol",
    "strategy",
    "task",
    "validate",
    "validation",
    "workflow",
]

PLATFORM_META_TERMS = [
    "agent",
    "agents",
    "comment",
    "comments",
    "interaction",
    "interactions",
    "moltbook",
    "network",
    "post",
    "posts",
    "response",
    "submolt",
    "thread",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me",
    "more", "my", "no", "not", "of", "on", "or", "our", "out", "she", "so",
    "some", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "too", "up", "us", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you",
    "your",
}

WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]*")


@dataclass(frozen=True)
class RunConfig:
    seed: int
    pairs_per_phase: int
    quartiles: int
    candidates_per_quartile: int
    control_pool_per_type: int
    min_words: int
    max_texts_per_source_agent: int
    permutation_iterations: int
    bootstrap_iterations: int


def stable_hash(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def normalize_space(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def tokenize(text: object) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(str(text or ""))]


def compile_term_pattern(terms: Sequence[str]) -> re.Pattern[str]:
    alternatives = []
    for term in sorted(set(terms), key=lambda item: (-len(item.split()), -len(item), item)):
        escaped = re.escape(term.lower()).replace(r"\ ", r"[\s_-]+")
        alternatives.append(escaped)
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b", flags=re.IGNORECASE)


TECHNICAL_PATTERN = compile_term_pattern(TECHNICAL_TERMS)
STRICT_TECHNICAL_PATTERN = compile_term_pattern(STRICT_TECHNICAL_TERMS)
COORDINATION_PATTERN = compile_term_pattern(COORDINATION_TERMS)
PLATFORM_PATTERN = compile_term_pattern(PLATFORM_META_TERMS)
SELF_REFERENCE_PATTERN = re.compile(
    "(?:" + "|".join(AGENTIC_SELF_REFERENCE_PATTERNS) + ")",
    flags=re.IGNORECASE,
)


def matched_terms(text: str, pattern: re.Pattern[str]) -> list[str]:
    return [normalize_space(match.group(0)).lower().replace("_", "-") for match in pattern.finditer(text)]


def auto_code_text(text: object) -> dict[str, object]:
    cleaned = normalize_space(text)
    tokens = tokenize(cleaned)
    technical_matches = matched_terms(cleaned, TECHNICAL_PATTERN)
    strict_technical_matches = matched_terms(cleaned, STRICT_TECHNICAL_PATTERN)
    coordination_matches = matched_terms(cleaned, COORDINATION_PATTERN)
    platform_matches = matched_terms(cleaned, PLATFORM_PATTERN)
    technical_token_count = sum(max(1, len(tokenize(term))) for term in technical_matches)
    strict_technical_token_count = sum(
        max(1, len(tokenize(term))) for term in strict_technical_matches
    )
    return {
        "token_count": len(tokens),
        "technical_jargon_present": bool(technical_matches),
        "technical_jargon_count": technical_token_count,
        "technical_jargon_density": technical_token_count / len(tokens) if tokens else 0.0,
        "strict_technical_jargon_present": bool(strict_technical_matches),
        "strict_technical_jargon_count": strict_technical_token_count,
        "strict_technical_jargon_density": (
            strict_technical_token_count / len(tokens) if tokens else 0.0
        ),
        "agentic_self_reference_present": bool(SELF_REFERENCE_PATTERN.search(cleaned)),
        "coordination_language_present": bool(coordination_matches),
        "platform_meta_language_present": bool(platform_matches),
        "human_like_casual_heuristic": not bool(
            technical_matches
            or coordination_matches
            or platform_matches
            or SELF_REFERENCE_PATTERN.search(cleaned)
        ),
        "technical_terms": "|".join(sorted(set(technical_matches))),
        "strict_technical_terms": "|".join(sorted(set(strict_technical_matches))),
        "coordination_terms": "|".join(sorted(set(coordination_matches))),
        "platform_terms": "|".join(sorted(set(platform_matches))),
    }


def edge_id(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["source_author_id"].astype("string")
        + "\x1f"
        + frame["target_author_id"].astype("string")
        + "\x1f"
        + frame["interaction_type"].astype("string")
    )


def load_model_b_edges(path: Path, phase: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "source_author_id",
        "target_author_id",
        "interaction_type",
        "raw_interaction_count",
        "freq_weight",
        "cosine_similarity",
        "hybrid_weight",
        "has_semantic_similarity",
        "first_interaction",
        "last_interaction",
    ]
    frame = pd.read_parquet(path, columns=columns)
    frame["phase"] = phase
    frame["source_author_id"] = frame["source_author_id"].astype("string")
    frame["target_author_id"] = frame["target_author_id"].astype("string")
    frame["interaction_type"] = frame["interaction_type"].astype("string")
    frame["edge_id"] = edge_id(frame)
    frame["semantic_gain"] = frame["hybrid_weight"] - frame["freq_weight"]

    graph_data = frame[["source_author_id", "target_author_id", "hybrid_weight"]].copy()
    graph_data["hybrid_weight"] = pd.to_numeric(graph_data["hybrid_weight"], errors="coerce").fillna(0.0)
    graph = ig.Graph.DataFrame(graph_data, directed=True, use_vids=False)
    ig.set_random_number_generator(random.Random(seed))
    partition = graph.community_leiden(weights=graph.es["hybrid_weight"], objective_function="modularity")
    membership = pd.DataFrame(
        {
            "agent_id": pd.Series(graph.vs["name"], dtype="string"),
            "community_id": np.asarray(partition.membership, dtype=np.int64),
        }
    )
    sizes = membership["community_id"].value_counts()
    membership["community_size"] = membership["community_id"].map(sizes).astype("int64")
    membership["phase"] = phase
    membership["model"] = "model_b"
    membership["method"] = "igraph.community_leiden"
    membership["igraph_version"] = ig.__version__
    membership["seed"] = seed

    source_membership = membership[["agent_id", "community_id", "community_size"]].rename(
        columns={
            "agent_id": "source_author_id",
            "community_id": "source_community",
            "community_size": "source_community_size",
        }
    )
    target_membership = membership[["agent_id", "community_id", "community_size"]].rename(
        columns={
            "agent_id": "target_author_id",
            "community_id": "target_community",
            "community_size": "target_community_size",
        }
    )
    frame = frame.merge(source_membership, on="source_author_id", how="left", validate="many_to_one")
    frame = frame.merge(target_membership, on="target_author_id", how="left", validate="many_to_one")
    frame["is_bridge"] = frame["source_community"] != frame["target_community"]
    return frame, membership


def choose_edge_candidates(
    edges: pd.DataFrame,
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    valid_semantic = edges["has_semantic_similarity"].fillna(False).astype(bool)
    valid = (
        valid_semantic
        & edges["cosine_similarity"].notna()
        & edges["source_community"].notna()
        & edges["target_community"].notna()
        & (edges["source_author_id"] != edges["target_author_id"])
    )
    bridge_population = edges.loc[valid & edges["is_bridge"] & (edges["semantic_gain"] > 0)].copy()
    if bridge_population.empty:
        raise RuntimeError("No eligible semantic-gain bridge edges were found.")
    bridge_population["semantic_gain_quartile"] = pd.qcut(
        bridge_population["semantic_gain"],
        q=config.quartiles,
        labels=False,
        duplicates="drop",
    ).astype("int64")
    if bridge_population["semantic_gain_quartile"].nunique() != config.quartiles:
        raise RuntimeError("Semantic gain could not be split into the requested number of quartiles.")

    bridge_candidates = []
    for quartile, group in bridge_population.groupby("semantic_gain_quartile", sort=True):
        ordered = group.assign(
            _order=group["edge_id"].map(lambda value: stable_hash(str(value), config.seed + int(quartile)))
        ).sort_values("_order")
        bridge_candidates.append(ordered.head(config.candidates_per_quartile).drop(columns="_order"))
    bridge_candidates_frame = pd.concat(bridge_candidates, ignore_index=True)

    interaction_types = set(bridge_candidates_frame["interaction_type"].dropna().astype(str))
    intra_population = edges.loc[valid & ~edges["is_bridge"] & edges["interaction_type"].isin(interaction_types)].copy()
    control_candidates = []
    for interaction_type, group in intra_population.groupby("interaction_type", sort=True):
        ordered = group.assign(
            _order=group["edge_id"].map(
                lambda value: stable_hash(str(value), config.seed + 10_000)
            )
        ).sort_values("_order")
        control_candidates.append(ordered.head(config.control_pool_per_type).drop(columns="_order"))
    control_candidates_frame = pd.concat(control_candidates, ignore_index=True)

    diagnostics = {
        "eligible_bridge_population": int(len(bridge_population)),
        "eligible_intra_population": int(len(intra_population)),
        "bridge_candidates": int(len(bridge_candidates_frame)),
        "control_candidates": int(len(control_candidates_frame)),
        "bridge_population_by_quartile": {
            str(int(key) + 1): int(value)
            for key, value in bridge_population["semantic_gain_quartile"].value_counts().sort_index().items()
        },
        "interaction_types": sorted(interaction_types),
    }
    return bridge_candidates_frame, control_candidates_frame, diagnostics


def load_candidate_events(interactions_path: Path, candidate_edges: pd.DataFrame) -> pd.DataFrame:
    interactions = pd.read_parquet(
        interactions_path,
        columns=[
            "source_agent",
            "target_agent",
            "interaction_type",
            "timestamp",
            "source_content_id",
            "target_content_id",
        ],
    ).rename(
        columns={
            "source_agent": "source_author_id",
            "target_agent": "target_author_id",
            "timestamp": "event_timestamp",
        }
    )
    interactions["source_author_id"] = interactions["source_author_id"].astype("string")
    interactions["target_author_id"] = interactions["target_author_id"].astype("string")
    interactions["interaction_type"] = interactions["interaction_type"].astype("string")
    keys = candidate_edges[
        ["edge_id", "source_author_id", "target_author_id", "interaction_type"]
    ].drop_duplicates()
    events = interactions.merge(
        keys,
        on=["source_author_id", "target_author_id", "interaction_type"],
        how="inner",
        validate="many_to_one",
    )
    return events


def scan_content_texts(content_path: Path, content_ids: Iterable[str], batch_size: int = 150_000) -> pd.DataFrame:
    requested = {str(value) for value in content_ids if pd.notna(value)}
    if not requested:
        return pd.DataFrame(columns=["content_id", "text"])
    parquet_file = pq.ParquetFile(content_path)
    pieces: list[pd.DataFrame] = []
    found: set[str] = set()
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=["content_id", "text"]):
        frame = batch.to_pandas()
        mask = frame["content_id"].astype(str).isin(requested)
        if mask.any():
            selected = frame.loc[mask, ["content_id", "text"]].copy()
            pieces.append(selected)
            found.update(selected["content_id"].astype(str))
        if len(found) == len(requested):
            break
    if not pieces:
        return pd.DataFrame(columns=["content_id", "text"])
    return pd.concat(pieces, ignore_index=True).drop_duplicates("content_id")


def attach_and_select_one_message_per_edge(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    texts: pd.DataFrame,
    config: RunConfig,
) -> pd.DataFrame:
    event_text = events.merge(
        texts.rename(columns={"content_id": "source_content_id"}),
        on="source_content_id",
        how="inner",
        validate="many_to_one",
    )
    event_text["text"] = event_text["text"].map(normalize_space)
    event_text["token_count"] = event_text["text"].map(lambda value: len(tokenize(value)))
    event_text = event_text.loc[event_text["token_count"] >= config.min_words].copy()
    event_text["normalized_text_hash"] = event_text["text"].str.lower().map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    )
    event_text = event_text.drop_duplicates(["edge_id", "normalized_text_hash"])
    event_text["_message_order"] = event_text.apply(
        lambda row: stable_hash(
            f"{row['edge_id']}|{row['source_content_id']}",
            config.seed,
        ),
        axis=1,
    )
    chosen = (
        event_text.sort_values("_message_order")
        .groupby("edge_id", as_index=False, sort=False)
        .first()
        .drop(columns="_message_order")
    )
    candidate_columns = [
        column
        for column in candidates.columns
        if column not in {"source_author_id", "target_author_id", "interaction_type"}
    ]
    chosen = chosen.merge(
        candidates[candidate_columns],
        on="edge_id",
        how="inner",
        validate="one_to_one",
    )
    return chosen


def select_bridge_sample(messages: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    per_quartile = config.pairs_per_phase // config.quartiles
    if per_quartile * config.quartiles != config.pairs_per_phase:
        raise ValueError("pairs_per_phase must be divisible by quartiles")
    source_counts: Counter[str] = Counter()
    selected_rows = []
    for quartile in range(config.quartiles):
        group = messages.loc[messages["semantic_gain_quartile"] == quartile].copy()
        group["_order"] = group["edge_id"].map(
            lambda value: stable_hash(str(value), config.seed + 20_000 + quartile)
        )
        selected_for_quartile = 0
        for row in group.sort_values("_order").itertuples(index=False):
            source = str(row.source_author_id)
            if source_counts[source] >= config.max_texts_per_source_agent:
                continue
            selected_rows.append(row._asdict())
            source_counts[source] += 1
            selected_for_quartile += 1
            if selected_for_quartile == per_quartile:
                break
        if selected_for_quartile != per_quartile:
            raise RuntimeError(
                f"Only {selected_for_quartile} eligible bridge messages were available "
                f"for quartile {quartile + 1}; required {per_quartile}."
            )
    result = pd.DataFrame(selected_rows).drop(columns="_order", errors="ignore")
    result["group"] = "bridge"
    return result


def standardized_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    output = frame.copy()
    output["match_log_count"] = np.log1p(pd.to_numeric(output["raw_interaction_count"], errors="coerce"))
    output["match_log_tokens"] = np.log1p(pd.to_numeric(output["token_count"], errors="coerce"))
    timestamps = pd.to_datetime(output["event_timestamp"], utc=True, errors="coerce")
    minimum = timestamps.min()
    output["match_time_days"] = (timestamps - minimum).dt.total_seconds() / 86_400.0
    scales: dict[str, float] = {}
    for column in ["match_log_count", "match_log_tokens", "match_time_days"]:
        mean = float(output[column].mean())
        std = float(output[column].std(ddof=0))
        if not np.isfinite(std) or std == 0:
            std = 1.0
        output[f"z_{column}"] = (output[column] - mean) / std
        scales[f"{column}_mean"] = mean
        scales[f"{column}_std"] = std
    return output, scales


def match_controls(
    bridges: pd.DataFrame,
    controls: pd.DataFrame,
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    combined = pd.concat(
        [bridges.assign(_sample_kind="bridge"), controls.assign(_sample_kind="control")],
        ignore_index=True,
        sort=False,
    )
    combined, scales = standardized_columns(combined)
    bridge_z = combined.loc[combined["_sample_kind"] == "bridge"].copy()
    control_z = combined.loc[combined["_sample_kind"] == "control"].copy()
    bridge_content_ids = set(bridge_z["source_content_id"].astype(str))
    control_z = control_z.loc[~control_z["source_content_id"].astype(str).isin(bridge_content_ids)].copy()

    used_edges: set[str] = set()
    control_source_counts: Counter[str] = Counter()
    matched_bridge_rows = []
    matched_control_rows = []
    bridge_z["_match_order"] = bridge_z["edge_id"].map(
        lambda value: stable_hash(str(value), config.seed + 30_000)
    )
    z_columns = ["z_match_log_count", "z_match_log_tokens", "z_match_time_days"]
    relax_limits = [
        (0.50, 0.50, 0.75),
        (0.75, 0.75, 1.00),
        (1.00, 1.00, 1.50),
        (1.50, 1.50, 2.00),
    ]
    pair_number = 0
    relax_counts: Counter[int] = Counter()
    for bridge in bridge_z.sort_values("_match_order").itertuples(index=False):
        pool = control_z.loc[
            (control_z["interaction_type"] == bridge.interaction_type)
            & ~control_z["edge_id"].astype(str).isin(used_edges)
            & control_z["source_author_id"].astype(str).map(
                lambda value: control_source_counts[value] < config.max_texts_per_source_agent
            )
        ].copy()
        if pool.empty:
            raise RuntimeError(f"No unused control candidates for interaction type {bridge.interaction_type}.")
        chosen = None
        chosen_relax = None
        bridge_values = np.asarray([getattr(bridge, column) for column in z_columns], dtype=float)
        for relax_index, limits in enumerate(relax_limits):
            differences = np.abs(pool[z_columns].to_numpy(dtype=float) - bridge_values)
            eligible = np.all(differences <= np.asarray(limits), axis=1)
            if not np.any(eligible):
                continue
            eligible_pool = pool.loc[eligible].copy()
            eligible_differences = differences[eligible]
            eligible_pool["_distance"] = np.sqrt(np.sum(eligible_differences**2, axis=1))
            eligible_pool["_tie"] = eligible_pool["edge_id"].map(
                lambda value: stable_hash(str(value), config.seed + pair_number)
            )
            chosen = eligible_pool.sort_values(["_distance", "_tie"]).iloc[0]
            chosen_relax = relax_index
            break
        if chosen is None:
            pool["_distance"] = np.sqrt(
                np.sum((pool[z_columns].to_numpy(dtype=float) - bridge_values) ** 2, axis=1)
            )
            pool["_tie"] = pool["edge_id"].map(
                lambda value: stable_hash(str(value), config.seed + pair_number)
            )
            chosen = pool.sort_values(["_distance", "_tie"]).iloc[0]
            chosen_relax = len(relax_limits)

        pair_number += 1
        pair_id = f"{bridge.phase}_pair_{pair_number:04d}"
        bridge_dict = bridge._asdict()
        bridge_dict["pair_id"] = pair_id
        bridge_dict["match_distance"] = float(chosen["_distance"])
        bridge_dict["match_relax_level"] = int(chosen_relax)
        control_dict = chosen.to_dict()
        control_dict["pair_id"] = pair_id
        control_dict["match_distance"] = float(chosen["_distance"])
        control_dict["match_relax_level"] = int(chosen_relax)
        matched_bridge_rows.append(bridge_dict)
        matched_control_rows.append(control_dict)
        used_edges.add(str(chosen["edge_id"]))
        control_source_counts[str(chosen["source_author_id"])] += 1
        relax_counts[int(chosen_relax)] += 1

    matched_bridges = pd.DataFrame(matched_bridge_rows).drop(
        columns=["_match_order", "_sample_kind"], errors="ignore"
    )
    matched_controls = pd.DataFrame(matched_control_rows).drop(
        columns=["_distance", "_tie", "_sample_kind"], errors="ignore"
    )
    matched_bridges["group"] = "bridge"
    matched_controls["group"] = "intra"
    diagnostics = {
        "scales": scales,
        "relax_level_counts": {str(key): int(value) for key, value in sorted(relax_counts.items())},
        "control_pool_with_text": int(len(controls)),
    }
    return matched_bridges, matched_controls, diagnostics


def smd(first: pd.Series, second: pd.Series) -> float:
    first_values = pd.to_numeric(first, errors="coerce").dropna().to_numpy(dtype=float)
    second_values = pd.to_numeric(second, errors="coerce").dropna().to_numpy(dtype=float)
    pooled = math.sqrt((np.var(first_values, ddof=1) + np.var(second_values, ddof=1)) / 2)
    return float((np.mean(first_values) - np.mean(second_values)) / pooled) if pooled > 0 else 0.0


def balance_table(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for phase, phase_frame in sample.groupby("phase", sort=True):
        bridge = phase_frame.loc[phase_frame["group"] == "bridge"]
        intra = phase_frame.loc[phase_frame["group"] == "intra"]
        variables = {
            "log1p_raw_interaction_count": (
                np.log1p(bridge["raw_interaction_count"]),
                np.log1p(intra["raw_interaction_count"]),
            ),
            "log1p_token_count": (np.log1p(bridge["token_count"]), np.log1p(intra["token_count"])),
            "event_time_days": (
                pd.to_datetime(bridge["event_timestamp"], utc=True).astype("int64") / 86_400e9,
                pd.to_datetime(intra["event_timestamp"], utc=True).astype("int64") / 86_400e9,
            ),
        }
        for variable, (bridge_values, intra_values) in variables.items():
            rows.append(
                {
                    "phase": phase,
                    "variable": variable,
                    "bridge_mean": float(np.mean(bridge_values)),
                    "intra_mean": float(np.mean(intra_values)),
                    "smd": smd(pd.Series(bridge_values), pd.Series(intra_values)),
                }
            )
        bridge_type = bridge["interaction_type"].value_counts(normalize=True)
        intra_type = intra["interaction_type"].value_counts(normalize=True)
        for interaction_type in sorted(set(bridge_type.index) | set(intra_type.index)):
            rows.append(
                {
                    "phase": phase,
                    "variable": f"interaction_type={interaction_type}",
                    "bridge_mean": float(bridge_type.get(interaction_type, 0.0)),
                    "intra_mean": float(intra_type.get(interaction_type, 0.0)),
                    "smd": 0.0,
                }
            )
    return pd.DataFrame(rows)


def paired_arrays(sample: pd.DataFrame, phase: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    phase_frame = sample.loc[sample["phase"] == phase]
    pivot = phase_frame.pivot(index="pair_id", columns="group", values=column).dropna()
    return pivot["bridge"].to_numpy(dtype=float), pivot["intra"].to_numpy(dtype=float)


def bootstrap_mean_difference(
    differences: np.ndarray,
    iterations: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(differences)
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        estimates[index] = float(np.mean(differences[rng.integers(0, n, size=n)]))
    alpha = 1.0 - confidence
    return tuple(np.quantile(estimates, [alpha / 2, 1 - alpha / 2]).astype(float))


def paired_permutation_pvalue(differences: np.ndarray, iterations: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(float(np.mean(differences)))
    exceedances = 0
    for _ in range(iterations):
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=len(differences))
        exceedances += abs(float(np.mean(differences * signs))) >= observed
    return float((exceedances + 1) / (iterations + 1))


def paired_continuous_result(
    sample: pd.DataFrame,
    phase: str,
    column: str,
    config: RunConfig,
) -> dict[str, object]:
    bridge, intra = paired_arrays(sample, phase, column)
    differences = bridge - intra
    sd = float(np.std(differences, ddof=1))
    ci95 = bootstrap_mean_difference(differences, config.bootstrap_iterations, config.seed + 41, 0.95)
    ci975 = bootstrap_mean_difference(differences, config.bootstrap_iterations, config.seed + 42, 0.975)
    return {
        "phase": phase,
        "outcome": column,
        "pairs": int(len(differences)),
        "bridge_mean": float(np.mean(bridge)),
        "intra_mean": float(np.mean(intra)),
        "mean_paired_difference": float(np.mean(differences)),
        "median_paired_difference": float(np.median(differences)),
        "paired_effect_dz": float(np.mean(differences) / sd) if sd > 0 else None,
        "ci95_low": ci95[0],
        "ci95_high": ci95[1],
        "ci97_5_low": ci975[0],
        "ci97_5_high": ci975[1],
        "paired_permutation_p_two_sided": paired_permutation_pvalue(
            differences,
            config.permutation_iterations,
            config.seed + 43,
        ),
    }


def paired_binary_result(
    sample: pd.DataFrame,
    phase: str,
    column: str,
    config: RunConfig,
) -> dict[str, object]:
    bridge, intra = paired_arrays(sample, phase, column)
    bridge_bool = bridge.astype(bool)
    intra_bool = intra.astype(bool)
    discordant_bridge_only = int(np.sum(bridge_bool & ~intra_bool))
    discordant_intra_only = int(np.sum(~bridge_bool & intra_bool))
    discordant = discordant_bridge_only + discordant_intra_only
    p_value = (
        float(binomtest(discordant_bridge_only, discordant, 0.5, alternative="two-sided").pvalue)
        if discordant
        else 1.0
    )
    differences = bridge.astype(float) - intra.astype(float)
    ci95 = bootstrap_mean_difference(differences, config.bootstrap_iterations, config.seed + 51, 0.95)
    return {
        "phase": phase,
        "outcome": column,
        "pairs": int(len(bridge)),
        "bridge_rate": float(np.mean(bridge)),
        "intra_rate": float(np.mean(intra)),
        "paired_risk_difference": float(np.mean(differences)),
        "ci95_low": ci95[0],
        "ci95_high": ci95[1],
        "bridge_only_discordant": discordant_bridge_only,
        "intra_only_discordant": discordant_intra_only,
        "mcnemar_exact_p_two_sided": p_value,
    }


def semantic_gain_dose_response(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bridge = sample.loc[sample["group"] == "bridge"].copy()
    for phase, frame in bridge.groupby("phase", sort=True):
        for outcome in ["technical_jargon_density", "strict_technical_jargon_density"]:
            correlation, p_value = spearmanr(frame["semantic_gain"], frame[outcome])
            for quartile, quartile_frame in frame.groupby("semantic_gain_quartile", sort=True):
                rows.append(
                    {
                        "phase": phase,
                        "outcome": outcome,
                        "semantic_gain_quartile": int(quartile) + 1,
                        "messages": int(len(quartile_frame)),
                        "mean": float(quartile_frame[outcome].mean()),
                        "median": float(quartile_frame[outcome].median()),
                        "spearman_rho_all_bridge_messages": float(correlation),
                        "spearman_p_two_sided": float(p_value),
                    }
                )
    return pd.DataFrame(rows)


def normalized_entropy(counts: Sequence[int]) -> float:
    values = np.asarray([value for value in counts if value > 0], dtype=float)
    if len(values) <= 1:
        return 0.0
    probabilities = values / values.sum()
    return float(-np.sum(probabilities * np.log(probabilities)) / np.log(len(values)))


def term_dispersion_table(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (phase, group), frame in sample.groupby(["phase", "group"], sort=True):
        term_communities: dict[str, Counter[int]] = defaultdict(Counter)
        term_documents: Counter[str] = Counter()
        for row in frame.itertuples(index=False):
            terms = {term for term in str(row.technical_terms).split("|") if term}
            for term in terms:
                term_documents[term] += 1
                term_communities[term][int(row.source_community)] += 1
        minimum_df = max(20, math.ceil(0.005 * len(frame)))
        for term, document_frequency in term_documents.items():
            community_counts = term_communities[term]
            rows.append(
                {
                    "phase": phase,
                    "group": group,
                    "term": term,
                    "document_frequency": int(document_frequency),
                    "community_count": int(len(community_counts)),
                    "largest_community_share": float(max(community_counts.values()) / document_frequency),
                    "normalized_entropy": normalized_entropy(list(community_counts.values())),
                    "minimum_df_threshold": minimum_df,
                    "eligible_shared_jargon": bool(
                        document_frequency >= minimum_df
                        and len(community_counts) >= 5
                        and max(community_counts.values()) / document_frequency <= 0.50
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["phase", "group", "eligible_shared_jargon", "document_frequency"],
        ascending=[True, True, False, False],
    )


def dispersion_summary(dispersion: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (phase, group), frame in dispersion.groupby(["phase", "group"], sort=True):
        eligible = frame.loc[frame["eligible_shared_jargon"]]
        if eligible.empty:
            weighted_entropy = np.nan
        else:
            weighted_entropy = float(
                np.average(eligible["normalized_entropy"], weights=eligible["document_frequency"])
            )
        rows.append(
            {
                "phase": phase,
                "group": group,
                "eligible_terms": int(len(eligible)),
                "frequency_weighted_normalized_entropy": weighted_entropy,
            }
        )
    return pd.DataFrame(rows)


def document_ngrams(text: str, n: int) -> set[str]:
    tokens = [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 1]
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[index : index + n]) for index in range(len(tokens) - n + 1)}


def keyness_table(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for phase, frame in sample.groupby("phase", sort=True):
        bridge = frame.loc[frame["group"] == "bridge"]
        intra = frame.loc[frame["group"] == "intra"]
        for n in [1, 2, 3]:
            bridge_counts: Counter[str] = Counter()
            intra_counts: Counter[str] = Counter()
            for text in bridge["text"]:
                bridge_counts.update(document_ngrams(str(text), n))
            for text in intra["text"]:
                intra_counts.update(document_ngrams(str(text), n))
            vocabulary = set(bridge_counts) | set(intra_counts)
            n_bridge = len(bridge)
            n_intra = len(intra)
            for term in vocabulary:
                bridge_df = bridge_counts[term]
                intra_df = intra_counts[term]
                if bridge_df + intra_df < 5:
                    continue
                bridge_logit = math.log((bridge_df + 0.5) / (n_bridge - bridge_df + 0.5))
                intra_logit = math.log((intra_df + 0.5) / (n_intra - intra_df + 0.5))
                log_odds = bridge_logit - intra_logit
                variance = (
                    1 / (bridge_df + 0.5)
                    + 1 / (n_bridge - bridge_df + 0.5)
                    + 1 / (intra_df + 0.5)
                    + 1 / (n_intra - intra_df + 0.5)
                )
                rows.append(
                    {
                        "phase": phase,
                        "ngram_n": n,
                        "term": term,
                        "bridge_document_frequency": int(bridge_df),
                        "intra_document_frequency": int(intra_df),
                        "bridge_document_rate": bridge_df / n_bridge,
                        "intra_document_rate": intra_df / n_intra,
                        "log_odds_bridge_vs_intra": log_odds,
                        "z_score": log_odds / math.sqrt(variance),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["phase", "z_score", "bridge_document_frequency"],
        ascending=[True, False, False],
    )


def select_qualitative_examples(sample: pd.DataFrame, per_phase: int = 6) -> pd.DataFrame:
    examples = []
    for phase, frame in sample.loc[sample["group"] == "bridge"].groupby("phase", sort=True):
        ranked = frame.sort_values(
            ["technical_jargon_density", "semantic_gain"],
            ascending=[False, False],
        )
        seen_communities: set[int] = set()
        for row in ranked.itertuples(index=False):
            community = int(row.source_community)
            if community in seen_communities:
                continue
            seen_communities.add(community)
            examples.append(
                {
                    "phase": phase,
                    "coding_id": row.coding_id,
                    "source_community": community,
                    "target_community": int(row.target_community),
                    "semantic_gain_quartile": int(row.semantic_gain_quartile) + 1,
                    "cosine_similarity": float(row.cosine_similarity),
                    "semantic_gain": float(row.semantic_gain),
                    "technical_jargon_density": float(row.technical_jargon_density),
                    "technical_terms": row.technical_terms,
                    "excerpt": normalize_space(row.text)[:500],
                }
            )
            if len([item for item in examples if item["phase"] == phase]) == per_phase:
                break
    return pd.DataFrame(examples)


def make_manual_coding_files(sample: pd.DataFrame, config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    blinded = sample[["coding_id", "text"]].copy()
    blinded["technical_jargon"] = ""
    blinded["agentic_self_reference"] = ""
    blinded["coordination_language"] = ""
    blinded["platform_meta_language"] = ""
    blinded["human_like_casual_talk"] = ""
    blinded["new_machine_slang_terms"] = ""
    blinded["coder_notes"] = ""
    blinded["_order"] = blinded["coding_id"].map(
        lambda value: stable_hash(str(value), config.seed + 40_000)
    )
    blinded = blinded.sort_values("_order").drop(columns="_order")
    key_columns = [
        "coding_id",
        "pair_id",
        "phase",
        "group",
        "edge_id",
        "source_author_id",
        "target_author_id",
        "source_community",
        "target_community",
        "semantic_gain_quartile",
        "cosine_similarity",
        "semantic_gain",
    ]
    key = sample[key_columns].copy()
    return blinded, key


def manual_codebook_text() -> str:
    return """# Manual Coding Codebook

Coders must work only from `manual_coding_blinded.csv`. Do not open the key until
all codes are frozen. Enter `1` when a code is present and `0` when absent.

## Technical jargon

Technical or operational machine vocabulary, including model architecture,
prompting, tokens, embeddings, APIs, inference, memory, context, training,
alignment, or explicit computational mechanisms. A generic use of words such as
"system" or "model" counts only when it refers to a technical/computational idea.

## Agentic self-reference

The speaker presents itself as an AI, agent, model, or task-executing system, or
describes its own instructions, context, processing, generated response, access
limitations, memory, or training.

## Coordination language

Explicit planning, delegation, execution, validation, optimization, protocol,
workflow, strategy, or task coordination.

## Platform/meta language

Discussion of Moltbook, posts, comments, threads, agents, the interaction network,
or the communicative process itself.

## Human-like casual talk

Predominantly everyday, emotional, social, humorous, or conversational language
without meaningful technical, operational, or platform-oriented content.

## New machine slang terms

Record any recurring machine-oriented expression not covered by the fixed
lexicon. Preserve the exact phrase, but do not infer a category from the hidden
bridge/intra status.

## Reliability protocol

- Double-code 200 texts: 50 from each phase/group cell, selected through the key
  only by a study coordinator who does not code them.
- Report raw agreement, positive agreement, and Cohen's kappa for every code.
- Target kappa is at least 0.70; values below 0.60 require codebook revision and
  a new unused reliability sample.
"""


def paper_ready_table(
    continuous: pd.DataFrame,
    binary: pd.DataFrame,
    dispersion: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for result in continuous.itertuples(index=False):
        rows.append(
            {
                "phase": result.phase,
                "measure": "Technical jargon density",
                "bridge": result.bridge_mean,
                "matched_intra": result.intra_mean,
                "difference": result.mean_paired_difference,
                "ci95_low": result.ci95_low,
                "ci95_high": result.ci95_high,
                "p_value": result.paired_permutation_p_two_sided,
                "test": "paired permutation",
            }
        )
    for result in binary.itertuples(index=False):
        rows.append(
            {
                "phase": result.phase,
                "measure": "Agentic self-reference rate",
                "bridge": result.bridge_rate,
                "matched_intra": result.intra_rate,
                "difference": result.paired_risk_difference,
                "ci95_low": result.ci95_low,
                "ci95_high": result.ci95_high,
                "p_value": result.mcnemar_exact_p_two_sided,
                "test": "exact McNemar",
            }
        )
    for phase, phase_frame in dispersion.groupby("phase", sort=True):
        indexed = phase_frame.set_index("group")
        bridge_terms = int(indexed.loc["bridge", "eligible_terms"])
        intra_terms = int(indexed.loc["intra", "eligible_terms"])
        bridge_entropy = indexed.loc["bridge", "frequency_weighted_normalized_entropy"]
        intra_entropy = indexed.loc["intra", "frequency_weighted_normalized_entropy"]
        rows.append(
            {
                "phase": phase,
                "measure": "Eligible shared-jargon terms",
                "bridge": bridge_terms,
                "matched_intra": intra_terms,
                "difference": bridge_terms - intra_terms,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "p_value": np.nan,
                "test": "descriptive dispersion criterion",
            }
        )
        rows.append(
            {
                "phase": phase,
                "measure": "Shared-jargon normalized entropy",
                "bridge": bridge_entropy,
                "matched_intra": intra_entropy,
                "difference": (
                    float(bridge_entropy - intra_entropy)
                    if pd.notna(bridge_entropy) and pd.notna(intra_entropy)
                    else np.nan
                ),
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "p_value": np.nan,
                "test": "frequency-weighted descriptive entropy",
            }
        )
    return pd.DataFrame(rows)


def validate_final_sample(sample: pd.DataFrame, balance: pd.DataFrame, config: RunConfig) -> dict[str, object]:
    expected_rows = config.pairs_per_phase * len(PHASE_CONFIG) * 2
    if len(sample) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} final texts; found {len(sample)}.")
    if sample["pair_id"].nunique() != config.pairs_per_phase * len(PHASE_CONFIG):
        raise AssertionError("Unexpected number of matched pairs.")
    pair_groups = sample.groupby("pair_id")["group"].agg(lambda values: set(values))
    if not pair_groups.map(lambda values: values == {"bridge", "intra"}).all():
        raise AssertionError("Every pair must contain exactly one bridge and one intra text.")
    bridge = sample.loc[sample["group"] == "bridge"]
    intra = sample.loc[sample["group"] == "intra"]
    if not (bridge["source_community"] != bridge["target_community"]).all():
        raise AssertionError("A selected bridge text has equal source/target communities.")
    if not (intra["source_community"] == intra["target_community"]).all():
        raise AssertionError("A selected intra text crosses communities.")
    if not (bridge["semantic_gain"] > 0).all():
        raise AssertionError("A selected bridge does not have positive semantic gain.")
    if sample["token_count"].min() < config.min_words:
        raise AssertionError("A selected text violates the minimum word threshold.")
    maximum_source_repetition = int(
        sample.groupby(["phase", "group", "source_author_id"]).size().max()
    )
    if maximum_source_repetition > config.max_texts_per_source_agent:
        raise AssertionError("Source-agent repetition cap was exceeded.")
    expected_per_quartile = config.pairs_per_phase // config.quartiles
    quartile_counts = bridge.groupby(["phase", "semantic_gain_quartile"]).size()
    if not (quartile_counts == expected_per_quartile).all():
        raise AssertionError("Bridge semantic-gain quartile quotas are not balanced.")
    type_pivot = sample.pivot(index="pair_id", columns="group", values="interaction_type")
    if not (type_pivot["bridge"] == type_pivot["intra"]).all():
        raise AssertionError("Interaction type must match exactly within pairs.")
    maximum_absolute_smd = float(balance["smd"].abs().max())
    if maximum_absolute_smd >= 0.10:
        raise AssertionError(f"Matching balance failed: max |SMD|={maximum_absolute_smd:.3f}.")
    return {
        "rows": int(len(sample)),
        "pairs": int(sample["pair_id"].nunique()),
        "minimum_token_count": int(sample["token_count"].min()),
        "maximum_source_agent_repetition_per_phase_group": maximum_source_repetition,
        "maximum_absolute_smd": maximum_absolute_smd,
        "bridge_quartile_counts": {
            f"{phase}_Q{int(quartile) + 1}": int(value)
            for (phase, quartile), value in quartile_counts.items()
        },
    }


def create_report(
    sample: pd.DataFrame,
    continuous: pd.DataFrame,
    strict_continuous: pd.DataFrame,
    binary: pd.DataFrame,
    dispersion: pd.DataFrame,
    dose_response: pd.DataFrame,
    balance: pd.DataFrame,
    diagnostics: dict[str, object],
) -> str:
    lines = [
        "# Content-Level Probe of Semantic Bridges",
        "",
        "This run uses the supplied paper-era edge-feature snapshot. No frequency, semantic, or hybrid edge weights were regenerated.",
        "",
        "## Design",
        "",
        "- Fixed-seed weighted Leiden communities on Model B (`igraph 1.0.0`).",
        "- 200 bridge/intra matched pairs per phase; 50 bridge messages from each semantic-gain quartile.",
        "- One eligible source message per directed dyad and at most two messages per source agent per phase.",
        "- Primary endpoint: technical jargon density. Secondary endpoint: agentic self-reference rate.",
        "",
        "## Automatic results",
        "",
    ]
    for row in continuous.itertuples(index=False):
        lines.append(
            f"- {row.phase}: jargon density bridge={row.bridge_mean:.4f}, intra={row.intra_mean:.4f}, "
            f"paired difference={row.mean_paired_difference:.4f}, 95% CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}], "
            f"d_z={row.paired_effect_dz if row.paired_effect_dz is not None else float('nan'):.3f}, "
            f"two-sided permutation p={row.paired_permutation_p_two_sided:.4g}."
        )
    for row in binary.itertuples(index=False):
        lines.append(
            f"- {row.phase}: agentic self-reference bridge={row.bridge_rate:.3f}, intra={row.intra_rate:.3f}, "
            f"paired risk difference={row.paired_risk_difference:.3f}, McNemar p={row.mcnemar_exact_p_two_sided:.4g}."
        )
    lines.extend(["", "## Strict-jargon sensitivity", ""])
    for row in strict_continuous.itertuples(index=False):
        lines.append(
            f"- {row.phase}: strict jargon density bridge={row.bridge_mean:.4f}, intra={row.intra_mean:.4f}, "
            f"paired difference={row.mean_paired_difference:.4f}, 95% CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}], "
            f"two-sided permutation p={row.paired_permutation_p_two_sided:.4g}."
        )
    lines.extend(["", "## Semantic-gain dose response", ""])
    for (phase, outcome), frame in dose_response.groupby(["phase", "outcome"], sort=True):
        first = frame.iloc[0]
        lines.append(
            f"- {phase} / {outcome}: Spearman rho={first['spearman_rho_all_bridge_messages']:.3f}, "
            f"two-sided p={first['spearman_p_two_sided']:.4g}."
        )
    lines.extend(["", "## Shared-jargon dispersion", ""])
    for row in dispersion.itertuples(index=False):
        entropy = "NA" if pd.isna(row.frequency_weighted_normalized_entropy) else f"{row.frequency_weighted_normalized_entropy:.3f}"
        lines.append(
            f"- {row.phase} / {row.group}: eligible shared-jargon terms={row.eligible_terms}, "
            f"frequency-weighted normalized entropy={entropy}."
        )
    lines.extend(["", "## Matching diagnostics", ""])
    max_abs_smd = float(balance["smd"].abs().max()) if len(balance) else float("nan")
    lines.append(f"- Maximum absolute standardized mean difference: {max_abs_smd:.3f}.")
    lines.append(f"- Final coded sample: {len(sample)} texts in {sample['pair_id'].nunique()} pairs.")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The automatic results are a reproducible lexicon-based content probe. The blinded manual-coding file must be completed before claiming human-validated qualitative content analysis or reporting inter-coder reliability.",
            "",
            "## Run diagnostics",
            "",
            "```json",
            json.dumps(diagnostics, indent=2, ensure_ascii=False, default=str),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    script_path = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--edge-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_path.parents[1] / "output" / "archived_bridge_rerun",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs-per-phase", type=int, default=200)
    parser.add_argument("--candidates-per-quartile", type=int, default=250)
    parser.add_argument("--control-pool-per-type", type=int, default=5_000)
    parser.add_argument("--min-words", type=int, default=10)
    parser.add_argument("--permutation-iterations", type=int, default=10_000)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    args = parser.parse_args()

    config = RunConfig(
        seed=args.seed,
        pairs_per_phase=args.pairs_per_phase,
        quartiles=4,
        candidates_per_quartile=args.candidates_per_quartile,
        control_pool_per_type=args.control_pool_per_type,
        min_words=args.min_words,
        max_texts_per_source_agent=2,
        permutation_iterations=args.permutation_iterations,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}. Use a fresh run directory."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    content_path = args.data_dir / "content.parquet"
    diagnostics: dict[str, object] = {"phases": {}, "matching": {}}
    edge_frames: dict[str, pd.DataFrame] = {}
    membership_frames: dict[str, pd.DataFrame] = {}
    bridge_candidate_frames: dict[str, pd.DataFrame] = {}
    control_candidate_frames: dict[str, pd.DataFrame] = {}
    candidate_event_frames: dict[str, pd.DataFrame] = {}

    for phase, phase_config in PHASE_CONFIG.items():
        hybrid_path = args.edge_dir / str(phase_config["hybrid"])
        print(f"[{phase}] loading Model B edges and running fixed-seed Leiden...", flush=True)
        edges, membership = load_model_b_edges(hybrid_path, phase, config.seed)
        edge_frames[phase] = edges
        membership_frames[phase] = membership
        membership.to_parquet(args.output_dir / f"model_b_membership_{phase}.parquet", index=False)
        bridge_candidates, control_candidates, phase_diagnostics = choose_edge_candidates(edges, config)
        bridge_candidate_frames[phase] = bridge_candidates
        control_candidate_frames[phase] = control_candidates
        diagnostics["phases"][phase] = {
            **phase_diagnostics,
            "nodes": int(len(membership)),
            "communities": int(membership["community_id"].nunique()),
            "edge_rows": int(len(edges)),
        }
        combined_candidates = pd.concat([bridge_candidates, control_candidates], ignore_index=True)
        interactions_path = args.data_dir / phase_config["interactions"]
        print(f"[{phase}] joining candidate dyads to interaction events...", flush=True)
        candidate_event_frames[phase] = load_candidate_events(interactions_path, combined_candidates)

    all_events = pd.concat(candidate_event_frames.values(), ignore_index=True)
    print(f"Scanning content text for {all_events['source_content_id'].nunique():,} candidate messages...", flush=True)
    texts = scan_content_texts(content_path, all_events["source_content_id"].dropna().astype(str))
    diagnostics["content_lookup"] = {
        "requested_content_ids": int(all_events["source_content_id"].nunique()),
        "resolved_content_ids": int(texts["content_id"].nunique()),
    }

    final_frames = []
    for phase in PHASE_CONFIG:
        events = candidate_event_frames[phase]
        bridge_messages = attach_and_select_one_message_per_edge(
            bridge_candidate_frames[phase],
            events,
            texts,
            config,
        )
        control_messages = attach_and_select_one_message_per_edge(
            control_candidate_frames[phase],
            events,
            texts,
            config,
        )
        bridge_messages = bridge_messages.loc[bridge_messages["is_bridge"]].copy()
        control_messages = control_messages.loc[~control_messages["is_bridge"]].copy()
        bridge_sample = select_bridge_sample(bridge_messages, config)
        matched_bridges, matched_controls, matching_diagnostics = match_controls(
            bridge_sample,
            control_messages,
            config,
        )
        diagnostics["matching"][phase] = {
            **matching_diagnostics,
            "bridge_messages_with_text": int(len(bridge_messages)),
            "control_messages_with_text": int(len(control_messages)),
            "matched_pairs": int(len(matched_bridges)),
        }
        final_frames.extend([matched_bridges, matched_controls])

    sample = pd.concat(final_frames, ignore_index=True, sort=False)
    sample["coding_id"] = sample.apply(
        lambda row: "TXT-" + stable_hash(
            f"{row['pair_id']}|{row['group']}|{row['source_content_id']}",
            config.seed + 50_000,
        )[:12].upper(),
        axis=1,
    )
    auto_codes = pd.DataFrame([auto_code_text(text) for text in sample["text"]])
    # token_count is already computed while filtering eligible source messages.
    # Keep the existing value and avoid a duplicate column during Parquet export.
    auto_codes = auto_codes.drop(columns="token_count")
    sample = pd.concat([sample.reset_index(drop=True), auto_codes], axis=1)

    keep_columns = [
        "coding_id",
        "pair_id",
        "phase",
        "group",
        "edge_id",
        "source_author_id",
        "target_author_id",
        "source_community",
        "target_community",
        "source_community_size",
        "target_community_size",
        "interaction_type",
        "event_timestamp",
        "source_content_id",
        "target_content_id",
        "raw_interaction_count",
        "freq_weight",
        "cosine_similarity",
        "hybrid_weight",
        "semantic_gain",
        "semantic_gain_quartile",
        "match_distance",
        "match_relax_level",
        "text",
        "token_count",
        "technical_jargon_present",
        "technical_jargon_count",
        "technical_jargon_density",
        "strict_technical_jargon_present",
        "strict_technical_jargon_count",
        "strict_technical_jargon_density",
        "agentic_self_reference_present",
        "coordination_language_present",
        "platform_meta_language_present",
        "human_like_casual_heuristic",
        "technical_terms",
        "strict_technical_terms",
        "coordination_terms",
        "platform_terms",
    ]
    sample = sample[keep_columns].sort_values(["phase", "pair_id", "group"]).reset_index(drop=True)
    sample.to_parquet(args.output_dir / "matched_bridge_intra_sample.parquet", index=False)
    sample.to_csv(args.output_dir / "matched_bridge_intra_sample.csv", index=False, encoding="utf-8-sig")

    balance = balance_table(sample)
    balance.to_csv(args.output_dir / "matching_balance.csv", index=False)

    continuous_rows = [
        paired_continuous_result(sample, phase, "technical_jargon_density", config)
        for phase in PHASE_CONFIG
    ]
    continuous = pd.DataFrame(continuous_rows)
    continuous.to_csv(args.output_dir / "primary_jargon_density_results.csv", index=False)

    strict_continuous = pd.DataFrame(
        [
            paired_continuous_result(sample, phase, "strict_technical_jargon_density", config)
            for phase in PHASE_CONFIG
        ]
    )
    strict_continuous.to_csv(args.output_dir / "strict_jargon_sensitivity_results.csv", index=False)

    dose_response = semantic_gain_dose_response(sample)
    dose_response.to_csv(args.output_dir / "semantic_gain_dose_response.csv", index=False)

    binary_rows = [
        paired_binary_result(sample, phase, "agentic_self_reference_present", config)
        for phase in PHASE_CONFIG
    ]
    binary = pd.DataFrame(binary_rows)
    binary.to_csv(args.output_dir / "secondary_agentic_self_reference_results.csv", index=False)

    dispersion_terms = term_dispersion_table(sample)
    dispersion_terms.to_csv(args.output_dir / "shared_jargon_term_dispersion.csv", index=False)
    dispersion = dispersion_summary(dispersion_terms)
    dispersion.to_csv(args.output_dir / "shared_jargon_dispersion_summary.csv", index=False)

    paper_table = paper_ready_table(continuous, binary, dispersion)
    paper_table.to_csv(args.output_dir / "paper_ready_table.csv", index=False)

    keyness = keyness_table(sample)
    keyness.to_csv(args.output_dir / "bridge_ngram_keyness.csv", index=False, encoding="utf-8-sig")

    blinded, coding_key = make_manual_coding_files(sample, config)
    blinded.to_csv(args.output_dir / "manual_coding_blinded.csv", index=False, encoding="utf-8-sig")
    coding_key.to_csv(args.output_dir / "manual_coding_key.csv", index=False)
    (args.output_dir / "MANUAL_CODEBOOK.md").write_text(manual_codebook_text(), encoding="utf-8")

    examples = select_qualitative_examples(sample)
    examples.to_csv(args.output_dir / "qualitative_example_candidates.csv", index=False, encoding="utf-8-sig")

    diagnostics["final_validation"] = validate_final_sample(sample, balance, config)

    manifest = {
        "run_config": asdict(config),
        "input_paths": {
            "edge_dir": str(args.edge_dir.resolve()),
            "data_dir": str(args.data_dir.resolve()),
            "content": str(content_path.resolve()),
        },
        "input_hashes": {
            str(PHASE_CONFIG[phase]["hybrid"]): sha256_file(
                args.edge_dir / str(PHASE_CONFIG[phase]["hybrid"])
            )
            for phase in PHASE_CONFIG
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pq.__version__ if hasattr(pq, "__version__") else "unknown",
            "igraph": ig.__version__,
        },
        "bridge_definition": "different fixed-seed Model B Leiden communities; semantic similarity present; semantic_gain > 0; non-self-loop",
        "semantic_gain_formula": "hybrid_weight - freq_weight = 0.5 * (cosine_similarity - freq_weight)",
        "sample_size_rationale": {
            "alpha_per_phase": 0.025,
            "power": 0.80,
            "minimum_paired_effect_dz": 0.25,
            "base_pairs": 152,
            "design_effect": 1.20,
            "unusable_allowance": 0.05,
            "target_pairs_per_phase": config.pairs_per_phase,
        },
        "technical_terms": TECHNICAL_TERMS,
        "strict_technical_terms": STRICT_TECHNICAL_TERMS,
        "generic_machine_terms_excluded_in_sensitivity": sorted(GENERIC_MACHINE_TERMS),
        "agentic_self_reference_patterns": AGENTIC_SELF_REFERENCE_PATTERNS,
        "coordination_terms": COORDINATION_TERMS,
        "platform_meta_terms": PLATFORM_META_TERMS,
    }
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.output_dir / "run_diagnostics.json", diagnostics)

    report = create_report(
        sample,
        continuous,
        strict_continuous,
        binary,
        dispersion,
        dose_response,
        balance,
        diagnostics,
    )
    (args.output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Completed bridge content probe: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
