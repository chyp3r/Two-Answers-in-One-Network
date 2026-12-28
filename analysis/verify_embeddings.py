"""Check archived Qwen vectors against the deposited network and text vectors."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from semantic_decomposition.data import KEYS, PHASES, cosine_pairs


REPO = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_path(root, stored):
    """Resolve an archived filename through its portable embedding-root suffix."""
    parts = stored.replace("\\", "/").split("/")
    start = next(i for i, part in enumerate(parts) if part == root.name)
    return root.joinpath(*parts[start + 1:])


def verify_phase(root, phase, sample_agents):
    suffix = PHASES[phase]
    summary = read_json(root / "logs" / f"agent_embedding_summary_qwen3_06b_{suffix}.json")
    run = read_json(root / "logs" / "embedding_run_summary_qwen3_06b.json")
    vectors_path = archive_path(root, summary["agent_embeddings_path"])
    index_path = archive_path(root, summary["agent_index_path"])
    vectors = np.load(vectors_path, mmap_mode="r")
    index = pd.read_parquet(index_path).set_index("author_id")
    edges_path = REPO / "materials" / "results" / f"canonical_edges_{phase}.parquet"
    edges = pd.read_parquet(edges_path)
    left, right = [edges[key].map(index.row_idx) for key in KEYS]
    if left.isna().any() or right.isna().any():
        raise ValueError(f"Missing endpoint embedding in {phase}")
    actual = cosine_pairs(left.to_numpy(int), right.to_numpy(int), vectors)
    cosine_error = float(np.max(np.abs(actual - edges.semantic.to_numpy())))
    if cosine_error > 1e-10:
        raise ValueError(f"Canonical cosine mismatch in {phase}: {cosine_error}")

    text_path = archive_path(root, summary["text_embeddings"])
    if text_path != archive_path(root, run["embeddings_path"]):
        raise ValueError("Phase aggregation and text-run summary refer to different arrays")
    texts = np.load(text_path, mmap_mode="r")
    if texts.shape != (run["total_rows"], run["embedding_dim"]):
        raise ValueError("Text array shape disagrees with the archived run summary")

    # Sample across the activity distribution, including its two endpoints.
    ordered = index.sort_values(["n_texts", "row_idx"])
    positions = np.unique(np.linspace(0, len(ordered) - 1, sample_agents, dtype=int))
    chosen = ordered.iloc[positions]
    selected = set(chosen.index)
    sums = {author: np.zeros(texts.shape[1], np.float32) for author in selected}
    counts = defaultdict(int)
    zero_texts = 0
    norm_error = 0.0
    total_texts = 0
    parts = sorted(archive_path(root, summary["index_dir"]).glob("*.parquet"))
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(
            batch_size=50000, columns=["row_idx", "author_id", "created_at"]
        ):
            frame = batch.to_pandas()
            dates = pd.to_datetime(frame.created_at, utc=True)
            keep = dates.notna()
            if summary["start_at"]:
                keep &= dates >= pd.Timestamp(summary["start_at"])
            if summary["end_at"]:
                keep &= dates < pd.Timestamp(summary["end_at"])
            frame = frame.loc[keep].dropna(subset=["author_id", "row_idx"])
            total_texts += len(frame)
            frame = frame.loc[frame.author_id.isin(selected)]
            if frame.empty:
                continue
            values = np.asarray(texts[frame.row_idx.to_numpy(int)])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite text embedding in {phase}")
            norms = np.linalg.norm(values, axis=1)
            nonzero = norms > 0
            zero_texts += int((~nonzero).sum())
            if nonzero.any():
                norm_error = max(norm_error, float(abs(norms[nonzero] - 1).max()))
            for author, rows in frame.groupby("author_id", sort=False).indices.items():
                # Match float32 per-batch accumulation in the archived script.
                subtotal = np.zeros(texts.shape[1], dtype=np.float32)
                for value in values[rows]:
                    subtotal += value
                sums[author] += subtotal
                counts[author] += len(rows)

    errors = []
    for author, row in chosen.iterrows():
        if counts[author] != row.n_texts:
            raise ValueError(f"Text-count mismatch in {phase}")
        mean = sums[author] / counts[author]
        norm = np.linalg.norm(mean)
        if norm:
            mean /= norm
        errors.append(float(abs(mean - vectors[int(row.row_idx)]).max()))
    if total_texts != summary["total_text_rows_indexed"]:
        raise ValueError(f"Phase text population mismatch in {phase}")
    # Normalization was applied before float32 storage, at model precision.
    # Allow low-precision normalization error while checking aggregation tightly.
    if max(errors) > 2e-6 or norm_error > 0.01:
        raise ValueError(
            f"Embedding mismatch in {phase}: agent_error={max(errors)}, "
            f"text_norm_error={norm_error}"
        )
    return {
        "phase": phase,
        "edges_checked": len(edges),
        "canonical_edges_sha256": digest(edges_path),
        "max_abs_cosine_error": cosine_error,
        "phase_text_rows": total_texts,
        "phase_agents": len(index),
        "agents_reaggregated": len(chosen),
        "sampled_text_rows": sum(counts.values()),
        "sampled_zero_text_vectors": zero_texts,
        "max_sampled_text_norm_error": norm_error,
        "max_abs_agent_reaggregation_error": max(errors),
        "text_run_max_seq_length": run["max_seq_length"],
        "text_run_rows": run["total_rows"],
        "text_run_dimension": run["embedding_dim"],
        "status": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="Directory containing moltbook_qwen_embeddings/")
    parser.add_argument("--sample-agents", type=int, default=16)
    parser.add_argument("--output", type=Path,
                        default=REPO / "output" / "sscr_analysis" / "embedding_verification.json")
    args = parser.parse_args()
    if args.sample_agents < 1:
        parser.error("--sample-agents must be positive")
    args.output.unlink(missing_ok=True)
    root = args.archive / "moltbook_qwen_embeddings"
    results = []
    for phase in PHASES:
        result = verify_phase(root, phase, args.sample_agents)
        results.append(result)
        print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
