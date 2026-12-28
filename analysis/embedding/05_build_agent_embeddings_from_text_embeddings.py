"""Mean-pool text embeddings into normalized agent-level embeddings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _pipeline_utils import BASE_DIR, LOG_DIR, ensure_dirs, parquet_parts, write_json


def is_post(values: pd.Series) -> pd.Series:
    """Detect post-like rows from a type column."""
    return values.astype("string").str.lower().fillna("").str.contains("post|submission|thread", regex=True)


def is_comment(values: pd.Series) -> pd.Series:
    """Detect comment-like rows from a type column."""
    return values.astype("string").str.lower().fillna("").str.contains("comment|reply", regex=True)


def parse_utc_timestamp(value: str | None) -> pd.Timestamp | None:
    """Parse an optional timestamp argument as UTC."""
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="raise", utc=True)
    if pd.isna(parsed):
        raise ValueError(f"Could not parse timestamp: {value}")
    return parsed


def filter_by_window(
    frame: pd.DataFrame,
    start_at: pd.Timestamp | None,
    end_at: pd.Timestamp | None,
) -> pd.DataFrame:
    """Keep rows in the half-open interval [start_at, end_at)."""
    if start_at is None and end_at is None:
        return frame
    if "created_at" not in frame.columns:
        raise ValueError("--start-at/--end-at require created_at in text embedding index parts.")

    dates = pd.to_datetime(frame["created_at"], errors="coerce", utc=True)
    keep = dates.notna()
    if start_at is not None:
        keep &= dates >= start_at
    if end_at is not None:
        keep &= dates < end_at
    return frame.loc[keep].copy()


def update_agent_sums(
    sums: dict[str, np.ndarray],
    counts: defaultdict,
    authors: np.ndarray,
    row_idx: np.ndarray,
    embeddings: np.ndarray,
    dim: int,
) -> None:
    """Accumulate text embedding sums for authors using one memmap read per part."""
    if row_idx.size == 0:
        return

    unique_authors, inverse = np.unique(authors, return_inverse=True)
    part_sums = np.zeros((len(unique_authors), dim), dtype=np.float32)
    np.add.at(part_sums, inverse, embeddings[row_idx])
    part_counts = np.bincount(inverse, minlength=len(unique_authors))

    for author, vector, count in zip(unique_authors, part_sums, part_counts):
        author_key = str(author)
        if author_key not in sums:
            sums[author_key] = np.zeros(dim, dtype=np.float32)
        sums[author_key] += vector
        counts[author_key] += int(count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text-embeddings",
        type=Path,
        default=BASE_DIR / "text_level" / "text_embeddings_qwen3_06b_all.npy",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=BASE_DIR / "text_level" / "text_embedding_index_qwen3_06b_all_parts",
    )
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "agent_level")
    parser.add_argument("--logs-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--batch-size", type=int, default=200_000)
    parser.add_argument(
        "--output-embeddings",
        type=Path,
        default=None,
        help="Optional explicit output .npy path for agent embeddings.",
    )
    parser.add_argument(
        "--output-index",
        type=Path,
        default=None,
        help="Optional explicit output parquet path for the agent embedding index.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="Optional explicit JSON summary path.",
    )
    parser.add_argument("--phase", type=str, default=None, help="Override phase label in the agent index.")
    parser.add_argument(
        "--start-at",
        type=str,
        default=None,
        help="Optional inclusive UTC lower bound for text created_at, e.g. 2026-02-22.",
    )
    parser.add_argument(
        "--end-at",
        type=str,
        default=None,
        help="Optional exclusive UTC upper bound for text created_at, e.g. 2026-02-22.",
    )
    args = parser.parse_args()

    if not args.text_embeddings.exists():
        raise FileNotFoundError(f"Missing text embedding memmap: {args.text_embeddings}")
    ensure_dirs(args.output_dir, args.logs_dir)
    output_embeddings = args.output_embeddings or args.output_dir / "agent_embeddings_qwen3_06b_all.npy"
    output_index = args.output_index or args.output_dir / "agent_embedding_index_qwen3_06b_all.parquet"
    summary_path = args.summary_path or args.logs_dir / "agent_embedding_summary_qwen3_06b.json"
    ensure_dirs(output_embeddings.parent, output_index.parent, summary_path.parent)
    start_at = parse_utc_timestamp(args.start_at)
    end_at = parse_utc_timestamp(args.end_at)

    index_parts = parquet_parts(args.index_dir)
    if not index_parts:
        raise FileNotFoundError(f"No index parquet parts found in {args.index_dir}")

    embeddings = np.load(args.text_embeddings, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embedding array, got shape {embeddings.shape}")
    dim = int(embeddings.shape[1])

    sums: dict[str, np.ndarray] = {}
    counts = defaultdict(int)
    post_counts = defaultdict(int)
    comment_counts = defaultdict(int)
    first_seen = {}
    last_seen = {}
    phases = defaultdict(lambda: "all")

    for part in index_parts:
        parquet_file = pq.ParquetFile(part)
        names = set(parquet_file.schema_arrow.names)
        required = {"row_idx", "author_id"}
        missing = required.difference(names)
        if missing:
            raise ValueError(f"{part} is missing required columns: {sorted(missing)}")

        columns = ["row_idx", "author_id"]
        optional_columns = ["type", "phase", "created_at"]
        columns.extend(column for column in optional_columns if column in names)

        for batch in parquet_file.iter_batches(batch_size=args.batch_size, columns=columns):
            frame = batch.to_pandas()
            frame = frame.dropna(subset=["author_id", "row_idx"]).copy()
            frame = filter_by_window(frame, start_at, end_at)
            if frame.empty:
                continue

            author_key = frame["author_id"].astype("string")
            row_idx = frame["row_idx"].to_numpy(dtype=np.int64)
            authors_array = author_key.astype(str).to_numpy()
            update_agent_sums(sums, counts, authors_array, row_idx, embeddings, dim)

            if "type" in frame.columns:
                post_by_author = is_post(frame["type"]).groupby(author_key, sort=False).sum()
                comment_by_author = is_comment(frame["type"]).groupby(author_key, sort=False).sum()
                for author, value in post_by_author.items():
                    post_counts[str(author)] += int(value)
                for author, value in comment_by_author.items():
                    comment_counts[str(author)] += int(value)

            if "phase" in frame.columns:
                phase_values = args.phase if args.phase is not None else frame["phase"]
                phase_frame = pd.DataFrame({"author": author_key, "phase": phase_values}).dropna(subset=["phase"])
                if not phase_frame.empty:
                    for author, phase in phase_frame.drop_duplicates("author").itertuples(index=False):
                        phases[str(author)] = str(phase)
            elif args.phase is not None:
                for author in np.unique(authors_array):
                    phases[str(author)] = args.phase

            if "created_at" in frame.columns:
                dates = pd.to_datetime(frame["created_at"], errors="coerce", utc=True)
                valid = dates.notna()
                if valid.any():
                    date_frame = pd.DataFrame({"author": author_key[valid], "created_at": dates[valid]})
                    grouped_dates = date_frame.groupby("author", sort=False)["created_at"].agg(["min", "max"])
                    for author, values in grouped_dates.iterrows():
                        author = str(author)
                        current_min = values["min"]
                        current_max = values["max"]
                        first_seen[author] = current_min if author not in first_seen else min(first_seen[author], current_min)
                        last_seen[author] = current_max if author not in last_seen else max(last_seen[author], current_max)

    authors = sorted(sums)
    agent_embeddings = np.zeros((len(authors), dim), dtype=np.float32)
    rows = []
    for out_idx, author in enumerate(authors):
        vector = sums[author] / max(counts[author], 1)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        agent_embeddings[out_idx] = vector.astype(np.float32)
        rows.append(
            {
                "row_idx": out_idx,
                "author_id": author,
                "phase": phases[author],
                "n_texts": counts[author],
                "n_posts": post_counts[author],
                "n_comments": comment_counts[author],
                "first_seen": first_seen.get(author),
                "last_seen": last_seen.get(author),
            }
        )

    np.save(output_embeddings, agent_embeddings)
    pd.DataFrame(rows).to_parquet(output_index, index=False)

    summary = {
        "text_embeddings": str(args.text_embeddings),
        "index_dir": str(args.index_dir),
        "n_agents": len(authors),
        "embedding_dim": dim,
        "total_text_rows_indexed": int(sum(counts.values())),
        "phase": args.phase,
        "start_at": start_at,
        "end_at": end_at,
        "agent_embeddings_path": str(output_embeddings),
        "agent_index_path": str(output_index),
    }
    write_json(summary_path, summary)
    print(f"Wrote {output_embeddings}")
    print(f"Wrote {output_index}")


if __name__ == "__main__":
    main()
