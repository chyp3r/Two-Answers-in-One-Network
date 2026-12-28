"""Build RAM-safe text embedding input parquet parts from data/content.parquet."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _pipeline_utils import BASE_DIR, DATA_DIR, LOG_DIR, ensure_dirs, write_json


FIXED_COLUMN_MAPPING = {
    "content_id": "content_id",
    "source_id": "content_id",
    "type": "type",
    "author_id": "author_id",
    "text": "text",
    "created_at": "created_at",
    "parent_post_id": "root_post_id",
    "parent_comment_id": "parent_id",
    "reply_to_author_id": None,
    "submolt": "submolt",
}


def detect_columns(names: list[str]) -> dict:
    """Use the inspected content.parquet schema and fail clearly if it changes."""
    available = set(names)
    required = {value for value in FIXED_COLUMN_MAPPING.values() if value is not None}
    missing = sorted(required.difference(available))
    if missing:
        raise ValueError(
            "content.parquet is missing expected column(s): "
            f"{missing}. Available columns: {names}"
        )
    return FIXED_COLUMN_MAPPING.copy()


def clean_text(value) -> str:
    """Normalize missing values and surrounding whitespace."""
    if pd.isna(value):
        return ""
    return str(value).strip()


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

    keep = pd.Series(True, index=frame.index)
    if start_at is not None:
        keep &= frame["created_at"] >= start_at
    if end_at is not None:
        keep &= frame["created_at"] < end_at
    return frame.loc[keep].copy()


def build_output_frame(df: pd.DataFrame, mapping: dict, phase: str) -> pd.DataFrame:
    """Convert one input chunk into the standardized embedding input schema."""
    out = pd.DataFrame()
    out["content_id"] = df[mapping["content_id"]]
    source_col = mapping.get("source_id") or mapping["content_id"]
    out["source_id"] = df[source_col]

    if mapping.get("type"):
        out["type"] = df[mapping["type"]].astype("string").fillna("unknown")
    else:
        out["type"] = "unknown"

    out["author_id"] = df[mapping["author_id"]]
    out["created_at"] = pd.to_datetime(df[mapping["created_at"]], errors="coerce", utc=True)
    out["phase"] = phase

    text = df[mapping["text"]].map(clean_text)
    out["text"] = text.astype("string")

    optional_cols = [
        "parent_post_id",
        "parent_comment_id",
        "reply_to_author_id",
        "submolt",
    ]
    for name in optional_cols:
        source = mapping.get(name)
        out[name] = df[source] if source else pd.NA

    out = out.dropna(subset=["author_id", "created_at"])
    out["text"] = out["text"].astype("string").fillna("").str.strip()
    out = out[out["text"].str.len() >= 3]

    return out[
        [
            "content_id",
            "source_id",
            "type",
            "author_id",
            "text",
            "created_at",
            "phase",
            "parent_post_id",
            "parent_comment_id",
            "reply_to_author_id",
            "submolt",
        ]
    ]


def write_part(frame: pd.DataFrame, output_dir: Path, part_idx: int) -> Path:
    """Write one parquet part and return its path."""
    path = output_dir / f"part_{part_idx:05d}.parquet"
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, path, compression="snappy")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content-path", type=Path, default=DATA_DIR / "content.parquet")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "inputs" / "embedding_inputs_all_parts",
    )
    parser.add_argument("--logs-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--rows-per-part", type=int, default=100_000)
    parser.add_argument("--read-batch-size", type=int, default=50_000)
    parser.add_argument("--max-tracked-authors", type=int, default=2_000_000)
    parser.add_argument("--phase", type=str, default="all")
    parser.add_argument(
        "--start-at",
        type=str,
        default=None,
        help="Optional inclusive UTC lower bound for created_at, e.g. 2026-02-22.",
    )
    parser.add_argument(
        "--end-at",
        type=str,
        default=None,
        help="Optional exclusive UTC upper bound for created_at, e.g. 2026-02-22.",
    )
    args = parser.parse_args()

    if not args.content_path.exists():
        raise FileNotFoundError(f"Missing input parquet: {args.content_path}")
    ensure_dirs(args.output_dir, args.logs_dir)

    parquet_file = pq.ParquetFile(args.content_path)
    mapping = detect_columns(parquet_file.schema_arrow.names)
    start_at = parse_utc_timestamp(args.start_at)
    end_at = parse_utc_timestamp(args.end_at)

    buffer: list[pd.DataFrame] = []
    buffered_rows = 0
    part_idx = 0
    total_rows = 0
    type_counts = Counter()
    author_ids: set[str] | None = set()
    date_min = None
    date_max = None
    part_paths: list[str] = []

    for batch in parquet_file.iter_batches(batch_size=args.read_batch_size):
        chunk = batch.to_pandas()
        out = build_output_frame(chunk, mapping, args.phase)
        out = filter_by_window(out, start_at, end_at)
        if out.empty:
            continue

        total_rows += len(out)
        type_counts.update(out["type"].astype("string").fillna("unknown").tolist())
        current_min = out["created_at"].min()
        current_max = out["created_at"].max()
        date_min = current_min if date_min is None else min(date_min, current_min)
        date_max = current_max if date_max is None else max(date_max, current_max)

        if author_ids is not None:
            author_ids.update(out["author_id"].astype("string").dropna().tolist())
            if len(author_ids) > args.max_tracked_authors:
                author_ids = None

        buffer.append(out)
        buffered_rows += len(out)

        while buffered_rows >= args.rows_per_part:
            combined = pd.concat(buffer, ignore_index=True)
            to_write = combined.iloc[: args.rows_per_part].copy()
            remainder = combined.iloc[args.rows_per_part :].copy()
            part_paths.append(str(write_part(to_write, args.output_dir, part_idx)))
            part_idx += 1
            buffer = [remainder] if not remainder.empty else []
            buffered_rows = len(remainder)

    if buffer:
        combined = pd.concat(buffer, ignore_index=True)
        if not combined.empty:
            part_paths.append(str(write_part(combined, args.output_dir, part_idx)))
            part_idx += 1

    summary = {
        "input": str(args.content_path),
        "output_dir": str(args.output_dir),
        "number_of_parts": part_idx,
        "total_rows": total_rows,
        "type_counts": dict(type_counts),
        "unique_author_count_estimate": None if author_ids is None else len(author_ids),
        "date_min": date_min,
        "date_max": date_max,
        "phase": args.phase,
        "start_at": start_at,
        "end_at": end_at,
        "used_column_mapping": mapping,
        "part_files": part_paths,
    }
    write_json(args.logs_dir / "embedding_input_parts_summary.json", summary)
    print(f"Wrote {part_idx} part(s), {total_rows} rows to {args.output_dir}")


if __name__ == "__main__":
    main()
