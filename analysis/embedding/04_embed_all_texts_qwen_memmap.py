"""Embed all text input parts with Qwen3-Embedding-0.6B into a .npy memmap.

This script downloads/loads the model when run manually. Do not run it as part
of the scaffold generation step.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from _pipeline_utils import BASE_DIR, LOG_DIR, ensure_dirs, parquet_parts, write_json


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"


def parquet_row_count(path: Path) -> int:
    """Return parquet row count from metadata."""
    return pq.ParquetFile(path).metadata.num_rows


def is_cuda_oom(error: Exception) -> bool:
    """Return True for CUDA out-of-memory exceptions."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(error)


def clear_memory() -> None:
    """Release Python and CUDA memory between batches."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def append_jsonl(path: Path, payload: dict) -> None:
    """Append one JSON record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def get_embedding_dim(model: SentenceTransformer) -> int:
    """Get embedding dimension without depending on a long dataset row."""
    dim = model.get_sentence_embedding_dimension()
    if dim is not None:
        return int(dim)
    probe = model.encode(
        ["dimension probe"],
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return int(probe.shape[1])


def open_output_memmap(path: Path, shape: tuple[int, int], resume: bool) -> np.memmap:
    """Create or reopen the .npy memmap output."""
    if path.exists():
        existing = np.load(path, mmap_mode="r+")
        if existing.shape != shape:
            raise ValueError(f"Existing memmap shape {existing.shape} does not match expected {shape}.")
        return existing
    if resume:
        raise FileNotFoundError(f"--resume requested but embedding memmap is missing: {path}")
    return np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=shape)


def write_text_length_diagnostics(
    frame: pd.DataFrame,
    part: Path,
    row_offset: int,
    diagnostics_path: Path,
) -> None:
    """Log text length statistics for one parquet input part."""
    lengths = frame["text"].astype("string").fillna("").str.len()
    append_jsonl(
        diagnostics_path,
        {
            "part_file": str(part),
            "row_offset": row_offset,
            "rows": int(len(frame)),
            "max_text_character_length": int(lengths.max()) if len(lengths) else 0,
            "mean_text_character_length": float(lengths.mean()) if len(lengths) else 0.0,
            "texts_longer_than_5000_chars": int((lengths > 5000).sum()),
        },
    )


def encode_one_or_zero(
    model: SentenceTransformer,
    text: str,
    embedding_dim: int,
    row: pd.Series,
    global_row_idx: int,
    oom_log_path: Path,
) -> np.ndarray:
    """Encode one text, or log and return zeros if even batch_size=1 OOMs."""
    try:
        encoded = model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        return encoded[0]
    except Exception as error:
        if not is_cuda_oom(error):
            raise
        clear_memory()
        append_jsonl(
            oom_log_path,
            {
                "row_idx": global_row_idx,
                "content_id": row.get("content_id"),
                "text_length": len(text),
                "reason": "cuda_oom_at_batch_size_1",
            },
        )
        return np.zeros(embedding_dim, dtype=np.float32)


def encode_part(
    model: SentenceTransformer,
    frame: pd.DataFrame,
    embeddings: np.memmap,
    row_offset: int,
    batch_size: int,
    embedding_dim: int,
    oom_log_path: Path,
) -> None:
    """Encode one dataframe in small batches and write directly into the memmap."""
    texts = frame["text"].astype("string").fillna("").tolist()
    lengths = np.array([len(t) for t in texts])
    order = np.argsort(lengths)

    for batch_num, start in enumerate(tqdm(range(0, len(order), batch_size), desc="batches", leave=False)):
        batch_indices = order[start : start + batch_size]
        batch_texts = [texts[i] for i in batch_indices]

        try:
            batch_embeddings = model.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype("float32")

            embeddings[row_offset + batch_indices] = batch_embeddings
            del batch_embeddings

        except Exception as error:
            if not is_cuda_oom(error):
                raise
            clear_memory()
            for local_idx in batch_indices:
                embeddings[row_offset + local_idx] = encode_one_or_zero(
                    model=model,
                    text=texts[local_idx],
                    embedding_dim=embedding_dim,
                    row=frame.iloc[local_idx],
                    global_row_idx=row_offset + local_idx,
                    oom_log_path=oom_log_path,
                )

        if batch_num % 100 == 0:
            embeddings.flush()

    embeddings.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=BASE_DIR / "inputs" / "embedding_inputs_all_parts",
    )
    parser.add_argument(
        "--output-embeddings",
        type=Path,
        default=BASE_DIR / "text_level" / "text_embeddings_qwen3_06b_all.npy",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=BASE_DIR / "text_level" / "text_embedding_index_qwen3_06b_all_parts",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--logs-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    ensure_dirs(args.output_embeddings.parent, args.index_dir, args.logs_dir)
    parts = parquet_parts(args.input_dir)
    if not parts:
        raise FileNotFoundError(f"No parquet input parts found in {args.input_dir}")

    row_counts = {part.name: parquet_row_count(part) for part in parts}
    total_rows = sum(row_counts.values())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = args.max_seq_length
    embedding_dim = get_embedding_dim(model)

    print(f"device: {device}")
    print(f"batch_size: {args.batch_size}")
    print(f"max_seq_length: {args.max_seq_length}")
    print(f"model.max_seq_length: {model.max_seq_length}")

    embeddings = open_output_memmap(
        args.output_embeddings,
        shape=(total_rows, embedding_dim),
        resume=args.resume,
    )

    oom_log_path = args.logs_dir / "oom_skipped_texts_qwen3_06b.jsonl"
    diagnostics_path = args.logs_dir / "text_length_diagnostics.jsonl"
    completed_parts = []
    processed_parts = []
    row_offset = 0
    for part_idx, part in enumerate(parts):
        index_path = args.index_dir / f"part_{part_idx:05d}.parquet"
        part_rows = row_counts[part.name]
        if args.resume and index_path.exists():
            completed_parts.append(str(index_path))
            row_offset += part_rows
            continue

        frame = pd.read_parquet(part)
        if "text" not in frame.columns:
            raise ValueError(f"Input part is missing text column: {part}")
        if len(frame) != part_rows:
            raise ValueError(f"Metadata/data row count mismatch for {part}")

        write_text_length_diagnostics(frame, part, row_offset, diagnostics_path)
        print(f"Embedding {part.name}: rows {row_offset}..{row_offset + part_rows - 1}")
        encode_part(
            model=model,
            frame=frame,
            embeddings=embeddings,
            row_offset=row_offset,
            batch_size=args.batch_size,
            embedding_dim=embedding_dim,
            oom_log_path=oom_log_path,
        )

        index = frame.drop(columns=["text"]).copy()
        index.insert(0, "row_idx", np.arange(row_offset, row_offset + part_rows, dtype=np.int64))
        index.to_parquet(index_path, index=False)
        processed_parts.append(str(part))
        row_offset += part_rows

        del frame, index
        clear_memory()

    summary = {
        "model_name": MODEL_NAME,
        "device": device,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "model_max_seq_length": model.max_seq_length,
        "resume": args.resume,
        "input_dir": str(args.input_dir),
        "total_rows": total_rows,
        "embedding_dim": embedding_dim,
        "embeddings_path": str(args.output_embeddings),
        "index_dir": str(args.index_dir),
        "oom_log_path": str(oom_log_path),
        "text_length_diagnostics_path": str(diagnostics_path),
        "input_parts": len(parts),
        "processed_parts": processed_parts,
        "completed_parts_skipped": completed_parts,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    write_json(args.logs_dir / "embedding_run_summary_qwen3_06b.json", summary)
    print(f"Wrote embeddings memmap: {args.output_embeddings}")
    print(f"Wrote/updated index parts: {args.index_dir}")


if __name__ == "__main__":
    main()
