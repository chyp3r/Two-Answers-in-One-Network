"""Embed every input part with E5-large or BGE-M3 into isolated outputs."""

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

from _pipeline_utils import BASE_DIR, ensure_dirs, parquet_parts, write_json


MODELS = {
    "e5_large": {
        "model_name": "intfloat/multilingual-e5-large",
        "prefix": "query: ",
        "root_name": "moltbook_e5_embeddings",
    },
    "bge_m3": {
        "model_name": "BAAI/bge-m3",
        "prefix": "",
        "root_name": "moltbook_bge_m3_embeddings",
    },
}


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(error)


def row_count(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def open_memmap(path: Path, shape: tuple[int, int], resume: bool) -> np.memmap:
    if path.exists():
        existing = np.load(path, mmap_mode="r+")
        if existing.shape != shape or existing.dtype != np.float32:
            raise ValueError(
                f"Existing output is {existing.shape}/{existing.dtype}; expected {shape}/float32"
            )
        return existing
    if resume:
        raise FileNotFoundError(f"--resume requested but output does not exist: {path}")
    return np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=shape)


def encode_single(
    model: SentenceTransformer,
    text: str,
    global_idx: int,
    content_id: object,
    oom_log: Path,
) -> np.ndarray:
    try:
        return model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].astype("float32")
    except BaseException as error:
        if not is_cuda_oom(error):
            raise
        clear_memory()
        append_jsonl(
            oom_log,
            {
                "row_idx": global_idx,
                "content_id": content_id,
                "text_length": len(text),
                "reason": "cuda_oom_at_batch_size_1",
            },
        )
        return np.zeros(1024, dtype=np.float32)


def encode_part(
    model: SentenceTransformer,
    frame: pd.DataFrame,
    output: np.memmap,
    offset: int,
    batch_size: int,
    prefix: str,
    oom_log: Path,
) -> None:
    texts = [prefix + value for value in frame["text"].astype("string").fillna("").tolist()]
    order = np.argsort(np.fromiter((len(value) for value in texts), dtype=np.int64))
    for batch_num, start in enumerate(
        tqdm(range(0, len(order), batch_size), desc="batches", leave=False)
    ):
        indices = order[start : start + batch_size]
        batch = [texts[idx] for idx in indices]
        try:
            vectors = model.encode(
                batch,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype("float32")
            if vectors.shape[1] != 1024 or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid embedding batch: shape={vectors.shape}")
            output[offset + indices] = vectors
        except BaseException as error:
            if not is_cuda_oom(error):
                raise
            clear_memory()
            for local_idx in indices:
                output[offset + local_idx] = encode_single(
                    model,
                    texts[local_idx],
                    offset + int(local_idx),
                    frame.iloc[local_idx].get("content_id"),
                    oom_log,
                )
        if batch_num % 100 == 0:
            output.flush()
    output.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=BASE_DIR / "inputs" / "embedding_inputs_all_parts",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit a full run without CUDA (not recommended for this dataset).",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    config = MODELS[args.model]
    output_root = args.output_root or BASE_DIR.parent / config["root_name"]
    text_dir = output_root / "text_level"
    index_dir = text_dir / "text_embedding_index_all_parts"
    logs_dir = output_root / "logs"
    ensure_dirs(
        output_root,
        text_dir,
        index_dir,
        output_root / "agent_level",
        output_root / "edge_features",
        logs_dir,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is unavailable. Install a CUDA-enabled PyTorch build before the full run, "
            "or explicitly pass --allow-cpu."
        )

    parts = parquet_parts(args.input_dir)
    if not parts:
        raise FileNotFoundError(f"No parquet parts found in {args.input_dir}")
    counts = [row_count(part) for part in parts]
    total_rows = sum(counts)
    output_path = text_dir / "text_embeddings_all.npy"
    oom_log = logs_dir / "oom_skipped_texts.jsonl"
    progress_log = logs_dir / "completed_parts.jsonl"

    started = time.time()
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    model = SentenceTransformer(
        config["model_name"], device=device, model_kwargs=model_kwargs
    )
    model.max_seq_length = args.max_seq_length
    if model.get_sentence_embedding_dimension() != 1024:
        raise ValueError(
            f"Expected 1024 dimensions, got {model.get_sentence_embedding_dimension()}"
        )
    embeddings = open_memmap(output_path, (total_rows, 1024), args.resume)

    offset = 0
    processed = []
    skipped = []
    for part_idx, (part, count) in enumerate(zip(parts, counts)):
        index_path = index_dir / f"part_{part_idx:05d}.parquet"
        if args.resume and index_path.exists():
            if row_count(index_path) != count:
                raise ValueError(f"Incomplete resume index: {index_path}")
            skipped.append(part.name)
            offset += count
            continue

        frame = pd.read_parquet(part)
        if "text" not in frame.columns or len(frame) != count:
            raise ValueError(f"Invalid input part: {part}")
        print(f"Embedding {part.name}: rows {offset}..{offset + count - 1}")
        encode_part(
            model, frame, embeddings, offset, args.batch_size, config["prefix"], oom_log
        )
        index = frame.drop(columns=["text"]).copy()
        index.insert(0, "row_idx", np.arange(offset, offset + count, dtype=np.int64))
        index.to_parquet(index_path, index=False)
        processed.append(part.name)
        append_jsonl(
            progress_log,
            {"part": part.name, "rows": count, "completed_at": pd.Timestamp.now(tz="UTC")},
        )
        offset += count
        del frame, index
        clear_memory()

    summary = {
        "model_key": args.model,
        "model_name": config["model_name"],
        "text_prefix": config["prefix"],
        "device": device,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "dtype_on_disk": "float32",
        "embedding_dim": 1024,
        "total_rows": total_rows,
        "input_parts": len(parts),
        "processed_parts": processed,
        "resume_parts_skipped": skipped,
        "embeddings_path": output_path,
        "index_dir": index_dir,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    write_json(logs_dir / "embedding_run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
