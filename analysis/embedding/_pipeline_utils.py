"""Shared helpers for the Moltbook Qwen embedding pipeline scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = BASE_DIR / "logs"


def ensure_dirs(*paths: Path) -> None:
    """Create directories used by a script."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def json_default(value):
    """JSON serializer for numpy, pandas, and pathlib scalar values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    """Write a UTF-8 JSON file with stable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=json_default)


def pick_col(names_or_df, candidates: Sequence[str], required: bool = True) -> str | None:
    """
    Pick the first matching column from a dataframe or a column-name sequence.

    Matching is case-insensitive, but the original column name is returned.
    """
    if hasattr(names_or_df, "columns"):
        names = list(names_or_df.columns)
    else:
        names = list(names_or_df)

    lower_to_original = {str(name).lower(): name for name in names}
    for candidate in candidates:
        hit = lower_to_original.get(candidate.lower())
        if hit is not None:
            return hit

    if required:
        raise ValueError(
            "Could not detect required column. "
            f"Candidates={list(candidates)}; available={names}"
        )
    return None


def parquet_parts(directory: Path) -> list[Path]:
    """Return sorted parquet part files from a directory."""
    return sorted(path for path in directory.glob("*.parquet") if path.is_file())


def require_files(paths: Iterable[Path]) -> None:
    """Fail clearly when required inputs are missing."""
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))
