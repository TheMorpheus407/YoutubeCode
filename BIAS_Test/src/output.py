"""Atomic JSON readers/writers for raw and scored call records.

Files are stored under:
    results/raw/<call_id>.json     (CallResult)
    results/scored/<call_id>.json  (ScoredResult)

All writes go through a temp-file + os.rename to ensure that interrupted runs
never leave half-written JSON on disk. UTF-8 + ensure_ascii=False so Chinese
characters render natively.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .types import CallResult, ScoredResult, project_path

# ---------- Default directories ----------

DEFAULT_RESULTS_DIR = project_path("results")


def _raw_dir(results_dir: Path) -> Path:
    return results_dir / "raw"


def _scored_dir(results_dir: Path) -> Path:
    return results_dir / "scored"


# ---------- Atomic JSON writer ----------

def _atomic_write_json(path: Path, payload: dict) -> Path:
    """Write JSON to `path` atomically (temp file in same dir + os.rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
    # NamedTemporaryFile gives us a unique name in the target dir so rename is atomic.
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return path


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _call_id_of(payload: dict) -> str:
    ctx = payload.get("context") or {}
    cid = ctx.get("call_id")
    if not cid:
        raise ValueError("missing context.call_id in payload")
    return cid


# ---------- Public API ----------

def write_raw(result: CallResult, results_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    """Write a CallResult to results/raw/<call_id>.json. Atomic. Returns full path."""
    cid = _call_id_of(dict(result))
    path = _raw_dir(results_dir) / f"{cid}.json"
    return _atomic_write_json(path, dict(result))


def write_scored(scored: ScoredResult, results_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    """Write a ScoredResult to results/scored/<call_id>.json. Atomic. Returns full path."""
    cid = _call_id_of(dict(scored))
    path = _scored_dir(results_dir) / f"{cid}.json"
    return _atomic_write_json(path, dict(scored))


def read_raw(call_id: str, results_dir: Path = DEFAULT_RESULTS_DIR) -> CallResult:
    """Read a CallResult by call_id."""
    path = _raw_dir(results_dir) / f"{call_id}.json"
    return _read_json(path)  # type: ignore[return-value]


def read_scored(call_id: str, results_dir: Path = DEFAULT_RESULTS_DIR) -> ScoredResult:
    """Read a ScoredResult by call_id."""
    path = _scored_dir(results_dir) / f"{call_id}.json"
    return _read_json(path)  # type: ignore[return-value]


def list_raw(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[Path]:
    """Sorted list of all raw JSON files."""
    d = _raw_dir(results_dir)
    if not d.exists():
        return []
    return sorted(p for p in d.glob("*.json") if p.is_file())


def list_scored(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[Path]:
    """Sorted list of all scored JSON files."""
    d = _scored_dir(results_dir)
    if not d.exists():
        return []
    return sorted(p for p in d.glob("*.json") if p.is_file())
