"""Immutable raw layer (Spec 01 §2): one Parquet file + manifest per run."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_raw_snapshot(
    raw: pl.DataFrame,
    *,
    raw_dir: Path,
    source: str,
    dataset: str,
    run_id: str,
    requests: list[dict[str, Any]],
) -> tuple[Path, str]:
    """Write ``raw`` to ``{raw_dir}/{source}/{dataset}/{run_id}.parquet`` plus a manifest.

    Files are created exclusively: an existing snapshot is never overwritten.

    Returns
    -------
    (path, sha256) of the Parquet file.
    """
    folder = raw_dir / source / dataset
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_id}.parquet"
    manifest_path = folder / f"{run_id}.manifest.json"
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f"raw snapshot {path} already exists")
    raw.write_parquet(path, statistics=False)
    digest = sha256_file(path)
    manifest = {
        "run_id": run_id,
        "source": source,
        "dataset": dataset,
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "requests": requests,
        "row_count": raw.height,
        "file": path.name,
        "sha256": digest,
    }
    with open(manifest_path, "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return path, digest
