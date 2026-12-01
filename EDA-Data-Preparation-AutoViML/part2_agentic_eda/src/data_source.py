"""Verified raw data loader for NYC Airbnb 2019 (reusing Part 1 raw archive)."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

PART2_DIR = Path(__file__).resolve().parent.parent
PART1_DIR = PART2_DIR.parent

AIRBNB_SOURCE: Dict[str, str] = {
    "dataset_name": "New York City Airbnb Open Data (2019)",
    "url": "https://www.kaggle.com/api/v1/datasets/download/dgomonov/new-york-city-airbnb-open-data",
    "page": "https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data",
    "member": "AB_NYC_2019.csv",
    "sha256": "b81bc9808ceaad9a95c8d05501f2a62dcc7d576d412489abc651edd5fa8945ee",
}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_archive_path(allow_download: bool = True) -> Tuple[Path, str]:
    """Locate the verified airbnb.zip archive, reusing Part 1's raw archive first.

    Returns
    -------
    tuple[Path, str]
        The archive path and provenance label (e.g. 'reused_part1_archive' or
        'local_part2_archive' or 'downloaded_fallback').
    """
    candidates = [
        (PART1_DIR / "data" / "raw" / "airbnb.zip", "reused_part1_archive"),
        (PART2_DIR / "data" / "raw" / "airbnb.zip", "local_part2_archive"),
    ]
    for path, source_label in candidates:
        if path.exists():
            actual_sha = compute_sha256(path)
            if actual_sha != AIRBNB_SOURCE["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch for {path}: expected {AIRBNB_SOURCE['sha256']}, got {actual_sha}"
                )
            return path, source_label

    if not allow_download:
        raise FileNotFoundError(
            "Raw archive airbnb.zip not found in Part 1 or Part 2 data/raw/ and allow_download=False."
        )

    dest = PART2_DIR / "data" / "raw" / "airbnb.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(".zip.tmp")
    urllib.request.urlretrieve(AIRBNB_SOURCE["url"], tmp_dest)
    actual_sha = compute_sha256(tmp_dest)
    if actual_sha != AIRBNB_SOURCE["sha256"]:
        tmp_dest.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded archive SHA-256 mismatch: expected {AIRBNB_SOURCE['sha256']}, got {actual_sha}"
        )
    tmp_dest.replace(dest)
    return dest, "downloaded_fallback"


def load_raw_airbnb(allow_download: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load unmodified AB_NYC_2019.csv directly from the SHA-verified zip archive."""
    archive_path, provenance = resolve_archive_path(allow_download=allow_download)
    member = AIRBNB_SOURCE["member"]
    with zipfile.ZipFile(archive_path, "r") as zf:
        if member not in zf.namelist():
            raise FileNotFoundError(f"Member {member!r} not found in {archive_path}")
        with zf.open(member) as f:
            df = pd.read_csv(f)

    # Store relative path when possible so serialized artifacts stay machine-independent.
    try:
        display_archive = str(archive_path.relative_to(PART1_DIR))
    except ValueError:
        display_archive = archive_path.name

    metadata: Dict[str, Any] = {
        "dataset_name": AIRBNB_SOURCE["dataset_name"],
        "source_page": AIRBNB_SOURCE["page"],
        "download_url": AIRBNB_SOURCE["url"],
        "archive_relative_to_assignment_root": display_archive,
        "archive_provenance": provenance,
        "archive_member": member,
        "expected_sha256": AIRBNB_SOURCE["sha256"],
        "verified_sha256": compute_sha256(archive_path),
        "sha256_match": True,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
    }
    return df, metadata


def write_source_verification(metadata: Dict[str, Any], out_path: Path) -> None:
    """Persist dataset provenance & checksum verification JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
