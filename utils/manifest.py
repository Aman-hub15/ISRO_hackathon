"""
manifest.py - Provenance records for every raw download.

Six months from now you must be able to prove exactly what was requested,
from where, when, and in what version. A manifest sitting beside each raw
file is the cheapest way to make that true, and it is what turns "I
downloaded some ERA5" into a defensible methods section.

Raw data is NEVER modified. The manifest is written alongside it.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def sha256_of(path: str | Path, chunk_mb: int = 8) -> str:
    """Streaming SHA-256 so a multi-GB file does not land in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_mb * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(target: str | Path, source: str, dataset: str,
                   request: dict | None = None, citation: str = "",
                   version: str = "", extra: dict | None = None,
                   compute_hash: bool = True) -> Path:
    """
    Write <target>.json describing how <target> was obtained.

    Parameters
    ----------
    target   : the downloaded file.
    source   : human-readable origin, e.g. "Copernicus Climate Data Store".
    dataset  : machine identifier, e.g. "reanalysis-era5-single-levels".
    request  : the exact request dictionary sent to the service.
    citation : the citation the data provider asks you to use.
    version  : product / processor version if known.
    compute_hash : set False for very large files where hashing is slow.
    """
    target = Path(target)
    if not target.exists():
        raise FileNotFoundError(f"Cannot manifest a file that does not exist: {target}")

    record = {
        "target": target.name,
        "dataset": dataset,
        "source": source,
        "version": version,
        "request": request or {},
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": target.stat().st_size,
        "citation": citation,
    }
    if compute_hash:
        record["sha256"] = sha256_of(target)
    if extra:
        record["extra"] = extra

    manifest_path = target.with_suffix(target.suffix + ".json")
    manifest_path.write_text(json.dumps(record, indent=2))
    LOGGER.info("Manifest written: %s (%.1f MB)", manifest_path.name,
                record["size_bytes"] / 1e6)
    return manifest_path


def verify_manifest(target: str | Path) -> bool:
    """Re-hash a file and compare against its manifest. Detects corruption."""
    target = Path(target)
    manifest_path = target.with_suffix(target.suffix + ".json")
    if not manifest_path.exists():
        LOGGER.warning("No manifest for %s", target.name)
        return False
    record = json.loads(manifest_path.read_text())
    if "sha256" not in record:
        LOGGER.info("Manifest for %s has no hash; skipping verification.", target.name)
        return True
    ok = sha256_of(target) == record["sha256"]
    LOGGER.log(logging.INFO if ok else logging.ERROR,
               "Checksum %s for %s", "OK" if ok else "MISMATCH", target.name)
    return ok
