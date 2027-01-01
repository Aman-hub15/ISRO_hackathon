"""
config.py - Load and access project_config.yaml.

Every module that needs a parameter reads it from here rather than
hard-coding it, so changing the study region or period is a single edit.

Usage
-----
    from src.utils.config import load_config, get_bbox, get_period

    cfg = load_config()
    bbox = get_bbox(cfg)                 # (lon_min, lat_min, lon_max, lat_max)
    start, end, n_days = get_period(cfg) # respects project.tier
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import yaml

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "config/project_config.yaml"


def project_root() -> Path:
    """
    Repository root, found by walking up from this file.

    Using a computed root rather than a hard-coded absolute path means the
    project runs identically on your laptop, a colleague's machine and a
    cluster, which is one of the cheapest reproducibility wins available.
    """
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the YAML config. Cached, so repeated calls are free."""
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    if not p.exists():
        raise FileNotFoundError(
            f"Config not found at {p}. Run from the repository root, or pass "
            f"an explicit path."
        )
    cfg = yaml.safe_load(p.read_text())
    LOGGER.debug("Loaded config from %s (tier=%s)", p, cfg.get("project", {}).get("tier"))
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    """Turn a paths.<key> entry into an absolute Path."""
    rel = cfg["paths"][key]
    p = Path(rel)
    return p if p.is_absolute() else project_root() / p


def get_bbox(cfg: dict, india: bool = False) -> tuple[float, float, float, float]:
    """Study bounding box as (lon_min, lat_min, lon_max, lat_max)."""
    key = "bbox_india" if india else "bbox"
    return tuple(float(v) for v in cfg["domain"][key])


def get_period(cfg: dict, tier: int | None = None) -> tuple[str, str, int]:
    """Start date, end date and day count for the active tier."""
    tier = cfg["project"]["tier"] if tier is None else tier
    block = cfg["period"][f"tier{tier}"]
    return block["start_date"], block["end_date"], int(block["n_days"])


def bbox_to_cds_area(bbox) -> list[float]:
    """
    Convert the project bbox to the CDS 'area' order [North, West, South, East].

    THIS IS THE ONLY PLACE the CDS ordering appears. Getting it wrong
    silently downloads a file over the Indian Ocean with no error message.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    return [lat_max, lon_min, lat_min, lon_max]


def bbox_to_firms_area(bbox) -> str:
    """
    Convert the project bbox to the FIRMS 'area' string west,south,east,north.

    FIRMS happens to use the same ordering as the project convention, but
    it is converted here explicitly so the assumption is documented rather
    than accidental.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    return f"{lon_min},{lat_min},{lon_max},{lat_max}"
