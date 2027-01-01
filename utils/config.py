from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import yaml

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "config/project_config.yaml"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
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
    rel = cfg["paths"][key]
    p = Path(rel)
    return p if p.is_absolute() else project_root() / p


def get_bbox(cfg: dict, india: bool = False) -> tuple[float, float, float, float]:
    key = "bbox_india" if india else "bbox"
    return tuple(float(v) for v in cfg["domain"][key])


def get_period(cfg: dict, tier: int | None = None) -> tuple[str, str, int]:
    tier = cfg["project"]["tier"] if tier is None else tier
    block = cfg["period"][f"tier{tier}"]
    return block["start_date"], block["end_date"], int(block["n_days"])


def bbox_to_cds_area(bbox) -> list[float]:
    lon_min, lat_min, lon_max, lat_max = bbox
    return [lat_max, lon_min, lat_min, lon_max]


def bbox_to_firms_area(bbox) -> str:
    lon_min, lat_min, lon_max, lat_max = bbox
    return f"{lon_min},{lat_min},{lon_max},{lat_max}"
