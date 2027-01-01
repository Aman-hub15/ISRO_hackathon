from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s"


def setup_logging(level: str = "INFO", log_file: str | Path | None = None,
                  name: str | None = None) -> logging.Logger:
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file is not None:
        p = Path(log_file)
        if p.is_dir() or not p.suffix:
            p.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            p = p / f"run_{stamp}.log"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(p, encoding="utf-8"))

    logging.basicConfig(level=numeric, format=FORMAT, handlers=handlers, force=True)

    for noisy in ("urllib3", "matplotlib", "fiona", "rasterio", "botocore", "cdsapi"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger(name) if name else logging.getLogger()
