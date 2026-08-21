from __future__ import annotations

import logging
import sys
from pathlib import Path


def configure_logging(path: str | Path | None = None) -> logging.Logger:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if path is not None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(output, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("hmm")