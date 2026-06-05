"""
utils/logger.py
---------------
Coloured, file-backed logging used across every module.
"""

import logging
import sys
from pathlib import Path

try:
    import colorlog
    _HAS_COLORLOG = True
except ImportError:
    _HAS_COLORLOG = False

from config import LOG_FILE, LOG_LEVEL


def get_logger(name: str = "credit_risk") -> logging.Logger:
    """
    Return a named logger with:
      - Colour-coded console output (via colorlog if available)
      - Rotating file handler writing to LOG_FILE
    """
    logger = logging.getLogger(name)

    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL, logging.DEBUG))

    # ── Console handler ───────────────────────────────────────────────────────
    if _HAS_COLORLOG:
        console_fmt = colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s │ %(levelname)-8s│%(reset)s %(message)s",
            datefmt="%H:%M:%S",
            log_colors={
                "DEBUG":    "cyan",
                "INFO":     "green",
                "WARNING":  "yellow",
                "ERROR":    "red",
                "CRITICAL": "bold_red",
            },
        )
    else:
        console_fmt = logging.Formatter(
            "%(asctime)s │ %(levelname)-8s│ %(message)s", datefmt="%H:%M:%S"
        )

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(console_fmt)
    logger.addHandler(ch)

    # ── File handler ──────────────────────────────────────────────────────────
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s │ %(levelname)-8s│ %(name)s │ %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(fh)

    return logger
