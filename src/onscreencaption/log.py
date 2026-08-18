"""Logging setup. Everything goes to stderr so stdout stays clean."""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def setup(level: str | None = None) -> None:
    """Install the stderr handler, or re-level an already-installed one.

    Modules call get() at import time, which configures logging before main()
    has parsed --log. So an explicit level must always be applied, even when
    the handler already exists, or the flag would silently do nothing.
    """
    global _CONFIGURED
    lvl = (level or os.environ.get("ONCAP_LOG", "INFO")).upper()
    if _CONFIGURED:
        if level:
            logging.getLogger("onscreencaption").setLevel(getattr(logging, lvl, logging.INFO))
        return
    # Captions are frequently CJK, and a console stuck on cp1252 turns every
    # log line into a UnicodeEncodeError traceback from inside logging itself.
    # Re-encode the stream rather than lose the messages.
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-5s %(name)-30s %(message)s", "%H:%M:%S")
    )
    root = logging.getLogger("onscreencaption")
    root.setLevel(getattr(logging, lvl, logging.INFO))
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get(name: str) -> logging.Logger:
    setup()
    return logging.getLogger(f"onscreencaption.{name}")
