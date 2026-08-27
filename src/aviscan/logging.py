"""Minimal logging configuration for AviScan.

The library never configures logging implicitly: modules obtain loggers via
:func:`get_logger` and leave formatting/handlers to the embedding
application. :func:`setup_logging` is a small convenience for scripts and
notebooks that want sensible defaults in one call.

Example::

    from aviscan.logging import get_logger, setup_logging

    setup_logging(level="INFO")   # once, at program start
    log = get_logger(__name__)    # in each module
    log.info("training run started")
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, TextIO

#: Root logger name for the whole package; child loggers live under it.
PACKAGE_LOGGER_NAME = "aviscan"

#: Default log format: timestamp, level, logger name, message.
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger namespaced under ``aviscan``.

    Args:
        name: Usually ``__name__`` of the calling module. Names outside the
            ``aviscan`` namespace are nested underneath it, so ``__name__``
            works directly.
    """
    if not name.startswith(PACKAGE_LOGGER_NAME + "."):
        name = f"{PACKAGE_LOGGER_NAME}.{name}"
    return logging.getLogger(name)


def setup_logging(
    level: int | str = logging.INFO,
    fmt: str = DEFAULT_FORMAT,
    stream: Optional[TextIO] = None,
) -> logging.Logger:
    """Configure the ``aviscan`` root logger with a single stream handler.

    Idempotent: repeated calls replace the existing handler instead of
    stacking duplicates. Safe to call more than once (e.g. from tests).

    Args:
        level: Logging level for the ``aviscan`` root logger.
        fmt: Log record format string.
        stream: Output stream; defaults to ``sys.stderr``.

    Returns:
        The configured ``aviscan`` root logger.
    """
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(level)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    # Library loggers should not propagate to the root logger's handlers.
    logger.propagate = False
    return logger
