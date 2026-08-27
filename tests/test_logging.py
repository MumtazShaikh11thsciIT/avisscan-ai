"""Tests for the minimal logging configuration (aviscan.logging)."""

import io
import logging

from aviscan.logging import (
    DEFAULT_FORMAT,
    PACKAGE_LOGGER_NAME,
    get_logger,
    setup_logging,
)


def test_get_logger_namespaces_bare_name():
    logger = get_logger("data.labels")
    assert logger.name == "aviscan.data.labels"


def test_get_logger_accepts_full_name():
    logger = get_logger("aviscan.data.labels")
    assert logger.name == "aviscan.data.labels"


def test_get_logger_is_cached():
    assert get_logger("models") is get_logger("models")


def test_setup_logging_returns_aviscan_root_logger():
    logger = setup_logging(level=logging.WARNING)
    assert logger.name == PACKAGE_LOGGER_NAME
    assert logger.level == logging.WARNING


def test_setup_logging_is_idempotent():
    setup_logging(level=logging.DEBUG)
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    setup_logging(level=logging.DEBUG)
    handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
    assert len(handlers) == 1


def test_setup_logging_writes_to_given_stream():
    stream = io.StringIO()
    setup_logging(level=logging.DEBUG, stream=stream)
    get_logger("tests").debug("hello from test")
    output = stream.getvalue()
    assert "hello from test" in output
    assert "DEBUG" in output


def test_logger_does_not_propagate_to_root():
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    setup_logging(level=logging.DEBUG)
    aviscan_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    assert aviscan_logger.propagate is False
    assert root.handlers == original_handlers
