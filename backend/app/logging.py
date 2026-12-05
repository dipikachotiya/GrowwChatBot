"""Structlog JSON logging with a single configuration entry point."""

from __future__ import annotations

import logging as stdlib_logging

import structlog

from app.config import settings

_CONFIGURED = False


def configure_logging() -> None:
    """Configure stdlib + structlog once. Safe to call repeatedly."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = getattr(stdlib_logging, settings.log_level)
    stdlib_logging.basicConfig(level=level, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    configure_logging()
    return structlog.get_logger(name)
