"""Shared logging helpers for DeepSymm diagnostics."""

import logging

from .. import env

verbose = env.deep_symm_debug()


def get_logger(name: str, label: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if verbose and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(f"%(name)s [{label} %(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
    return logger


def log_memory_allocation(logger: logging.Logger, name: str, size_bytes: int) -> None:
    logger.info("memory allocation: %s=%.3f MB", name, size_bytes / (1024 * 1024))
