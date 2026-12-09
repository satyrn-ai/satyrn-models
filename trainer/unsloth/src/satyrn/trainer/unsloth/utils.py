"""Shared trainer utilities."""

import logging

from rich.logging import RichHandler


def configure_logging() -> None:
    """Configure root logging with Rich console output."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(name)s] %(message)s",
        handlers=[RichHandler()],
        force=True,
    )
