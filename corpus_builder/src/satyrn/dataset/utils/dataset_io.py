"""Shared dataset I/O, progress tracking, and CLI output helpers."""

import hashlib


def stable_hash(*fields: object) -> str:
    """Return a short hash of fields that stays the same across runs."""
    joined = "|".join(str(field) for field in fields)
    return hashlib.sha256(joined.encode()).hexdigest()[:10]
