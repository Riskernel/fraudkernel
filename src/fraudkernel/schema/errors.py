"""Errors raised by the schema package."""

from __future__ import annotations


class SchemaError(ValueError):
    """A frame, record or config does not match its schema. The message says which column or field and why."""
