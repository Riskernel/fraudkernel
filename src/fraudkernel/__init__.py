"""fraudkernel: the open-source lab for production fraud data science."""

from __future__ import annotations

from . import sim
from .sim import list_scenarios, make

__version__ = "0.1.0"
__all__ = ["__version__", "list_scenarios", "make", "sim"]
