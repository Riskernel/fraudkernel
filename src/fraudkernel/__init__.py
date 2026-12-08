"""fraudkernel: the open-source lab for production fraud data science."""

from __future__ import annotations

from . import sim
from .columns import FEATURE_COLUMNS, LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS
from .sim import list_scenarios, make

__version__ = "0.3.0"
__all__ = ["FEATURE_COLUMNS", "LABEL_PROCESS_COLUMNS", "TRUTH_COLUMNS", "__version__", "list_scenarios", "make", "sim"]
