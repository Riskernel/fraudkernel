"""Small statistics helpers for the admission gates: Wilson bounds, exact binomial tests, BH and Holm."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, norm


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Wilson score interval for a proportion ``k / n`` at level ``1 - alpha``.

    Returns ``(nan, nan)`` when ``n == 0``.
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def precision_pvalue(k: int, n: int, floor: float) -> float:
    """One-sided exact binomial p-value for H0: precision <= ``floor`` against H1: precision > ``floor``."""
    if n <= 0:
        return 1.0
    return float(binomtest(k, n, floor, alternative="greater").pvalue)


def holm(pvalues: np.ndarray | list[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvalues, dtype="float64")
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def benjamini_hochberg(pvalues: np.ndarray | list[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values; controls the false discovery rate)."""
    p = np.asarray(pvalues, dtype="float64")
    m = p.size
    if m == 0:
        return p
    order = np.argsort(-p, kind="stable")  # largest first
    adj = np.empty(m)
    running = 1.0
    for rank, idx in enumerate(order):
        i = m - rank  # 1-based rank of this p-value in ascending order
        running = min(running, p[idx] * m / i)
        adj[idx] = running
    return adj


def adjust(pvalues: np.ndarray | list[float], method: str) -> np.ndarray:
    """Adjust p-values with ``"holm"``, ``"bh"`` or ``"none"``."""
    if method == "holm":
        return holm(pvalues)
    if method == "bh":
        return benjamini_hochberg(pvalues)
    if method == "none":
        return np.asarray(pvalues, dtype="float64")
    raise ValueError(f"unknown correction {method!r}; use 'holm', 'bh' or 'none'")
