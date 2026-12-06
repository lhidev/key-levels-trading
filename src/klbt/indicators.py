"""Indicators. Every value at index i uses bars <= i only."""
from __future__ import annotations

import numpy as np


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev = np.r_[np.nan, close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    tr[0] = high[0] - low[0]
    return tr


def wilder_atr(high, low, close, n: int) -> np.ndarray:
    """Wilder ATR (Q9): seed = simple mean of the first n true ranges, then
    atr[i] = (atr[i-1] * (n - 1) + tr[i]) / n. NaN before index n-1."""
    high, low, close = (np.asarray(x, dtype=float) for x in (high, low, close))
    tr = true_range(high, low, close)
    out = np.full(len(tr), np.nan)
    if len(tr) < n:
        return out
    out[n - 1] = tr[:n].mean()
    for i in range(n, len(tr)):
        out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def pivot_flags(high, low, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Q10: pivot high at j if high[j] > each of the k highs on its left and >= each of the k highs
    on its right (so the first of tied highs counts). Pivot low mirrored. A pivot at j is known only
    once bar j + k has closed. Edges without k bars on both sides are never pivots."""
    high, low = np.asarray(high, float), np.asarray(low, float)
    n = len(high)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for j in range(k, n - k):
        lh, rh = high[j - k:j], high[j + 1:j + k + 1]
        ll, rl = low[j - k:j], low[j + 1:j + k + 1]
        ph[j] = (high[j] > lh).all() and (high[j] >= rh).all()
        pl[j] = (low[j] < ll).all() and (low[j] <= rl).all()
    return ph, pl
