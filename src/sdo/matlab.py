"""Re-implementations of MATLAB builtins whose numpy equivalents differ.

Used throughout the port so that indexing/binning decisions match MATLAB exactly.
"""

from __future__ import annotations

import numpy as np


def matlab_round(x):
    """MATLAB round: halves round away from zero (numpy rounds half to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# --------------------------------------------------------------------------- #
def matlab_linspace(d1: float, d2: float, n: int) -> np.ndarray:
    """MATLAB linspace: y = d1 + (0:n1).*(d2-d1)./n1, with end points set exactly.

    numpy.linspace computes ``k * (delta/n1)`` which can differ by 1 ulp from
    MATLAB's ``(k * delta)/n1``; ulp-level differences can move a sample across
    a state boundary, so we replicate MATLAB's arithmetic.
    """
    n = int(np.floor(n))
    if n < 1:
        return np.zeros(0)
    if n == 1:
        return np.array([d2], dtype=float)
    n1 = n - 1
    k = np.arange(n1 + 1, dtype=float)
    y = d1 + (k * (d2 - d1)) / n1
    y[0] = d1
    y[-1] = d2
    return y


def matlab_colon(a: float, step: float, b: float) -> np.ndarray:
    """MATLAB colon operator a:step:b for floating-point values.

    MATLAB computes n = floor((b-a)/step + tol) and builds the first half
    forward from a and the second half backward from b (symmetric rounding).
    """
    if step == 0 or (step > 0 and a > b) or (step < 0 and a < b):
        return np.zeros(0)
    tol = 2.0 * np.finfo(float).eps * max(abs(a), abs(b))
    n = int(np.floor((b - a) / step + tol / abs(step)))
    k = np.arange(n + 1, dtype=float)
    out = np.empty(n + 1)
    half = n // 2
    out[: half + 1] = a + k[: half + 1] * step
    out[half + 1 :] = (a + n * step) - (n - k[half + 1 :]) * step
    # MATLAB clamps the last element to not overshoot b
    if (step > 0 and out[-1] > b) or (step < 0 and out[-1] < b):
        out[-1] = b
    return out


def matlab_discretize(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """MATLAB discretize(x, edges): 1-based bin index, NaN if outside the edges.

    Bin i covers [edges(i), edges(i+1)); the LAST bin also includes edges(end).
    NaN inputs map to NaN. Returns float64 (MATLAB returns double).
    """
    x = np.asarray(x, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be strictly increasing (MATLAB discretize requirement)")
    nb = edges.size - 1
    # number of edges <= x  -> 1-based bin index for edges[0] <= x < edges[-1]
    idx = np.searchsorted(edges, x, side="right").astype(float)
    idx[x == edges[-1]] = nb  # right-closed last bin
    out = idx
    out[(x < edges[0]) | (x > edges[-1]) | np.isnan(x)] = np.nan
    return out
