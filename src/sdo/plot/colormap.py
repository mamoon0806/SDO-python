"""Port of +SAT/+sdoUtils/getSdoColormap.m: diverging teal-white-red colormap whose
white entry sits at the colour index nearest 0 for the given matrix range."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap

from ..matlab import matlab_colon

# getSdoColormap.m line 69: the live 'hList' (25 colours, teal -> white -> red -> yellow).
# The numeric 'sMap' table further down that file is inside a %{ ... %} block (dead code).
SDO_HLIST = [
    "#298da0", "#1f91a0", "#1596a0", "#0a9ba1", "#00a0a1", "#12aba9", "#23b7b1", "#35c2ba",
    "#46cdc2", "#74dad1", "#a3e6e1", "#d1f3f0", "#ffffff", "#f2e6df", "#edd5c7", "#e9c5af",
    "#e4ad8e", "#e0946d", "#db7c4c", "#ce6035", "#c0441d", "#b22905", "#cc6423", "#e59f40",
    "#ffda5e",
]
# hex2rgb(h, 1): bytes / 255
SDO_SMAP = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in SDO_HLIST])


def _interp1(x, y, xi):
    """MATLAB interp1 (linear): NaN outside [x(1), x(end)]."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    out = np.interp(xi, x, y)
    out[(xi < x[0]) | (xi > x[-1])] = np.nan
    return out


def _assign(dst, idx_len, vals):
    """MATLAB A(1:k) = v semantics: scalar expands; empty target accepts a scalar."""
    if idx_len == 0:
        return np.zeros(0)
    if vals.size == 1:
        return np.full(idx_len, vals[0])
    if vals.size != idx_len:
        raise ValueError("getSdoColormap: size mismatch (MATLAB would error here)")
    return vals


def get_sdo_colormap_array(s_mat: np.ndarray, n_colors: int = 256) -> np.ndarray:
    """Port of getSdoColormap.m. Returns [n_colors x 3] RGB array."""
    c_max = float(np.max(s_mat))
    c_min = float(np.min(s_mat))
    if c_max == c_min:
        return np.ones((n_colors, 3))

    c_width = (c_max - c_min) / (n_colors - 1)
    c_v = matlab_colon(c_min, c_width, c_max)
    z_i = np.nonzero((c_v > -c_width) & (c_v < c_width))[0] + 1  # 1-based
    if z_i.size > 1:
        z_i = z_i[np.argmin(c_v[z_i - 1])]  # MATLAB: min of the VALUES (most negative)
    elif z_i.size == 0:
        z_i = int(np.argmin(np.abs(c_v))) + 1
    else:
        z_i = int(z_i[0])

    n_neg = z_i - 1
    n_pos = n_colors - z_i
    s_map = SDO_SMAP
    s_len = int(np.ceil((s_map.shape[0] - 1) / 2))
    n_colors2 = n_colors / 2

    warp = np.ones((n_colors, 3))
    for d in range(3):
        dt = n_colors2 / s_len
        neg_v = matlab_colon(1, dt, n_colors2 + dt)
        n_v = matlab_colon(1, n_colors2 / n_neg if n_neg else np.inf, n_colors2) if n_neg else np.array([1.0])
        if n_v.size != n_neg:
            n_v = matlab_colon(1, n_colors2 / (n_neg + 1), n_colors2)
        d_neg = _interp1(neg_v, s_map[: s_len + 1, d], n_v)
        pos_v = matlab_colon(1, dt, n_colors2 + dt)
        p_v = matlab_colon(1, n_colors2 / n_pos if n_pos else np.inf, n_colors2) if n_pos else np.array([1.0])
        if p_v.size != n_pos:
            p_v = matlab_colon(1, n_colors2 / (n_pos + 1), n_colors2)
        if s_map.shape[0] % 2 == 0:
            d_pos = _interp1(pos_v, s_map[s_len - 1 :, d], p_v)
        else:
            d_pos = _interp1(pos_v, s_map[s_len:, d], p_v)
        warp[:n_neg, d] = _assign(warp, n_neg, d_neg)
        warp[z_i:, d] = _assign(warp, n_colors - z_i, d_pos)
    return warp


def get_sdo_colormap(s_mat: np.ndarray, n_colors: int = 256) -> ListedColormap:
    return ListedColormap(get_sdo_colormap_array(s_mat, n_colors), name="sdo")
