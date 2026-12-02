"""Ports of +SAT/+plot/quiverSDO.m ('end' heads) and +SAT/+plot/shearSDO.m."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from ..matlab import matlab_round
from ..sdo_utils import ffdiag
from .colormap import get_sdo_colormap
from .common import MATLAB_ORANGE


def quiver_sdo(sdo_matrix, filt=True, norm_mat=None, head_pos="end", ax=None, nonneg_rtol=0.0):
    """quiverSDO.m: per input state (column), the summed below-diagonal (blue, up:
    transitions to higher states) and above-diagonal (green, down) elements; the
    diagonal in orange. Arrow heads point away from 0 unless the diagonal dominates."""
    m = np.asarray(sdo_matrix, dtype=float)
    if filt:
        m = ffdiag(None, 1, m, conform=True, nonneg_rtol=nonneg_rtol)
    plot_mat = m / (np.ones_like(m) if norm_mat is None else norm_mat)
    n = plot_mat.shape[0]
    t_diag = np.diag(plot_mat)
    lc_diag = np.triu(plot_mat, 1).sum(axis=0)
    lc_diag2 = np.abs(np.triu(plot_mat, 1)).sum(axis=0)
    up_diag = np.tril(plot_mat, -1).sum(axis=0)
    up_diag2 = np.abs(np.tril(plot_mat, -1)).sum(axis=0)
    uv_v = np.abs(up_diag)
    lv_v = -np.abs(lc_diag)
    x = np.arange(1, n + 1)
    in_uv = x[np.maximum(t_diag, 0) > up_diag]
    in_lv = x[np.maximum(t_diag, 0) > lc_diag]
    u_rx = np.setdiff1d(x[uv_v != 0], in_uv)
    l_rx = np.setdiff1d(x[lv_v != 0], in_lv)
    u_ry, l_ry = uv_v[u_rx - 1], lv_v[l_rx - 1]
    u_iv_y, l_iv_y = np.zeros(in_uv.size), np.zeros(in_lv.size)
    if head_pos == "center":
        u_ry, l_ry = u_ry / 2, l_ry / 2
        u_iv_y, l_iv_y = np.abs(up_diag[in_uv - 1] / 2), -np.abs(lc_diag[in_lv - 1] / 2)

    if ax is None:
        _, ax = plt.subplots(figsize=(13, 7))
    ax.plot(x, np.zeros(n), "k--", lw=2)
    p1, = ax.plot(x, t_diag, lw=2, color=MATLAB_ORANGE)
    for xx in range(n):
        p2, = ax.plot([x[xx]] * 2, [abs(up_diag[xx]), 0], lw=2, color="b")
        p3, = ax.plot([x[xx]] * 2, [up_diag2[xx], 0], lw=1, color="b", ls="--")
        p4, = ax.plot([x[xx]] * 2, [-abs(lc_diag[xx]), 0], lw=2, color="lime")
        p5, = ax.plot([x[xx]] * 2, [-lc_diag2[xx], 0], lw=1, color="lime", ls="--")
    ax.scatter(u_rx, u_ry, 100, color="b", marker="^", zorder=3)
    ax.scatter(l_rx, l_ry, 100, color="lime", marker="v", zorder=3)
    ax.scatter(in_uv, u_iv_y, 100, color="b", marker="v", zorder=3)
    ax.scatter(in_lv, l_iv_y, 100, color="lime", marker="^", zorder=3)
    ax.set_title("Gross Directional SDO Effect (Normalized) Statewise" + (" (filtered)" if filt else " (raw)"),
                 fontweight="bold")
    ax.set_ylabel(r"Magnitude of $\Delta$P(State)")
    ax.set_xlabel("State")
    ax.legend([p1, p2, p3, p4, p5], ["Diagonal Elements", "Above Diagonal Elements (sum)",
                                     "Above Diagonal Elements (Magnitude)", "Below-Diagonal Elements (sum)",
                                     "Below-Diagonal (Magnitude)"], loc="upper right")
    ax.text(1, uv_v.max() * 0.9, "Transition to Upper States")
    ax.text(1, lv_v.min() * 0.9, "Transition to Lower States")
    ax.set_xlim(1, n)
    ax.figure.canvas.draw()
    ax.set_yticks(ax.get_yticks(), [f"{abs(v):g}" for v in ax.get_yticks()])  # yticklabels(abs(yticks))
    return ax.figure


def shear_sdo(sdo_matrix, n_bands=None, filt=True, ax=None, nonneg_rtol=0.0):
    """shearSDO.m: shear the matrix so the main diagonal is horizontal (row N);
    rows N +/- k are the k-th off-diagonals. Undefined regions are blacked out."""
    m = np.asarray(sdo_matrix, dtype=float)
    n = m.shape[0]
    if n_bands is None:
        n_bands = int(matlab_round(n / 8))
    if filt:
        m = ffdiag(None, 1, m, conform=True, nonneg_rtol=nonneg_rtol)
    shear = np.zeros((2 * n - 1, n))
    for col in range(n):  # MATLAB col = col+1: rows N-col+1 .. 2N-col
        shear[n - col - 1:2 * n - col - 1, col] = m[:, col]
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(shear, origin="lower", cmap=get_sdo_colormap(shear), aspect="auto",
                   extent=(0.5, n + 0.5, 0.5, 2 * n - 0.5), interpolation="nearest")
    ax.add_patch(Polygon([[0.5, 0.5], [0.5, n + 0.5], [n + 0.5, 0.5]], color="k"))
    ax.add_patch(Polygon([[0.5, 2 * n - 0.5], [n + 0.5, 2 * n - 0.5], [n + 0.5, n - 0.5]], color="k"))
    ax.plot(np.arange(1, n + 1), np.arange(n, 0, -1), "k--")
    ax.plot(np.arange(1, n + 1), np.arange(2 * n - 1, n - 1, -1), "k--")
    ax.plot(np.arange(1, n + 1), np.full(n, n), color="red", lw=2)
    ax.set_xlim(1, n)
    ax.set_ylim(n - n_bands, n + n_bands)
    ax.text(1, n + 0.1 * n, "Main Diagonal", color="red")
    ax.set_title("Diagonal-Sheared SDO Matrix" + (" (Filtered)" if filt else ""), fontweight="bold")
    ax.set_xlabel("$X_0$ State")
    ax.set_ylabel(r"$\Delta$p(state), relative to diagonal")
    yt = np.arange(n - n_bands, n + n_bands + 1)
    ax.set_yticks(yt, [f"{v - n:g}" for v in yt])
    ax.figure.colorbar(im, ax=ax)
    return ax.figure
