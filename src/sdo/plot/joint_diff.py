"""Port of +SAT/+plot/plotJointDiffSDO.m."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..sdo_utils import ffdiag, normsdo, reparameterize_sdo
from .colormap import get_sdo_colormap

# Plot-only deviation (user decision 2026-12-01): treat round-off negatives smaller than
# 1e-12 * max|M| as zero in conformsdo's non-negativity check. Set to 0.0 for strict MATLAB.
PLOT_NONNEG_RTOL = 1e-12


def prepare_joint_diff(d_sdos, j_sdos, normalization="unity", filt=True, nonneg_rtol=None):
    """Matrix pipeline of plotJointDiffSDO.m (no drawing): optional diagonal filter
    (ffdiag with CONFORM=1) then 'px0' / 'unity' / 'none' normalisation.

    Returns (diff_mats, joint_mats) as lists. For 'px0', all columns are scaled by
    the pre-spike distribution of the FIRST (unit) joint matrix, as in MATLAB.
    """
    d_sdos = [np.asarray(m, dtype=float) for m in d_sdos]
    j_sdos = [np.asarray(m, dtype=float) for m in j_sdos]
    tol = PLOT_NONNEG_RTOL if nonneg_rtol is None else nonneg_rtol
    if filt:
        d_sdos = [ffdiag(None, 1, m, conform=True, nonneg_rtol=tol) for m in d_sdos]
        j_sdos = [ffdiag(None, 1, m, conform=True, nonneg_rtol=tol) for m in j_sdos]
    d_out, j_out = [], []
    for d, j in zip(d_sdos, j_sdos):
        if normalization == "px0":
            d_out.append(reparameterize_sdo(d, j, j_sdos[0]))
            j_out.append(reparameterize_sdo(j, j, j_sdos[0]))
        elif normalization == "unity":
            d_out.append(normsdo(d, j)[0])
            j_out.append(normsdo(j, j)[0])
        elif normalization == "none":
            d_out.append(d)
            j_out.append(j)
        else:
            raise ValueError(normalization)
    return d_out, j_out


def plot_joint_diff_sdo(
    d_sdos,
    j_sdos,
    col_names=("Unit", "Background", "Shuffle Mean"),
    neuron_name="",
    signal_type="",
    normalization="unity",
    filt=True,
    plot_joint=True,
    fig=None,
    nonneg_rtol=None,
):
    """Draw the plotJointDiffSDO figure: top row differential SDOs (SDO colormap),
    bottom row joint SDOs (parula-like 'viridis'). Axes: x = x0 state, y = x1 state."""
    d_mats, j_mats = prepare_joint_diff(d_sdos, j_sdos, normalization, filt, nonneg_rtol)
    n_cols = len(d_mats)
    n_rows = 2 if plot_joint else 1
    n_bins = d_mats[0].shape[0]
    if fig is None:
        fig = plt.figure(figsize=(5.2 * n_cols, 4.6 * n_rows))
    axes = fig.subplots(n_rows, n_cols, squeeze=False)
    ext = (0.5, n_bins + 0.5, 0.5, n_bins + 0.5)
    for c in range(n_cols):
        mats = [d_mats[c], j_mats[c]] if plot_joint else [d_mats[c]]
        for z, mat in enumerate(mats):
            ax = axes[z, c]
            vmin, vmax = float(mat.min()), float(mat.max())
            if vmin == vmax:
                vmin, vmax = vmin - 1e-6, vmax + 1e-6
            cmap = get_sdo_colormap(mat) if z == 0 else "viridis"  # MATLAB: parula for joint
            im = ax.imshow(mat, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation="nearest", aspect="equal")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.plot([0, n_bins], [0, n_bins], "--", color="k", lw=1.5)
            ax.set_xlim(ext[:2])
            ax.set_ylim(ext[2:])
            ax.set_title(col_names[c].replace("_", " ") + ("" if z == 0 else " (Joint)"),
                         fontweight="bold")
            ax.set_xlabel("$x_0$ State")
            ax.set_ylabel("$x_1$ State")
    # MATLAB: strcat(name,' on ',sig) trims the trailing space of ' on ' -> "... onVE"
    t = f"{neuron_name} on{signal_type}"
    if normalization == "px0":
        t = "P(x_0)-Normalized " + t
    elif normalization == "unity":
        t = "Unity-Normalized " + t
    if filt:
        t += " (filtered)"
    fig.suptitle(t)
    return fig
