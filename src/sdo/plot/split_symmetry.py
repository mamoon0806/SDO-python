"""Port of +SAT/+plot/plotSplitSymmetrySDO.m."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..sdo_utils import ffdiag, normsdo, reparameterize_sdo, split_symmetry
from .colormap import get_sdo_colormap
from .joint_diff import PLOT_NONNEG_RTOL


def plot_split_symmetry_sdo(d_sdos, j_sdos, col_names=("Unit", "Background", "Shuffle Mean"),
                            neuron_name="", signal_type="", normalization="px0", filt=True,
                            nonneg_rtol=None, fig=None):
    """Faithful quirk: each panel IMAGES the full normalised SDO (``sdomatrix``); the
    drift/diffusion split only sets that panel's colormap and colour limits. So the
    'Drift' and 'Diffusion' rows show the same matrix with different colour scaling."""
    tol = PLOT_NONNEG_RTOL if nonneg_rtol is None else nonneg_rtol
    d_sdos = [np.asarray(m, dtype=float) for m in d_sdos]
    j_sdos = [np.asarray(m, dtype=float) for m in j_sdos]
    if filt:
        d_sdos = [ffdiag(None, 1, m, conform=True, nonneg_rtol=tol) for m in d_sdos]
        j_sdos = [ffdiag(None, 1, m, conform=True, nonneg_rtol=tol) for m in j_sdos]
    n_cols = len(d_sdos)
    n = d_sdos[0].shape[0]
    fig = fig or plt.figure(figsize=(5.2 * n_cols, 9.2))
    axes = fig.subplots(2, n_cols, squeeze=False)
    ext = (0.5, n + 0.5, 0.5, n + 0.5)
    for c in range(n_cols):
        if normalization == "px0":
            sdomatrix = reparameterize_sdo(d_sdos[c], j_sdos[c], j_sdos[0])
        elif normalization == "unity":
            sdomatrix = normsdo(d_sdos[c], j_sdos[c])[0]
        else:
            sdomatrix = d_sdos[c]
        parts = split_symmetry(sdomatrix, nonneg_rtol=tol)
        for z in range(2):
            ax = axes[z, c]
            sdomat = parts[z]
            vmin, vmax = float(sdomat.min()), float(sdomat.max())
            if vmin == vmax:
                vmin, vmax = vmin - 1e-6, vmax + 1e-6
            im = ax.imshow(sdomatrix, origin="lower", extent=ext, cmap=get_sdo_colormap(sdomat),
                           vmin=vmin, vmax=vmax, interpolation="nearest")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.plot([0, n], [0, n], "k--", lw=1.5)
            ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
            ax.set_xlabel("$x_0$ State"); ax.set_ylabel("$x_1$ State")
            ax.set_title(("Drift-SDO::" if z == 0 else "Diffusion SDO::") + col_names[c], fontweight="bold")
    t = f"{neuron_name} on {signal_type}; Drift v. Diffusion"
    if normalization == "px0":
        t = "P(x_0)-Normalized " + t
    elif normalization == "unity":
        t = "Unity-Normalized " + t
    if filt:
        t += " (Filtered)"
    fig.suptitle(t)
    return fig
