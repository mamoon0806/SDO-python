"""Port of +pxTools/+plot/stirpd.m (and the sdoMultiMat.plotStirpd wrapper titles)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_stirpd(stapxt, n_x0_tbins, n_spikes=0, bin_dura_ms=None, title=None,
                suptitle="STA-P(x)", ax=None, colorbar=False):
    """Heat map of the spike-triggered P(x, t) with the mean state overlaid.

    stapxt: [N_STATES x (n_x0 + n_x1)]. Spike time is drawn between bin n_x0 and
    n_x0+1 (red line). Axis limits [1, nT, 1, nStates] as in MATLAB (crops half bins).
    """
    stapxt = np.asarray(stapxt, dtype=float)
    n_states, n_t = stapxt.shape
    n_x1 = n_t - n_x0_tbins
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 6.5))
    else:
        fig = ax.figure
    mn_x = (np.arange(1, n_states + 1)[:, None] * stapxt).sum(axis=0)  # sum(diag(1:N)*P)

    im = ax.imshow(stapxt, origin="lower", cmap="bone", aspect="auto", interpolation="nearest",
                   extent=(0.5, n_t + 0.5, 0.5, n_states + 0.5))
    ax.set_xlim(1, n_t)
    ax.set_ylim(1, n_states)
    ax.plot([n_x0_tbins + 0.5] * 2, [1, n_states], color="r", lw=1)
    ax.plot(np.arange(1, n_t + 1), mn_x, color="blue", ls="--", lw=1.5)

    if bin_dura_ms is not None:
        p = bin_dura_ms
        x0_ticks = np.unique(np.concatenate([np.arange(1, n_x0_tbins * p + 1) / p, [n_x0_tbins]]))
        x1_ticks = np.arange(1, n_x1 * p + 1) / p + n_x0_tbins
        xt = np.concatenate([x0_ticks, x1_ticks])
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{v:g}" for v in (xt - n_x0_tbins) * p])
        ax.set_xlabel("Time relative to Spike (ms)")
    else:
        ax.set_xlabel("Time Bins relative to Spike")
    ax.set_yticks(np.arange(2, n_states + 1, 2))  # MATLAB auto ticks for 20 states
    ax.set_ylabel("X(t)")
    ax.text(n_t - 2.5, 2, f"N={n_spikes}", color="w")
    ax.set_title(title or "STA-P(x,t)", fontweight="bold")
    if colorbar:
        fig.colorbar(im, ax=ax)
    if suptitle:
        fig.suptitle(suptitle)
    return fig
