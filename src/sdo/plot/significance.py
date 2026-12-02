"""Ports of +SAT/+plot/risingFallingState.m, arraySig.m and px0Sig.m."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.stats import norm

from ..compute import SdoChannel
from ..stats import (
    get_unit_bkgd_shuff_matrices,
    mat_triangle_up_down_difference,
    reparameterize_sdo_3d,
    sig_ssquared_calculator,
)
from .common import get_common_cdf_plot, underscores2spaces


def rising_falling_state(ch: SdoChannel, u: int, fig=None):
    """risingFallingState.m: coarse directional bias per pre-spike state (unit, red) vs
    reparameterised shuffles (mean +/- z*std, blue), Bonferroni p/N two-sided z."""
    sig_pval = ch.stats[u]["pVal"]
    n_bins = ch.bkgrnd_sdo.shape[0]
    pp_name = underscores2spaces(ch.neuron_names[u])
    xt_name = ch.signal_type
    levels = np.arange(1, len(ch.levels))

    unit_val = mat_triangle_up_down_difference(ch.sdos[u])[0, :, 0]
    _, _, rd, _ = get_unit_bkgd_shuff_matrices(ch, u)
    shuf_val = mat_triangle_up_down_difference(rd["Shuff"])  # [1 x N x Z]
    mean_sh = shuf_val.mean(axis=2)[0]
    std_sh = shuf_val.std(axis=2, ddof=1)[0]  # std(x, 0, 3)
    bonf = sig_pval / n_bins
    z = norm.ppf(1 - bonf / 2)
    z_sh = z * std_sh
    sig_gt = np.nonzero(unit_val > mean_sh + z_sh)[0]
    sig_lt = np.nonzero(unit_val < mean_sh - z_sh)[0]
    _, ssqrd, stat = sig_ssquared_calculator(shuf_val, unit_val[None, :], sig_pval)

    fig = fig or plt.figure(figsize=(13, 6.5))
    a1, a2 = fig.subplots(1, 2)
    a1.plot(levels, unit_val, lw=3, color="r", label=r"Rising rate at $\bf{t_s}$")
    a1.errorbar(levels, mean_sh, yerr=z_sh, lw=1, color="b", capsize=3, label="Baseline rising rate")
    if sig_gt.size:
        a1.plot(levels[sig_gt], unit_val[sig_gt], "^", color="lime", ms=7, label="Significantly Higher")
    if sig_lt.size:
        a1.plot(levels[sig_lt], unit_val[sig_lt], "vk", ms=7, label="Significantly Lower")
    a1.set_title(f"{pp_name} → {xt_name}", fontweight="bold")
    a1.set_ylabel(r"$\Sigma$(Higher) - $\Sigma$(Lower) P($x_1|x_0$)")
    a1.set_xlabel("Current State level")
    a1.legend(loc="upper right")
    get_common_cdf_plot(a2, ssqrd, stat, sig_pval)
    fig.suptitle(f"{pp_name} on {xt_name}")
    return fig


def array_sig(ch: SdoChannel, u: int, normalization="px0", z_transform=False, fig=None):
    """arraySig.m (non-parametric branch: raw shuffles present): element-wise
    significance of the unit diff SDO vs reparameterised shuffles (two-sided z,
    Bonferroni p/N), plus the eCDF of the SSE statistic on the raw shuffles."""
    sig_pval = ch.stats[u]["pVal"]
    n_bins = ch.bkgrnd_sdo.shape[0]
    pp_name = underscores2spaces(ch.neuron_names[u])
    d_sdo, j_sdo = ch.sdos[u], ch.sdos_joint[u]
    sh = ch.shuffles[u]
    if normalization == "px0":
        r = reparameterize_sdo_3d(sh["SDOShuff"], sh["SDOJointShuff"], j_sdo)
        m_sdo, s_sdo = r.mean(axis=2), r.std(axis=2, ddof=1)
    elif normalization == "none":
        m_sdo, s_sdo = sh["SDOShuff"].mean(axis=2), sh["SDOShuff"].std(axis=2, ddof=1)
    else:
        raise NotImplementedError(normalization)
    z = norm.ppf(1 - (sig_pval / n_bins) / 2)
    z_std = z * s_sdo
    dx = d_sdo - m_sdo
    sdo_matrix = (dx > z_std).astype(int) - (dx < -z_std).astype(int)

    fig = fig or plt.figure(figsize=(13, 6.5))
    a1, a2 = fig.subplots(1, 2)
    cmap = ListedColormap(np.array([[102, 179, 255], [255, 255, 255], [255, 102, 102]]) / 255)
    im = a1.imshow(sdo_matrix, origin="lower", cmap=cmap, vmin=-1, vmax=1,
                   extent=(0.5, n_bins + 0.5, 0.5, n_bins + 0.5), interpolation="nearest")
    a1.plot([0, n_bins], [0, n_bins], "k--", lw=2)
    ticks = np.arange(1, n_bins + 1)
    a1.set_xticks(ticks, [str(t) if t % 2 == 0 else "" for t in ticks], rotation=-90)
    a1.set_yticks(ticks, [str(t) if t % 2 == 0 else "" for t in ticks])
    a1.grid(True, lw=0.4, alpha=0.5)
    a1.set_xlabel("Current State")
    a1.set_ylabel("Next State")
    a1.set_title(f"SDO vs Shuffled SDO\npVal={sig_pval:g}", fontweight="bold")
    cb = fig.colorbar(im, ax=a1, ticks=[-0.66, 0, 0.66], fraction=0.046)
    cb.ax.set_yticklabels(["SDO<shuff", "non-sig.", "SDO>shuff"])
    _, t_stat, test_stat = sig_ssquared_calculator(sh["SDOShuff"], d_sdo, sig_pval, z_transform)
    get_common_cdf_plot(a2, t_stat, test_stat, sig_pval)
    a2.set_box_aspect(1)
    # MATLAB strcat('P(x0)-Normed ', ...) trims the trailing space of the char literal
    t = f"{pp_name} on {ch.signal_type}"
    t = ("P(x0)-Normed" + t) if normalization == "px0" else t
    t += " (From Shuffled)"
    fig.suptitle(t)
    return fig, sdo_matrix


def px0_sig(ch: SdoChannel, u: int, fig=None):
    """px0Sig.m: pre-spike distribution of the unit vs each shuffle, and the eCDF of
    comparisons.Shuff_v_MeanShuff.kld_px0_raw (NOTE: that field holds the 2-D joint KL,
    see PORTING_NOTES 'performStats')."""
    sig_pval = ch.stats[u]["pVal"]
    n_bins = ch.bkgrnd_sdo.shape[0]
    pp_name = underscores2spaces(ch.neuron_names[u])
    j_sh = ch.shuffles[u]["SDOJointShuff"]
    px0_sh = j_sh.sum(axis=0)  # [N x Z]
    mean_sh = px0_sh.mean(axis=1)
    std_sh = px0_sh.std(axis=1, ddof=1)
    px0_unit = ch.sdos_joint[u].sum(axis=0)
    x = np.arange(1, n_bins + 1)

    fig = fig or plt.figure(figsize=(13, 6.5))
    a1, a2 = fig.subplots(1, 2)
    a1.plot(x, px0_sh, color=(0.5, 0.5, 0.5), alpha=0.2, lw=0.7)
    a1.plot([], [], color=(0.5, 0.5, 0.5), alpha=0.4, label="Shuffled")
    a1.plot(x, mean_sh, color=(0.2, 0.2, 0.2), lw=2, label="Shuffle Mean")
    a1.plot(np.concatenate([x, x[::-1]]), np.concatenate([mean_sh + std_sh, (mean_sh - std_sh)[::-1]]),
            color=(0.2, 0.2, 0.2), lw=2, ls=":", label=r"Shuffle Mean $\pm$ 1 STD")
    a1.plot(x, px0_unit, lw=2, color="r", label="Observed")
    a1.grid(True, axis="x")
    a1.set_title(r"p($x_0$) [Unit] vs. p($x_0$) [Shuffles] at spike", fontweight="bold")
    a1.set_xlabel("State (X)")
    a1.set_ylabel(r"p($x_0|s$)")
    a1.legend(loc="upper right")
    comps = ch.stats[u]["comparisons"]
    kl_curr = np.abs(np.squeeze(comps["Shuff_v_MeanShuff"]["kld_px0_raw"]))
    kl_unit = float(np.squeeze(comps["Unit_v_MeanShuff"]["kld_px0_raw"]))
    get_common_cdf_plot(a2, kl_curr, kl_unit, sig_pval)
    a2.set_xlabel("KL Deviation from baseline  1D dist.")
    a2.set_ylabel("CDF(null dist. by shuffled spks)")
    fig.suptitle(f"{pp_name} on {ch.signal_type}")
    return fig
