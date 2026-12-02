"""Shared plotting helpers (ports of small MATLAB utilities)."""

from __future__ import annotations

import numpy as np

from ..stats import data_at_percentile, matlab_ecdf

MATLAB_BLUE = (0.0, 0.4470, 0.7410)
MATLAB_ORANGE = (0.8500, 0.3250, 0.0980)


def underscores2spaces(s: str) -> str:
    """Port of utils/underscores2spaces.m."""
    return " ".join(s.split("_"))


def get_common_cdf_plot(ax, shuff_stat, test_stat, sig_pval=0.05):
    """Port of +SAT/+plot/getCommonCdfPlot.m: eCDF of the shuffle statistic, the
    (1-p) threshold, and the observed value."""
    if sig_pval is None:
        sig_pval = 0
    prob = 0 if sig_pval > 1 else (1 if sig_pval < 0 else 1 - sig_pval)
    cdf, x = matlab_ecdf(np.atleast_1d(shuff_stat))
    ind = np.nonzero(x >= test_stat)[0]
    test_p = 1 - cdf[max(ind[0] - 1, 0)] if ind.size else 1  # 1-CDF(max(Ind-1,1))
    xi = data_at_percentile(x, prob)
    sig_string = "" if (test_p <= sig_pval) or (test_stat >= x[-1]) else "Not  "
    ax.plot(x, cdf, lw=2, color=MATLAB_BLUE, label="Shuffle eCDF")
    ax.plot([xi, xi], [0, 1], "--", color=MATLAB_ORANGE, label="Significance Threshold")
    ax.text(xi, sig_pval, f"{prob * 100:g}% sig. threshold")
    ax.plot([test_stat, test_stat], [0, 1], lw=2, color="lime", label="Observed value")
    ax.legend(loc="upper right")
    ax.set_xlabel("Total Deviation from baseline, over all states")
    ax.set_ylabel("eCDF(null distance of shuffles)")
    ax.set_title(f"SDO at Spike\n{sig_string} Significant, pVal={sig_pval:g}", fontweight="bold")
    return test_p
