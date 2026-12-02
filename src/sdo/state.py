"""State mapping: converting a continuous signal into discrete 1-based states.

Ports of:
  - +pxTools/getXtSignalLevels.m
  - MATLAB builtin discretize(x, edges)
  - xtDataCell.m  (method `discretize`)
"""

from __future__ import annotations

import numpy as np

from .io import XtData
from .matlab import matlab_colon, matlab_discretize, matlab_linspace  # noqa: F401 (re-export)

ESF = 1e-6  # getXtSignalLevels.m: floor applied to X_MIN in 'log' mode

# --------------------------------------------------------------------------- #
# Ports
# --------------------------------------------------------------------------- #
def get_xt_signal_levels(x_max: float, x_min: float, n_bins: int, map_mode: str) -> np.ndarray:
    """Port of +pxTools/getXtSignalLevels.m. Returns nBins+1 edges."""
    if map_mode == "linear":
        return matlab_linspace(x_min, x_max, n_bins + 1)
    if map_mode == "log":
        min_y = np.log(max(x_min, ESF))
        max_y = np.log(x_max)
        return np.exp(matlab_linspace(min_y, max_y, n_bins + 1))
    if map_mode == "linearsigned":
        abs_max = max(abs(x_max), abs(x_min))
        n_step = abs_max / (n_bins / 2)
        return matlab_colon(-abs_max, n_step, abs_max)
    if map_mode == "logsigned":
        abs_max = max(abs(x_max), abs(x_min))
        l_abs_max = np.log(abs_max)
        ln_step = l_abs_max / (n_bins / 2)
        half = np.exp(matlab_colon(ln_step, ln_step, l_abs_max))
        return np.concatenate([-half[::-1], [0.0], half])
    raise ValueError(f"Unknown map mode: {map_mode!r}")


def discretize_xt(
    xt: XtData,
    data_field: str | None = None,
    allow_clipping: bool = True,
) -> XtData:
    """Port of xtDataCell.discretize (in place; also returns ``xt``).

    For each channel, derive state edges from the channel min/max
    (``maxMode``: 'xTrialxSeg' = over all trials, 'pTrial' = per trial), optionally
    replace the outer edges with -inf/+inf (allowClipping, default on), then
    write ``state_signal = discretize(data, edges)`` and ``signal_levels``.

    Note (faithful to MATLAB): the min/max come from ``channelAmpMax/Min``, which
    xtDataCell computes on ``xt.data_field`` at import, while the discretized
    data come from ``data_field`` (default: the same field).
    """
    data_field = data_field or xt.data_field
    amp_max, amp_min = xt.channel_range()

    for ch in range(xt.n_channels):
        xt_max_arr = amp_max[ch, :]
        xt_min_arr = amp_min[ch, :]
        if xt.max_mode == "xTrialxSeg":
            sig_lv = get_xt_signal_levels(
                np.max(xt_max_arr), np.min(xt_min_arr), xt.n_bins, xt.map_method
            )
            sig_arr = np.tile(sig_lv, (xt.n_trials, 1))
        elif xt.max_mode == "pTrial":
            sig_arr = np.vstack(
                [
                    get_xt_signal_levels(xt_max_arr[tr], xt_min_arr[tr], xt.n_bins, xt.map_method)
                    for tr in range(xt.n_trials)
                ]
            )
        else:
            raise ValueError(f"Unknown maxMode: {xt.max_mode!r}")

        if allow_clipping:
            sig_arr[:, 0] = -np.inf
            sig_arr[:, -1] = np.inf

        for tr in range(xt.n_trials):
            c = xt.trials[tr][ch]
            x = c.envelope if data_field == "envelope" else c.extra[data_field]
            c.state_signal = matlab_discretize(np.asarray(x, dtype=float).ravel(), sig_arr[tr])
            c.signal_levels = sig_arr[tr].copy()
    return xt
