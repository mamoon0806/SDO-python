"""Spike-triggered impulse-response probability distribution (STIRPD).

Ports of the STIRPD path in +SAT/+compute/populateSDOArray3.m:
  - ppDataCell.getRasterIndices / ppDataCell.getPerieventIndices
  - +pxTools/getPerieventIndices.m
  - xtDataCell.getValuesAtIndices (dataField 'stateSignal')
  - +pxTools/getStirpd.m
"""

from __future__ import annotations

import numpy as np

from .io import PpData, XtData
from .matlab import matlab_round


def get_perievent_indices(
    st: np.ndarray,
    n_shift: int = 0,
    z_delay: int = 0,
    t0_npoints: int = 20,
    t1_npoints: int = 20,
    max_len: float | None = None,
):
    """Port of +pxTools/getPerieventIndices.m for one unit (no shuffle rows).

    st: event sample indices (MATLAB 1-based convention, may be non-integer; rounded).
    Returns (idx_t0 [t0 x nEv], idx_t1 [t1 x nEv]) as MATLAB 1-based indices.

    NOTE (faithful): indices are clamped below at 1 and above at ``max_len``,
    which ppDataCell sets to round(trTimeLen*fs) where trTimeLen is the time of
    the LAST SPIKE OF ANY UNIT in the trial -- not the signal length.
    """
    st_flat = matlab_round(np.atleast_1d(np.asarray(st, dtype=float)).ravel())
    x0 = np.arange(-t0_npoints + 1, 1) + n_shift
    x1 = np.arange(1, t1_npoints + 1) + n_shift + z_delay
    x_cat = np.concatenate([x0, x1]).astype(float)
    spk_ix = x_cat[:, None] + st_flat[None, :]
    spk_ix[spk_ix < 1] = 1
    if max_len is not None:
        spk_ix[spk_ix > max_len] = max_len
    return spk_ix[:t0_npoints, :], spk_ix[t0_npoints:, :]


def get_stirpd(x0_vals: np.ndarray, x1_vals: np.ndarray, max_x: int) -> np.ndarray:
    """Port of +pxTools/getStirpd.m.

    x0_vals [t0 x N], x1_vals [t1 x N] of 1-based states. For every time row,
    histcounts over edges (1:max_x+1)-0.5 with 'probability' normalisation
    (count / number of elements). Returns [max_x x (t0+t1)].
    """
    xv = np.vstack([x0_vals, x1_vals])
    nt, n = xv.shape
    out = np.zeros((max_x, nt))
    for t in range(nt):
        row = xv[t]
        valid = row[(row >= 0.5) & (row <= max_x + 0.5)]  # histcounts drops out-of-range/NaN
        counts = np.bincount(matlab_round(valid).astype(int), minlength=max_x + 1)[1 : max_x + 1]
        out[:, t] = counts / n if n else np.nan
    return out


def stirpd_pair(
    xt: XtData,
    pp: PpData,
    xt_ch: int,
    pp_ch: int,
    n_px0: int = 20,
    n_px1: int = 20,
    px_shift: int = 1,
    px_delay: int = 0,
    trials=None,
):
    """STIRPD block of populateSDOArray3.m for one xt channel / pp unit (0-based).

    Returns (stirpd [nBins x (n_px0+n_px1)], cat_xv0, cat_xv1).
    """
    trials = range(xt.n_trials) if trials is None else trials
    fs = xt.fs
    pp_tr_len = pp.tr_time_len
    xv0, xv1 = [], []
    for tr in trials:
        times = pp.trials[tr][pp_ch].times
        if times.size == 0:
            continue
        # ppDataCell.getRasterIndices: round(ts * SAMPLE_HZ)
        st = matlab_round(times * fs)
        max_t = matlab_round(pp_tr_len[tr] * fs)
        i0, i1 = get_perievent_indices(
            st, n_shift=px_shift, z_delay=px_delay,
            t0_npoints=n_px0, t1_npoints=n_px1, max_len=max_t,
        )
        s = xt.trials[tr][xt_ch].state_signal
        xv0.append(s[i0.astype(np.int64) - 1])
        xv1.append(s[i1.astype(np.int64) - 1])
    cat0 = np.hstack(xv0) if xv0 else np.zeros((n_px0, 0))
    cat1 = np.hstack(xv1) if xv1 else np.zeros((n_px1, 0))
    return get_stirpd(cat0, cat1, xt.n_bins), cat0, cat1
