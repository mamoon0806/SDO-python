"""Peri-event probability distributions of state, p(x).

Ports of:
  - utils/getgausskernel.m
  - utils/ffxt.m
  - utils/normpdfcol2unity.m
  - +pxTools/get_pxt_core.m
  - +pxTools/getPxtFromXt.m
  - +pxTools/getTrialwisePxt.m   (single xt channel x single pp unit, or 'all points')

Conventions: probability arrays are [N_STATES x N_EVENTS] (column = one event),
exactly as in MATLAB. Index arrays (``ind_x0``/``ind_x1``) are returned as
MATLAB 1-based sample indices so they can be compared with MATLAB directly;
subtract 1 before using them on numpy arrays.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import filtfilt

from .io import PpData, XtData
from .matlab import matlab_discretize, matlab_round


# --------------------------------------------------------------------------- #
# Smoothing / normalisation utilities
# --------------------------------------------------------------------------- #
def getgausskernel(wid: int = 1, std: float = 1.0) -> np.ndarray:
    """Port of utils/getgausskernel.m: exp(-(-WID:WID).^2/(2*STD^2)), sum-normalised."""
    k = np.arange(-wid, wid + 1, dtype=float)
    f = np.exp(-(k**2) / (2 * std**2))
    return f / f.sum()


def _matlab_filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    """MATLAB filtfilt: odd (reflection) padding of 3*(nfilt-1) samples with
    steady-state initial conditions. scipy's default padlen is 3*nfilt, so set it."""
    b = np.atleast_1d(np.asarray(b, dtype=float))
    a = np.atleast_1d(np.asarray(a, dtype=float))
    nfilt = max(b.size, a.size)
    nfact = max(1, 3 * (nfilt - 1))
    return filtfilt(b, a, x, axis=axis, padtype="odd", padlen=nfact)


def ffxt(b: np.ndarray, a, xt: np.ndarray) -> np.ndarray:
    """Port of utils/ffxt.m: zero-pad length(b) rows on both ends, filtfilt down
    the columns, strip the padding.

    A row vector is transposed first (and back afterwards). The row-wise
    branch in ffxt.m is inside a %{ ... %} block, so the column-wise branch is
    always used. NaNs are zeroed for filtering and restored afterwards.
    """
    b = np.atleast_1d(np.asarray(b, dtype=float))
    a = np.atleast_1d(np.asarray(a, dtype=float))
    xt = np.asarray(xt, dtype=float)
    n_pts = b.size

    if xt.ndim == 1:
        xt = xt[None, :]
    transpose = False
    sz_y, sz_x = xt.shape
    if sz_y == 1 and sz_x > 1:
        xt = xt.T
        transpose = True
        sz_y, sz_x = xt.shape

    buff = np.zeros((n_pts, sz_x))
    arr = np.vstack([buff, xt, buff])
    nan_li = np.isnan(arr)
    arr[nan_li] = 0.0
    f = _matlab_filtfilt(b, a, arr, axis=0)
    f[nan_li] = np.nan
    fxt = f[n_pts:-n_pts, :]

    if transpose:
        fxt = fxt.T
    return fxt


def normpdfcol2unity(array: np.ndarray, handle_neg: str = "level") -> np.ndarray:
    """Port of utils/normpdfcol2unity.m: scale each column to sum to 1.

    If ANY column contains a negative value, then (default 'level') EVERY column is
    shifted up by abs(min(column)) -- faithful to MATLAB, which applies the shift
    to all columns. NaN (0/0) results are flushed to 0.
    """
    array = np.array(array, dtype=float, copy=True)
    if np.any(array < 0):
        if handle_neg == "level":
            array = array + np.abs(array.min(axis=0, keepdims=True))
        elif handle_neg == "zero":
            array[array < 0] = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        out = array / array.sum(axis=0, keepdims=True)
    out[np.isnan(out)] = 0.0
    return out


# --------------------------------------------------------------------------- #
# Core p(x) extraction
# --------------------------------------------------------------------------- #
def get_pxt_core(x0_rows, x1_rows, n_states, fsm_wid, fsm_std, calc_x1=True):
    """Port of +pxTools/get_pxt_core.m.

    x0_rows / x1_rows: [nPoints x nEvents] arrays of 1-based states (NaN allowed).
    Returns (px_t0, px_t1), each [n_states x nEvents].
    """
    # MATLAB: N_PX0_POINTS = size(x0_rows,2) -- the number of EVENTS (columns), not
    # points. Irrelevant after normpdfcol2unity, but it keeps the calc_x1=False case
    # (navg = [0, N], pxtDataCell px1) finite: rows=0 but columns=nEvents.
    n0 = x0_rows.shape[1]
    n1 = x1_rows.shape[1]
    n_ev = x0_rows.shape[1]
    px_t0 = np.zeros((n_states, n_ev))
    px_t1 = np.zeros((n_states, x1_rows.shape[1]))
    for xi in range(1, n_states + 1):
        if x0_rows.size:
            px_t0[xi - 1, :] = np.sum(x0_rows == xi, axis=0) / n0
        if calc_x1:
            px_t1[xi - 1, :] = np.sum(x1_rows == xi, axis=0) / n1
        else:
            px_t1[xi - 1, :] = np.sum(x1_rows == xi, axis=0) / n0

    if fsm_wid > 0:
        kn = getgausskernel(fsm_wid, fsm_std)
        px_t0 = ffxt(kn, 1, px_t0)
        px_t1 = ffxt(kn, 1, px_t1)

    return normpdfcol2unity(px_t0), normpdfcol2unity(px_t1)


def get_pxt_from_xt(
    xt: np.ndarray,
    st,
    signal_levels: np.ndarray,
    navg=(20, 20),
    smoothwid: int = 0,
    smoothstd: float = 0.0,
    n_shift: int = 1,
    z_delay: int = 0,
):
    """Port of +pxTools/getPxtFromXt.m (1-D event vector, or 'all').

    st: 1-based sample indices of events (MATLAB convention), or the string 'all'.
    Returns (px_t0, px_t1, ind_x0, ind_x1); index arrays are MATLAB 1-based.
    """
    xt = np.asarray(xt, dtype=float).ravel()
    x_len = xt.size
    if isinstance(st, str) and st == "all":
        st = np.arange(1, x_len + 1, dtype=float)
    st = np.atleast_1d(np.asarray(st, dtype=float)).ravel()

    navg = np.atleast_1d(navg)
    n0 = int(navg[0])
    n1 = int(navg[1]) if navg.size > 1 else 0
    nshift = int(np.floor(n_shift))
    n_states = signal_levels.size - 1

    if st.size == 0:
        e = np.zeros((n_states, 0))
        return e, e.copy(), np.zeros((n0, 0)), np.zeros((n1, 0))

    st_row = st + nshift
    if navg.size > 1:
        shifts = np.arange(-n0 + 1, n1 + 1, dtype=float)
    else:
        shifts = np.arange(-n0 + 1, n0 + 1, dtype=float)
    indices = st_row[None, :] + shifts[:, None]

    if z_delay != 0:
        zd = np.zeros_like(indices)
        zd[nshift:, :] = z_delay  # MATLAB: zD(PX_NSHIFT+1:end,:) -- faithful quirk
        indices = indices + zd

    indices[indices < 1] = 1
    indices[indices > x_len] = x_len
    indices = matlab_round(indices)

    ind_x0 = indices[:n0, :]
    ind_x1 = indices[n0:, :]

    x_levels = matlab_discretize(xt, signal_levels)
    x0_rows = x_levels[ind_x0.astype(np.int64) - 1]
    x1_rows = x_levels[ind_x1.astype(np.int64) - 1]

    calc_x1 = np.count_nonzero(navg) > 1
    px_t0, px_t1 = get_pxt_core(x0_rows, x1_rows, n_states, smoothwid, smoothstd, calc_x1)
    return px_t0, px_t1, ind_x0, ind_x1


def get_trialwise_pxt_pair(
    xt: XtData,
    pp: PpData | None,
    xt_ch: int,
    pp_ch: int | None,
    trials=None,
    px_npoints=(20, 20),
    px_filter=(0, 0),
    px_shift: int = 1,
    px_delay: int = 0,
):
    """Port of +pxTools/getTrialwisePxt.m restricted to one xt channel and one pp unit.

    xt_ch / pp_ch are 0-based. If ``pp`` is None, distributions are computed for
    every sample ('all' mode, used for the background and shuffles).
    Requires ``xt`` to be discretized (signal_levels set).

    Returns four lists over trials: px0, px1, ix0, ix1 (ix* are MATLAB 1-based).
    Event sample index = round(fs_xt * spikeTime)  (getTrialwisePxt.m: conformedST).
    """
    trials = range(xt.n_trials) if trials is None else trials
    px0, px1, ix0, ix1 = [], [], [], []
    for tr in trials:
        c = xt.trials[tr][xt_ch]
        if c.signal_levels is None:
            raise RuntimeError("XtData must be discretized first (sdo.state.discretize_xt)")
        x = c.envelope if xt.data_field == "envelope" else c.extra[xt.data_field]
        if pp is None:
            st = "all"
        else:
            st = matlab_round(c.fs * pp.trials[tr][pp_ch].times)
        a, b, i0, i1 = get_pxt_from_xt(
            x, st, c.signal_levels,
            navg=px_npoints, smoothwid=px_filter[0], smoothstd=px_filter[1],
            n_shift=px_shift, z_delay=px_delay,
        )
        px0.append(a)
        px1.append(b)
        ix0.append(i0)
        ix1.append(i1)
    return px0, px1, ix0, ix1
