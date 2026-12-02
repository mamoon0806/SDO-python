"""Prediction error (H1-H7): port of sdoMultiMat.getPredictionError and what it calls.

Call graph (MATLAB, demo: smm.getPredictionError(xtdc, ppdc, 6, 4)):
  getConformedPxtDataCell(smm,'px0'/'px1') + pxtDataCell.import   -> pxt_import
  sdoMat.makeTransitionMatrices -> SAT.predict.getPredictionMatrices -> getH1..getH7
                                                                    -> get_prediction_matrices
  sdoMat.getPredictionPxt -> pxTools.predictPxtfromPx0 (-> SAT.sdoUtils.sdo_pxt)
                                                                    -> get_prediction_pxt
  SAT.predict.predictionError.computeError -> SAT.predict.calcPredictionError
                                                                    -> calc_prediction_error
  predictionError.testSignificance -> SAT.predict.testSig2           -> test_sig2

Parameters come from smm.pxProperties, i.e. sdoMultiMat's own properties:
px0DurationMs = -10, px1DurationMs = 10, nShift = 1, zDelay = 0, and
smoothingFilterWidth = smoothingFilterStd = 0 (sdoMultiMat.filterWid/filterStd defaults).
NOTE (faithful): so the prediction px0/px1 are NOT smoothed, although the SDO itself
(H7) was computed by populateSDOArray3 with its default pxFilter = [1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

from sdo.compute import SdoChannel
from sdo.io import PpData, XtData
from sdo.matlab import matlab_discretize, matlab_round
from sdo.px import get_pxt_from_xt, normpdfcol2unity
from sdo.sdo_utils import normsdo
from sdo.stirpd import get_perievent_indices

H_NAMES = ["t0t1", "gauss", "STA", "bck", "mkv", "staBck", "SDO"]  # H1..H7

# sdoMultiMat property defaults -> params.px (what getPredictionError uses)
PX_PROPERTIES = dict(px0DurationMs=-10, px1DurationMs=10, nShift=1, zDelay=0,
                     smoothingFilterWidth=0, smoothingFilterStd=0)


# --------------------------------------------------------------------------- #
# Small pxTools helpers
# --------------------------------------------------------------------------- #
def get_markov_from_xt(xt_arr: np.ndarray, n_bins: int) -> np.ndarray:
    """Port of +pxTools/getMarkovFromXt.m (conform=1, Normalization='column').

    Rows are successive time points, columns independent observations (a row vector
    is treated as one column). Unobserved start states keep a 1 on the diagonal.
    """
    x = np.asarray(xt_arr, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n_rows, n_cols = x.shape
    if (n_rows > 1) + (n_cols > 1) == 1 and n_rows == 1:
        x = x.T
    mkv = np.eye(n_bins)
    a, b = x[:-1, :], x[1:, :]
    edges = np.arange(1, n_bins + 2, dtype=float)
    for xx in range(1, n_bins + 1):
        xi = a == xx
        if not xi.any():
            continue
        x2 = b[xi]
        mkv[:, xx - 1] = _histcounts(x2, edges) / xi.sum()
    return mkv


def _histcounts(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """MATLAB histcounts(x, edges): [e_i, e_{i+1}), last bin closed; NaN/outside ignored."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    c, _ = np.histogram(x, bins=edges)  # numpy: last bin closed too
    return c.astype(float)


def get_x_from_px(px: np.ndarray, method: str = "max") -> np.ndarray:
    """Port of +pxTools/getXfromPx.m. Returns 1-based states (float)."""
    if method == "max":
        return np.argmax(px, axis=0).astype(float) + 1  # first maximum, as MATLAB max
    n = px.shape[0]
    if method == "mean":
        return matlab_round((px * np.arange(1, n + 1)[:, None]).sum(axis=0))
    if method == "median":
        return np.argmin(np.abs(np.cumsum(px, axis=0) - 0.5), axis=0).astype(float) + 1
    raise ValueError(method)


def get_h0_array(n_bins: int, wid: float = 0, std: float = 0, type_: str = "M",
                 normalize: bool = False) -> np.ndarray:
    """Port of +pxTools/getH0Array.m (wid is unused by the live code)."""
    h0 = np.eye(n_bins)
    if std > 0:
        xs = np.arange(-n_bins + 2, n_bins + 1, dtype=float)
        roll = sps.norm.pdf(xs, 1, std)
        for b in range(n_bins):
            h0[:, b] = np.roll(roll, b)[n_bins - 1:]
        if normalize:
            h0 = normpdfcol2unity(h0)
    if type_.upper() == "L":
        h0 = h0 - np.diag(h0.sum(axis=0))
    return h0


def sdo5_m(px0: np.ndarray, px1: np.ndarray) -> np.ndarray:
    """Joint output M of +SAT/+compute/sdo5.m (2-D, obswise=0, rescale=1): px1 px0' / N."""
    return px1 @ px0.T / px0.shape[1]


def sdotype(mat: np.ndarray) -> str:
    """Port of +SAT/+sdoUtils/sdotype.m."""
    tol = 1 / np.sqrt(mat.shape[0])
    return "M" if (np.count_nonzero(mat < 0) == 0 and mat.sum() > tol) else "L"


def sdo_pxt(sdo: np.ndarray, px0: np.ndarray, n_steps: float = 1, alpha: float = 1) -> np.ndarray:
    """Port of +SAT/+sdoUtils/sdo_pxt.m (scalar alpha, as predictPxtfromPx0 passes 1)."""
    pxt = px0.copy()
    t = 1
    while t <= n_steps:
        pxt = pxt + sdo @ (alpha * pxt)
        t += 1
    r = n_steps - np.floor(n_steps)
    if r > 0:
        pxt = pxt + (sdo * r) @ (alpha * pxt)
    return normpdfcol2unity(pxt)


def predict_pxt_from_px0(mat: np.ndarray, px0: np.ndarray, n_intervals: float = 1) -> np.ndarray:
    """Port of +pxTools/predictPxtfromPx0.m."""
    n = mat.shape[0]
    whole = np.isclose(n_intervals, round(n_intervals), rtol=0, atol=1e-12)
    mtype = sdotype(mat)
    if not whole and mtype == "M":
        mat, mtype = mat - np.eye(n), "L"
    if mtype == "M":
        return normpdfcol2unity(np.linalg.matrix_power(mat, int(round(n_intervals)))) @ px0
    return sdo_pxt(mat, px0, n_intervals, 1)


# --------------------------------------------------------------------------- #
# pxtDataCell.import
# --------------------------------------------------------------------------- #
@dataclass
class PxtData:
    """Subset of a pxtDataCell after import (fields used by the prediction error)."""

    data: np.ndarray  # [nStates x nEvents]
    data_x: np.ndarray  # getXfromPx(data, 'max')
    xs: np.ndarray  # state at spike
    n_events: int
    markov_matrix: np.ndarray
    background_mkv: np.ndarray
    dura_ms: float
    names: list = field(default_factory=list)


def pxt_import(xt: XtData, pp: PpData, xt_ch: int, pp_ch: int, dura_ms: float,
               n_shift: int = 1, z_delay: int = 0, filter_wid: float = 0,
               filter_std: float = 0) -> PxtData:
    """Port of pxtDataCell.import (includeShuffles=0, calculateStirpd=0). Channels 0-based.

    Faithful details: trials are zero-padded to the longest trial (getTensor 'pad') and
    concatenated, so windows are clamped only at the ends of the concatenated signal and
    may run into the padding (state 0 -> not counted) or the next trial. The state signal
    is re-discretized with edges 1:nStates+1.
    NOT ported: backgroundPx (histcounts with automatic bin edges; unused downstream).
    """
    n_states = xt.n_bins
    fs = xt.fs
    if dura_ms > 0:
        n0, n1 = 0, int(matlab_round(fs / 1000 * dura_ms))
    else:
        n0, n1 = int(abs(matlab_round(fs / 1000 * dura_ms))), 0
    sigs = [xt.trials[tr][xt_ch].state_signal for tr in range(xt.n_trials)]
    xt_len = max(s.size for s in sigs)
    x_data = np.zeros((xt_len, xt.n_trials))
    for tr, s in enumerate(sigs):
        x_data[: s.size, tr] = s
    flat = x_data.reshape(-1, order="F")

    st, xs = [], []
    for tr in range(xt.n_trials):
        idx = matlab_round(pp.trials[tr][pp_ch].times * fs)  # getRasterIndices
        if idx.size:
            xs.append(sigs[tr][idx.astype(np.int64) - 1])
            st.append(idx + tr * xt_len)
    st = np.concatenate(st) if st else np.zeros(0)
    xs = np.concatenate(xs) if xs else np.zeros(0)

    p0, p1, ix0, ix1 = get_pxt_from_xt(flat, st, np.arange(1, n_states + 2, dtype=float),
                                       navg=(n0, n1), smoothwid=filter_wid,
                                       smoothstd=filter_std, n_shift=n_shift, z_delay=z_delay)
    if dura_ms < 0:
        data, ix, ii, name = p0, ix0, n0 + z_delay, "t0_actual"
    else:
        data, ix, ii, name = p1, ix1, n1 + z_delay, "t1_actual"
    mkv_data = flat[ix.astype(np.int64) - 1]
    bk = np.vstack([flat[: flat.size - ii], flat[ii:]])
    return PxtData(
        data=data, data_x=get_x_from_px(data), xs=xs, n_events=data.shape[1],
        markov_matrix=get_markov_from_xt(mkv_data, n_states),
        background_mkv=get_markov_from_xt(bk, n_states),
        dura_ms=dura_ms, names=[name],
    )


# --------------------------------------------------------------------------- #
# Hypothesis matrices (getPredictionMatrices, type 'L', staMethod 'px')
# --------------------------------------------------------------------------- #
def get_h3(n_states, at0, at1, levels, type_="L", method="px"):
    """Port of +SAT/+predict/+matrices/getH3.m. Returns (normMat, L_mat, M_mat)."""
    n0 = at0.shape[0]
    n1 = at1.shape[0]
    if method in ("dpx", "effect"):
        s_raw = np.vstack([at0, at1]).mean(axis=1)
        s = s_raw - at0.mean()
        px0_t = np.zeros((n_states, n_states))
        px1_t = np.zeros((n_states, n_states))
        edges = np.arange(1, n_states + 2, dtype=float)
        for x in range(n_states):  # 0-based x; MATLAB x+1
            lv = levels
            if not np.any(np.isinf(lv[x:x + 2])):
                ml = lv[x:x + 2].mean()
            elif np.isinf(lv[x]):
                ml = lv[x + 1] - (lv[x + 2] - lv[x + 1]) / 2
            else:  # MATLAB: signalLevels(x) + diff(signalLevels(x-2:x-1))/2  (1-based x)
                ml = lv[x] + (lv[x - 1] - lv[x - 2]) / 2
            xx = matlab_discretize(s + ml, levels)
            c0 = _histcounts(xx[:n0], edges)
            c1 = _histcounts(xx[n0:n0 + n1], edges)
            px0_t[:, x] = c0 / n0
            px1_t[:, x] = c1 / n1
        m_arr = sdo5_m(px0_t, px1_t)
        # getH6 only uses the third output (M_arr); the L outputs of sdo5 are not ported.
        return (None if type_ == "L" else m_arr), None, m_arr
    # 'px' / 'average'
    x0 = matlab_discretize(at0, levels)
    x1 = matlab_discretize(at1, levels)
    edges = np.arange(0, levels.size, dtype=float)  # MATLAB [0:length(signalLevels)-1]
    c0 = _histcounts(x0 - 0.5, edges)
    c1 = _histcounts(x1 - 0.5, edges)
    px0 = c0 / x0.size
    px1 = c1 / x1.size
    px0_min = np.maximum(px0, 1e-10)
    l_norm = px1[:, None] @ np.ones((1, n_states)) - np.eye(n_states)
    l_arr = l_norm @ np.diag(px0_min)
    m_arr = px1[:, None] @ px0[None, :]
    return (l_norm if type_ == "L" else m_arr), l_arr, m_arr


def perievent_envelope(xt: XtData, pp: PpData, xt_ch: int, pp_ch: int, n_px0=20, n_px1=20,
                       n_shift=1, z_delay=0):
    """at0 / at1 of getPredictionMatrices: data-field values at ppdc.getPerieventIndices.

    Indices are clamped at round(ppdc.trTimeLen(tr)*fs) of the FULL ppDataCell
    (subsample keeps trTimeLen), as in the STIRPD path. Returns [n x nEvents] arrays.
    """
    fs = xt.fs
    tr_len = pp.tr_time_len
    a0, a1 = [], []
    for tr in range(xt.n_trials):
        times = pp.trials[tr][pp_ch].times
        if times.size == 0:
            continue
        st = matlab_round(times * fs)
        i0, i1 = get_perievent_indices(st, n_shift=n_shift, z_delay=z_delay, t0_npoints=n_px0,
                                       t1_npoints=n_px1, max_len=matlab_round(tr_len[tr] * fs))
        c = xt.trials[tr][xt_ch]
        x = c.envelope if xt.data_field == "envelope" else c.extra[xt.data_field]
        a0.append(x[i0.astype(np.int64) - 1])
        a1.append(x[i1.astype(np.int64) - 1])
    return np.hstack(a0), np.hstack(a1)


def get_prediction_matrices(ch: SdoChannel, u: int, at0: np.ndarray, at1: np.ndarray,
                            px: dict = PX_PROPERTIES, fs: float = 2000.0) -> dict:
    """Port of +SAT/+predict/getPredictionMatrices.m (type 'L', staMethod 'px').

    Returns {name: [N x N]} in the order H1..H7 (H_NAMES).
    """
    n = ch.sdos[u].shape[0]
    levels = np.asarray(ch.levels, dtype=float)
    n_px1 = int(matlab_round(px["px1DurationMs"] * fs / 1000))
    xt0 = matlab_discretize(at0, levels)
    H = {}
    H["t0t1"] = np.zeros((n, n))  # H1
    m2 = get_h0_array(n, max(1, px["smoothingFilterWidth"]), max(1, px["smoothingFilterStd"]))
    H["gauss"] = m2 - np.diag(m2.sum(axis=0))  # H2
    H["STA"] = get_h3(n, at0, at1, levels, "L", "px")[0]  # H3
    H["bck"] = normsdo(ch.bkgrnd_sdo, ch.bkgrnd_joint_sdo)[0]  # H4
    mk = np.linalg.matrix_power(get_markov_from_xt(xt0, n), n_px1)  # H5 ('static')
    H["mkv"] = mk - np.diag(mk.sum(axis=0))
    # H6: normsdo(jBkgd, jBkgd) * normsdo(staM, staM), STA from getH3 'dpx'
    sta_m = get_h3(n, at0, at1, levels, "L", "dpx")[2]
    h_conv = normsdo(ch.bkgrnd_joint_sdo, ch.bkgrnd_joint_sdo)[0] @ normsdo(sta_m, sta_m)[0]
    H["staBck"] = h_conv - np.diag(h_conv.sum(axis=0))
    H["SDO"] = normsdo(ch.sdos[u], ch.sdos_joint[u])[0]  # H7
    return H


def get_prediction_pxt(H: dict, px0: PxtData) -> dict:
    """Port of sdoMat.getPredictionPxt: predictPxtfromPx0(H_h, px0.data) for each h."""
    return {k: predict_pxt_from_px0(m, px0.data) for k, m in H.items()}


# --------------------------------------------------------------------------- #
# Error metrics
# --------------------------------------------------------------------------- #
def kl_div_cols(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Port of +pxTools/KLDiv.m with DIM = 1 (eps 1e-5, log2), per column."""
    p = p + 1e-5
    q = q + 1e-5
    p = p / p.sum(axis=0, keepdims=True)
    q = q / q.sum(axis=0, keepdims=True)
    return (p * np.log2(p / q)).sum(axis=0)


def cvm(px_edf: np.ndarray, px_model: np.ndarray, smooth_ref: bool = True) -> np.ndarray:
    """Port of +pxTools/cvm.m (one model, SMOOTH_HH = 0)."""
    n = px_edf.shape[0]
    if smooth_ref:
        px_edf = get_h0_array(n, 1, 1, "M", normalize=True) @ px_edf
    else:
        n = n + 1
    d = np.cumsum(px_edf, axis=0) - np.cumsum(px_model, axis=0)
    return (d**2).sum(axis=0) / (n - 1)


def log_likelihood(pd_px: np.ndarray, obs_px: np.ndarray) -> np.ndarray:
    """Port of +pxTools/getLikelihood.m ('log', method 'continuous' -> 1 - cvm(obs, pd, 1))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log(1 - cvm(obs_px, pd_px, True))
    inf = np.isinf(v)
    if inf.any():
        v[inf] = v[~inf].min()
    return v


def dstat(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Port of +pxTools/dstat.m: max |ecdf difference| per column."""
    return np.abs(np.cumsum(p0, axis=0) - np.cumsum(p1, axis=0)).max(axis=0)


def calc_prediction_error(x0_states, x1_states, pd_states: dict, x1_px, pd_px: dict,
                          n_bins: int, ref_name: str = "t1_actual") -> list[dict]:
    """Port of +SAT/+predict/calcPredictionError.m (struct input). One dict per hypothesis.

    *_running_x_state are lists of nBins arrays (None where MATLAB leaves [] for states
    without events).
    """
    out = []
    for name in pd_states:
        pds = pd_states[name]
        pdp = pd_px[name]
        d = x1_states - pds
        e = dict(fieldname=name, reference=ref_name, dof_px_correct=0, x0States=x0_states,
                 predicted_px=pdp,
                 L0_running=~np.isclose(d, 0, rtol=0, atol=1e-12),
                 L1_running=np.abs(d), L2_running=d**2, L_inf=np.max(np.abs(d)))
        for k in ("L0", "L1", "L2"):
            e[f"{k}_x_state"] = np.zeros(n_bins)
            e[f"{k}_running_x_state"] = [None] * n_bins
        for xx in range(1, n_bins + 1):
            sel = x0_states == xx
            if not sel.any():
                continue
            dd = x1_states[sel] - pds[sel]
            l0 = ~np.isclose(dd, 0, rtol=0, atol=1e-12)
            l1 = np.abs(dd)
            for k, v in (("L0", l0), ("L1", l1), ("L2", l1**2)):
                e[f"{k}_running_x_state"][xx - 1] = v
                e[f"{k}_x_state"][xx - 1] = v.sum()
        e["KLD"] = kl_div_cols(pdp, x1_px)
        e["logLikelihood"] = log_likelihood(pdp, x1_px)
        e["DStat"] = dstat(pdp, x1_px)
        out.append(e)
    return out


SCALAR_FIELDS = ["L0_running", "L1_running", "L2_running", "KLD", "logLikelihood"]
STATEWISE_FIELDS = ["L0_running_x_state", "L1_running_x_state", "L2_running_x_state"]


@dataclass
class PredictionError:
    """Port of the SAT.predict.predictionError object (fields used by the demo)."""

    error_struct: list[dict]
    ground_truth: dict
    test_name: list[str]
    ref_name: str
    hypothesis_matrices: dict
    p_val: float = 0.05
    n_shuffles: int = 1000
    error_sig_hh: list | None = None
    error_sig_xwise: list | None = None

    def plot(self, reference: str = "x1", rng=None) -> dict:
        """predictionError.plot -> plotErrorStruct: the 17 figures, {name: figure}."""
        from .plot.prediction import plot_prediction_error
        return plot_prediction_error(self, reference=reference, rng=rng)


def compute_error(pd_px1: dict, px1: PxtData, H: dict, n_states: int, rng=None,
                  test_significance: bool = True) -> PredictionError:
    """Port of predictionError.computeError (use_obs = 1, smooth = 0)."""
    x1_states = get_x_from_px(px1.data)
    pd_states = {k: get_x_from_px(v) for k, v in pd_px1.items()}
    x0_states = pd_states[next(iter(pd_states))]  # H1 prediction == px0 -> 'x0'
    es = calc_prediction_error(x0_states, x1_states, pd_states, px1.data, pd_px1, n_states,
                               px1.names[0])
    pe = PredictionError(
        error_struct=es, ground_truth=dict(px=px1.data, xs=px1.xs, x1=px1.data_x),
        test_name=list(pd_px1), ref_name=px1.names[0], hypothesis_matrices=H)
    if test_significance:
        test_significance_(pe, rng=rng)
    return pe


# --------------------------------------------------------------------------- #
# testSig2
# --------------------------------------------------------------------------- #
def _kruskalwallis(x: np.ndarray, groups: np.ndarray):
    """MATLAB kruskalwallis (tie-corrected chi-square). Returns (p, stats dict)."""
    x = np.asarray(x, dtype=float).ravel()
    g = np.asarray(groups).ravel()
    ok = ~np.isnan(x)
    x, g = x[ok], g[ok]
    gn = np.unique(g)
    r = sps.rankdata(x)
    n_all = x.size
    _, t = np.unique(x, return_counts=True)
    sumt = float(np.sum(t**3 - t))
    n = np.array([np.sum(g == k) for k in gn], dtype=float)
    meanranks = np.array([r[g == k].mean() for k in gn])
    ss = np.sum(n * (meanranks - (n_all + 1) / 2) ** 2)
    h = 12 * ss / (n_all * (n_all + 1))
    corr = 1 - sumt / (n_all**3 - n_all)
    h = h / corr if corr > 0 else np.nan
    p = sps.chi2.sf(h, gn.size - 1)
    return p, dict(meanranks=meanranks, n=n, sumt=sumt, groups=gn, chi2=h)


def _multcompare_kw_bonferroni(st: dict, alpha: float = 0.05) -> np.ndarray:
    """MATLAB multcompare(kwstats, 'CriticalValueType','bonferroni') -> c [k x 6].

    Columns: group i, group j, lower CI, mean-rank difference, upper CI, adjusted p.
    """
    m, n = st["meanranks"], st["n"]
    N = n.sum()
    var = N * (N + 1) / 12 - st["sumt"] / (12 * (N - 1))
    ng = m.size
    pairs = [(i, j) for i in range(ng) for j in range(i + 1, ng)]
    k = len(pairs)
    crit = sps.norm.ppf(1 - alpha / (2 * k))
    rows = []
    for i, j in pairs:
        d = m[i] - m[j]
        se = np.sqrt(var * (1 / n[i] + 1 / n[j]))
        p = min(1.0, 2 * sps.norm.sf(abs(d) / se) * k) if se > 0 else 1.0
        rows.append([i + 1, j + 1, d - crit * se, d, d + crit * se, p])
    return np.array(rows)


def _bootstrp_sum(rng, n_boot: int, data: np.ndarray) -> np.ndarray:
    """MATLAB bootstrp(n, @sum, data): resample rows with replacement, sum columns."""
    data = np.asarray(data, dtype=float)
    idx = rng.integers(0, data.shape[0], size=(n_boot, data.shape[0]))
    return data[idx].sum(axis=1)


def get_cohen_d(x: np.ndarray) -> np.ndarray:
    """Port of +pxTools/getCohenD.m."""
    x = np.asarray(x, dtype=float)
    k = x.shape[1]
    mu = x.mean(axis=0)
    out = np.zeros((k, k))
    with np.errstate(invalid="ignore", divide="ignore"):
        for a in range(k):
            for b in range(k):
                out[a, b] = (mu[a] - mu[b]) / np.std(x[:, [a, b]].ravel(), ddof=1)
    return out


def test_sig2(error_struct: list[dict], scalar_fields=SCALAR_FIELDS,
              statewise_fields=STATEWISE_FIELDS, n_shuffles: int = 1000, alpha: float = 0.05,
              rng=None):
    """Port of +SAT/+predict/testSig2.m. Returns (populationStats, xWiseStats) lists of dicts.

    Random part: bootstrp (numpy rng; matched statistically). Faithful quirk: for the
    state-wise fields SKIP_MULTICOMP = (nchoosek(nStates,2) < 5000), i.e. the multiple
    comparison is skipped exactly when it is small, so HxH_multicomp stays empty.
    """
    rng = np.random.default_rng() if rng is None else rng
    crit = sps.t.ppf([alpha / 2, 1 - alpha / 2], n_shuffles - 1)
    n_hh = len(error_struct)
    out = []
    for name in list(scalar_fields) + list(statewise_fields):
        S = dict(errorMetric=name, alpha=alpha)
        if name in statewise_fields:
            x_data = [e[name] for e in error_struct]  # n_hh lists of nStates arrays/None
            n_states = len(x_data[0])
            c_len = [0 if v is None else v.size for v in x_data[0]]
            group = np.repeat(np.arange(1, n_states + 1), c_len)
            p = np.zeros(n_hh)
            kw = []
            for h in range(n_hh):
                col = np.concatenate([v for v in x_data[h] if v is not None]).astype(float)
                p[h], st = _kruskalwallis(col, group)
                kw.append(st)
            skip_multicomp = n_states * (n_states - 1) // 2 < 5000
            S.update(kruskalWallis_pval=p, kruskalWallis_stats=kw,
                     multicompare_tbl=[None] * n_hh,
                     HxH_multicomp=[None] * n_hh if skip_multicomp else None)
            x_bar, x_std, ci, chd = [], [], [], []
            for h in range(n_hh):
                mean = np.zeros(n_states)
                sd = np.zeros(n_states)
                c = np.zeros((2, n_states))
                sums = np.zeros((n_shuffles, n_states))
                for xx in range(n_states):
                    v = x_data[h][xx]
                    if v is None or v.size == 0:
                        continue
                    if v.size == 1:
                        sums[:, xx] = float(v[0])
                    else:
                        sums[:, xx] = _bootstrp_sum(rng, n_shuffles, v.astype(float)[:, None])[:, 0]
                    mean[xx] = sums[:, xx].mean()
                    sd[xx] = sums[:, xx].std(ddof=1)
                    se = sd[xx] / np.sqrt(n_shuffles)
                    c[:, xx] = [mean[xx] + crit[0] * se, mean[xx] + crit[1] * se]
                x_bar.append(mean)
                x_std.append(sd)
                ci.append(c)
                chd.append(get_cohen_d(sums))
        else:
            x_data = np.vstack([np.asarray(e[name], dtype=float) for e in error_struct])
            n_ev = x_data.shape[1]
            p, st = _kruskalwallis(x_data.T.ravel(order="F"),
                                   np.repeat(np.arange(1, n_hh + 1), n_ev))
            mc = _multcompare_kw_bonferroni(st, 0.05)
            hxh = np.zeros((n_hh, n_hh), dtype=bool)
            for row in mc:
                hxh[int(row[0]) - 1, int(row[1]) - 1] = row[5] < alpha
            S.update(kruskalWallis_pval=p, kruskalWallis_stats=st, multicompare_tbl=mc,
                     HxH_multicomp=hxh)
            sums = _bootstrp_sum(rng, n_shuffles, x_data.T)
            x_bar = sums.mean(axis=0)
            x_std = sums.std(axis=0, ddof=1)
            se = x_std / np.sqrt(n_shuffles)
            ci = np.vstack([x_bar + crit[0] * se, x_bar + crit[1] * se])
            chd = get_cohen_d(sums)
        S.update(bootstrap_mean=x_bar, bootstrap_std=x_std, confidenceInterval=ci, cohensD=chd)
        out.append(S)
    return out[: len(scalar_fields)], out[len(scalar_fields):]


def test_significance_(pe: PredictionError, alpha: float | None = None, rng=None):
    """predictionError.testSignificance."""
    alpha = pe.p_val if alpha is None else alpha
    pe.error_sig_hh, pe.error_sig_xwise = test_sig2(pe.error_struct, alpha=alpha, rng=rng)
    pe.p_val = alpha
    return pe


# --------------------------------------------------------------------------- #
# sdoMultiMat.getPredictionError
# --------------------------------------------------------------------------- #
def get_prediction_error(sdo: list[SdoChannel], xt: XtData, pp: PpData, xt_ch: int, pp_ch: int,
                         rng=None, test_significance: bool = True,
                         px: dict = PX_PROPERTIES):
    """Port of sdoMultiMat.getPredictionError (plot = 0). Channels 0-based.

    Returns (PredictionError, extras) where extras holds px0, px1, H, pd_px1, at0, at1.
    """
    kw = dict(n_shift=px["nShift"], z_delay=px["zDelay"],
              filter_wid=px["smoothingFilterWidth"], filter_std=px["smoothingFilterStd"])
    px0 = pxt_import(xt, pp, xt_ch, pp_ch, px["px0DurationMs"], **kw)
    px1 = pxt_import(xt, pp, xt_ch, pp_ch, px["px1DurationMs"], **kw)
    n0 = int(abs(matlab_round(px["px0DurationMs"] * xt.fs / 1000)))
    n1 = int(matlab_round(px["px1DurationMs"] * xt.fs / 1000))
    at0, at1 = perievent_envelope(xt, pp, xt_ch, pp_ch, n0, n1, px["nShift"], px["zDelay"])
    ch = sdo[xt_ch]
    H = get_prediction_matrices(ch, pp_ch, at0, at1, px, xt.fs)
    pd = get_prediction_pxt(H, px0)
    pe = compute_error(pd, px1, H, xt.n_bins, rng=rng, test_significance=test_significance)
    return pe, dict(px0=px0, px1=px1, H=H, pd_px1=pd, at0=at0, at1=at1)


# Names mirror MATLAB (testSig2 / testSignificance); stop pytest from collecting them.
test_sig2.__test__ = False
test_significance_.__test__ = False
