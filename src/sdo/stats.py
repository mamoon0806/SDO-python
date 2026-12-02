"""SDO significance statistics.

Ports of (live code only; large parts of performStats.m / testStatSig.m are block-commented):
  - +SAT/+compute/performStats.m
  - +SAT/+compute/testStatSig.m          (fit_dist = 0: empirical-CDF thresholds)
  - +SAT/+compute/KLDMeasures.m
  - +pxTools/KLDiv.m
  - +SAT/+sdoUtils/get_UnitBkgdShuff_Matrices.m   (shuffles present, reparameterize = 1)
  - utils/matTriangle_up_down_difference.m

Array convention: every SDO is handled as a 3-D array [N x N x Z] (Z = 1 for a single
matrix, Z = nShuffles for a stack), mirroring MATLAB's implicit 3-D broadcasting.
Results keep MATLAB's dimensions (e.g. a per-shuffle scalar is [1 x 1 x Z]); use
np.squeeze to compare with scipy-loaded MATLAB output.
"""

from __future__ import annotations

import numpy as np

from .compute import SdoChannel
from .px import normpdfcol2unity

S_FIELDS = ("Unit", "Bkgd", "Shuff", "MeanShuff")
KLD_EPS = 1e-5  # KLDiv.m


def _3d(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[:, :, None] if a.ndim == 2 else a


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def kl_div(px1, px2, dims=None):
    """Port of +pxTools/KLDiv.m. ``dims`` are MATLAB 1-based dimensions to normalise
    and sum over (None -> vectorise everything into a single distribution)."""
    px1 = np.asarray(px1, dtype=float) + KLD_EPS
    px2 = np.asarray(px2, dtype=float) + KLD_EPS
    if dims is None:
        a = px1.ravel(order="F")
        b = px2.ravel(order="F")
        a = a / a.sum()
        b = b / b.sum()
        return np.sum(a * np.log2(a / b))
    axes = tuple(d - 1 for d in dims)
    s1 = px1.sum(axis=axes, keepdims=True)
    s2 = px2.sum(axis=axes, keepdims=True)
    px1 = px1 * (1.0 / s1)
    px2 = px2 * (1.0 / s2)
    return np.sum(px1 * np.log2(px1 / px2), axis=axes, keepdims=True)


def kld_measures(m1, m2):
    """Port of +SAT/+compute/KLDMeasures.m -> (KL2D, KLpx0, KLpx1_x0).

    KL2D [1x1xZ] over the whole joint matrix; KLpx0 [1x1xZ] between the column sums
    (pre-spike distributions); KLpx1_x0 [1xNxZ] column-wise between conditionals.
    """
    m1, m2 = _3d(m1), _3d(m2)
    kl2d = kl_div(m1, m2, (1, 2))
    klpx0 = kl_div(m1.sum(axis=0, keepdims=True), m2.sum(axis=0, keepdims=True), (1, 2))
    klpx1_x0 = kl_div(normpdfcol2unity(m1), normpdfcol2unity(m2), (1,))
    return kl2d, klpx0, klpx1_x0


def mat_triangle_up_down_difference(sdo) -> np.ndarray:
    """Port of utils/matTriangle_up_down_difference.m -> [1 x N x Z]:
    per column, sum(below-diagonal) - sum(above-diagonal) (net transition to higher states)."""
    sdo = _3d(sdo)
    up = np.tril(np.ones(sdo.shape[:2]), -1)[:, :, None] * sdo
    dn = np.triu(np.ones(sdo.shape[:2]), 1)[:, :, None] * sdo
    return (up - dn).sum(axis=0, keepdims=True)


def _normsdo_3d(d_sdo, j_sdo):
    """normsdo.m ('px0') for [N x N x Z] stacks (dNSdo only)."""
    d_sdo, j_sdo = _3d(d_sdo), _3d(j_sdo)
    norm_mat = np.broadcast_to(j_sdo.sum(axis=0, keepdims=True), j_sdo.shape).copy()
    norm_mat[norm_mat == 0] = 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        d_n = d_sdo / norm_mat
    d_n[np.isnan(d_n)] = 0.0
    return d_n


def reparameterize_sdo_3d(l_stack, j_stack, px0) -> np.ndarray:
    """reparameterizeSdo.m for stacks: normsdo(L, J) .* lambda, lambda = colsum(px0)/sum."""
    px0 = np.asarray(px0, dtype=float)
    lam = px0.sum(axis=0) if (px0.ndim == 2 and px0.shape[0] == px0.shape[1]) else px0.ravel()
    lam = lam / lam.sum()
    return _normsdo_3d(l_stack, j_stack) * lam[None, :, None]


def get_unit_bkgd_shuff_matrices(ch: SdoChannel, u: int):
    """Port of get_UnitBkgdShuff_Matrices.m (raw shuffles present, reparameterize = 1).

    Returns (dSdo, jSdo, rdSdo, rjSdo): dicts keyed by S_FIELDS of [N x N x Z] arrays.
    Unit/Bkgd/Shuff are reparameterised to the unit's p(x0); MeanShuff of the
    reparameterised dicts is the MEAN OF THE REPARAMETERISED SHUFFLES.
    """
    sh = ch.shuffles[u]
    d = {"Unit": _3d(ch.sdos[u]), "Bkgd": _3d(ch.bkgrnd_sdo)}
    j = {"Unit": _3d(ch.sdos_joint[u]), "Bkgd": _3d(ch.bkgrnd_joint_sdo)}
    if sh.get("SDOJointShuff") is None:
        raise NotImplementedError(
            "Raw shuffles required (MATLAB's generateShuffleMatrices fallback is not ported)"
        )
    d["Shuff"] = _3d(sh["SDOShuff"])
    j["Shuff"] = _3d(sh["SDOJointShuff"])
    d["MeanShuff"] = d["Shuff"].mean(axis=2, keepdims=True)
    j["MeanShuff"] = j["Shuff"].mean(axis=2, keepdims=True)

    unit_j = ch.sdos_joint[u]
    rd, rj = dict(d), dict(j)
    for f in S_FIELDS[:3]:
        rj[f] = reparameterize_sdo_3d(j[f], j[f], unit_j)
        rd[f] = reparameterize_sdo_3d(d[f], j[f], unit_j)
    rj["MeanShuff"] = rj["Shuff"].mean(axis=2, keepdims=True)
    rd["MeanShuff"] = rd["Shuff"].mean(axis=2, keepdims=True)
    return d, j, rd, rj


# --------------------------------------------------------------------------- #
# performStats
# --------------------------------------------------------------------------- #
def perform_stats(sdo: list[SdoChannel], use_xt=None, use_pp=None) -> list[SdoChannel]:
    """Port of performStats.m (live code: lines 60-145, 270).

    For every ordered pair (x1, x2) of {Unit, Bkgd, Shuff, MeanShuff}, stores in
    ``stats[u]['comparisons'][f'{x1}_v_{x2}']``:
      kld_px0_px0Normed, kld2_px1px0_px0Normed, kld_px1_x0_px0Normed = KLDMeasures(jSdo.x1, rjSdo.x2)
      kld_px0_raw,       kld2_px1px0_raw,       kld_px1_x0_raw       = KLDMeasures(jSdo.x1, jSdo.x2)
      (NOTE, faithful: KLDMeasures returns [KL2D, KLpx0, KLpx1_x0], so 'kld_px0_*' holds the
       2-D KL and 'kld2_px1px0_*' holds the px0 KL -- the names are swapped in MATLAB.)
      sse_sdoMat_px0Normed  = sum((rdSdo.x1 - rdSdo.x2).^2, [1,2])
      sse_px1px0_px0Normed  = sum((rjSdo.x1 - rjSdo.x2).^2, [1,2])
      se_upDown_xWise_raw / _px0Normed, sse_upDown_raw / _px0Normed (matTriangle_up_down_difference)
    """
    use_xt = range(len(sdo)) if use_xt is None else use_xt
    for m in use_xt:
        ch = sdo[m]
        pp_list = range(len(ch.sdos)) if use_pp is None else use_pp
        for u in pp_list:
            d, j, rd, rj = get_unit_bkgd_shuff_matrices(ch, u)
            comps = {}
            ud_raw = {f: mat_triangle_up_down_difference(d[f]) for f in S_FIELDS}
            ud_px0 = {f: mat_triangle_up_down_difference(rd[f]) for f in S_FIELDS}
            for x1 in S_FIELDS:
                for x2 in S_FIELDS:
                    c = {}
                    (c["kld_px0_px0Normed"], c["kld2_px1px0_px0Normed"],
                     c["kld_px1_x0_px0Normed"]) = kld_measures(j[x1], rj[x2])
                    (c["kld_px0_raw"], c["kld2_px1px0_raw"],
                     c["kld_px1_x0_raw"]) = kld_measures(j[x1], j[x2])
                    c["sse_sdoMat_px0Normed"] = ((rd[x1] - rd[x2]) ** 2).sum(axis=(0, 1), keepdims=True)
                    c["sse_px1px0_px0Normed"] = ((rj[x1] - rj[x2]) ** 2).sum(axis=(0, 1), keepdims=True)
                    c["se_upDown_xWise_raw"] = (ud_raw[x1] - ud_raw[x2]) ** 2
                    c["se_upDown_xWise_px0Normed"] = (ud_px0[x1] - ud_px0[x2]) ** 2
                    c["sse_upDown_raw"] = ((ud_raw[x1] - ud_raw[x2]) ** 2).sum(axis=1, keepdims=True)
                    c["sse_upDown_px0Normed"] = ((ud_px0[x1] - ud_px0[x2]) ** 2).sum(axis=1, keepdims=True)
                    comps[f"{x1}_v_{x2}"] = c
            ch.stats[u]["comparisons"] = comps
    return sdo


# --------------------------------------------------------------------------- #
# testStatSig
# --------------------------------------------------------------------------- #
STAT_TESTS = (
    "kld_px0_raw",
    "kld2_px1px0_px0Normed",
    "sse_sdoMat_px0Normed",
    "sse_px1px0_px0Normed",
    "se_upDown_xWise_raw",
    "sse_upDown_raw",
)


def matlab_ecdf(samples: np.ndarray):
    """MATLAB [F, X] = ecdf(y): X = [min(y); unique sorted y], F = [0; cumsum(counts)/n]."""
    y = np.asarray(samples, dtype=float).ravel()
    y = y[~np.isnan(y)]
    xs, counts = np.unique(y, return_counts=True)
    f = np.concatenate([[0.0], np.cumsum(counts) / y.size])
    x = np.concatenate([[xs[0]], xs])
    return f, x


def data_at_percentile(xt, pct: float) -> float:
    """Port of utils/dataAtPercentile.m: sorted(xt)[max(round(len*pct), 1)] (1-based)."""
    from .matlab import matlab_round

    if pct > 1:
        pct = pct / 100
    xts = np.sort(np.asarray(xt, dtype=float).ravel())
    return float(xts[int(max(matlab_round(xts.size * pct), 1)) - 1])


def sig_ssquared_calculator(shuff, unit, sig_pval: float, z_transform: bool = False):
    """Port of utils/sigSSquaredCalculator.m -> (isSig, ssqrd, stat).

    shuff: [A x B x Z] (MATLAB dims); unit: [A x B]. stat = SSE of unit from the
    shuffle mean; ssqrd = the same for each shuffle. Sums run over MATLAB's first
    non-singleton dimension, then over the remaining one if both A, B > 1.
    """
    shuff = np.asarray(shuff, dtype=float)
    if shuff.ndim == 2:
        shuff = shuff[:, :, None]
    unit = np.atleast_2d(np.asarray(unit, dtype=float))
    x_dim, y_dim, z_dim = shuff.shape
    n_pop = int(x_dim > 1) + int(y_dim > 1)
    mean_shuff = shuff.mean(axis=2)
    if z_transform:
        std_shuff = shuff.std(axis=2, ddof=1)
        std_shuff[std_shuff == 0] = 1.0
        shuff = (shuff - mean_shuff[:, :, None]) / std_shuff[:, :, None]
        unit = (unit - mean_shuff) / std_shuff
        # Faithful: MATLAB does NOT recompute meanShuff after z-scoring; the original
        # (un-z-scored) mean is subtracted from the z-scored data below.
    first = 0 if x_dim > 1 else 1  # MATLAB sum() default: first non-singleton dim
    stat = ((unit - mean_shuff) ** 2).sum(axis=first)
    ssqrd = ((shuff - mean_shuff[:, :, None]) ** 2).sum(axis=first)  # -> [B or A, Z]
    if n_pop == 2:
        stat = stat.sum()
        ssqrd = ssqrd.sum(axis=0)
    ssqrd = np.squeeze(ssqrd)
    stat = float(np.squeeze(stat))
    f, x = matlab_ecdf(ssqrd)
    xi = x[int(np.argmin(np.abs(f - (1 - sig_pval))))]
    return int(stat >= xi), ssqrd, stat


def ecdf_threshold(samples: np.ndarray, p: float) -> float:
    """MATLAB: [vals, idx] = ecdf(y); ix = find(vals > p, 1); crit = idx(ix)."""
    f, x = matlab_ecdf(samples)
    ix = np.nonzero(f > p)[0]
    if ix.size == 0:
        raise ValueError("ecdf threshold undefined (MATLAB would error on empty index)")
    return float(x[ix[0]])


def _matlab_if(cond) -> bool:
    """MATLAB `if` on an array: true only if non-empty and ALL elements true."""
    c = np.asarray(cond)
    return bool(c.size) and bool(np.all(c))


def test_stat_sig(sdo: list[SdoChannel], sig_pval: float = 0.05, z_score: bool = False,
                  fix_state_wise: bool = False):
    """Port of testStatSig.m (fit_dist = 0). Adds per pair:
    stats['pVal'], stats['isSig_Unit'], stats['isSig_Bkgd'] (dicts of test -> bool array,
    plus 'se_pxx_px0Norm' [N x N] element-wise significance).

    Faithful quirks reproduced:
      * critVal / H_x are re-initialised INSIDE the per-state loop, so only the last state
        survives; for multi-state tests (se_upDown_xWise_raw) MATLAB's vector `if`
        (requires all elements true) with the other thresholds at +inf yields all-false.
      * element-wise test: Bonferroni p = pVal / nStates^2 on the ECDF of squared
        deviations of the reparameterised shuffles from their mean; the UNIT is compared
        with its raw diff SDO (equivalent to reparameterising it by its own p(x0)).

    fix_state_wise=True (NON-FAITHFUL, off by default; see PORTING_NOTES.md): critVal / H_x
    are initialised once and each state x is tested on its own (unit_stat[x] > critVal[x]),
    so multi-state tests can become significant. Scalar tests are unchanged.
    """
    for ch in sdo:
        for u in range(len(ch.stats)):
            st = ch.stats[u]
            st["pVal"] = sig_pval
            ss = st["comparisons"]
            h_unit, h_bkgd = {}, {}
            for test in STAT_TESTS:
                # permute(X, [2,3,1]) of a [1 x A x Z] array -> [A x Z]
                shuff_stat = np.transpose(ss["Shuff_v_MeanShuff"][test], (1, 2, 0))[:, :, 0]
                unit_stat = ss["Unit_v_MeanShuff"][test][0, :, 0]  # [1 x A x 1] -> [A]
                bkgd_stat = ss["Bkgd_v_MeanShuff"][test][0, :, 0]
                n_states = shuff_stat.shape[0]
                bonf = sig_pval / n_states
                h_x = np.zeros((2, n_states), dtype=bool)
                if fix_state_wise:
                    for x in range(n_states):
                        crit_x = ecdf_threshold(shuff_stat[x, :], 1 - bonf)
                        h_x[0, x] = unit_stat[x] > crit_x
                        h_x[1, x] = bkgd_stat[x] > crit_x
                    h_unit[test] = h_x[0]
                    h_bkgd[test] = h_x[1]
                    continue
                for x in range(n_states):
                    crit = np.full(n_states, np.inf)
                    h_x = np.zeros((2, n_states), dtype=bool)
                    crit[x] = ecdf_threshold(shuff_stat[x, :], 1 - bonf)
                    if _matlab_if(unit_stat > crit):
                        h_x[0, x] = True
                    if _matlab_if(bkgd_stat > crit):
                        h_x[1, x] = True
                h_unit[test] = h_x[0]
                h_bkgd[test] = h_x[1]

            # element-wise ('tacked on') test
            sh = ch.shuffles[u]
            d_unit = ch.sdos[u]
            j_unit = ch.sdos_joint[u]
            rd_shuff = reparameterize_sdo_3d(sh["SDOShuff"], sh["SDOJointShuff"], j_unit)
            rd_bkgd = reparameterize_sdo_3d(ch.bkgrnd_sdo, ch.bkgrnd_joint_sdo, j_unit)[:, :, 0]
            mean_shuff = rd_shuff.mean(axis=2)
            se_shuff = (rd_shuff - mean_shuff[:, :, None]) ** 2
            se_unit = (d_unit - mean_shuff) ** 2
            se_bkgd = (rd_bkgd - mean_shuff) ** 2
            n = rd_shuff.shape[0]
            bonf = sig_pval / n**2
            h_mat = np.zeros((n, n, 2), dtype=bool)
            for r in range(n):
                for c in range(n):
                    crit = ecdf_threshold(se_shuff[r, c, :], 1 - bonf)
                    h_mat[r, c, 0] = se_unit[r, c] > crit
                    h_mat[r, c, 1] = se_bkgd[r, c] > crit
            h_unit["se_pxx_px0Norm"] = h_mat[:, :, 0]
            h_bkgd["se_pxx_px0Norm"] = h_mat[:, :, 1]
            st["isSig_Unit"] = h_unit
            st["isSig_Bkgd"] = h_bkgd
    return sdo


# Name mirrors MATLAB's testStatSig; stop pytest from collecting it as a test.
test_stat_sig.__test__ = False
