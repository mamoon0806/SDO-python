"""SDO matrix utilities used by plotting / prediction.

Ports of:
  - +SAT/+sdoUtils/normsdo.m            (methods 'px0', 'unity')
  - +SAT/+sdoUtils/reparameterizeSdo.m
  - +SAT/+sdoUtils/ffdiag.m
  - +SAT/+sdoUtils/conformsdo.m
  - +SAT/+sdoUtils/islinearsdo.m        (live branch: per-page loop)
  - utils/normpdfcol2zero.m
"""

from __future__ import annotations

import numpy as np

from .px import _matlab_filtfilt, getgausskernel, normpdfcol2unity


def normsdo(d_sdo: np.ndarray, j_sdo: np.ndarray, method: str = "px0"):
    """Port of +SAT/+sdoUtils/normsdo.m for 2-D matrices.

    Returns (dNSdo, jNSdo). 'px0': divide each column by the column sum of the
    joint SDO (the pre-spike distribution). 'unity': divide by joint / colnorm(joint).
    Zero denominators are replaced by 1; NaN -> 0. Unpopulated joint columns -> identity.
    """
    d_sdo = np.asarray(d_sdo, dtype=float)
    j_sdo = np.asarray(j_sdo, dtype=float)
    n = d_sdo.shape[0]
    if method == "px0":
        norm_mat = np.tile(j_sdo.sum(axis=0, keepdims=True), (n, 1))
    elif method == "unity":
        inv = normpdfcol2unity(j_sdo)
        with np.errstate(invalid="ignore", divide="ignore"):
            norm_mat = j_sdo / inv
    else:
        raise NotImplementedError(f"normsdo method {method!r} not ported (px1px0 needs splinePx)")
    norm_mat = norm_mat.copy()
    norm_mat[norm_mat == 0] = 1.0  # NaN (0/0) stays NaN, as in MATLAB

    pop_cols = j_sdo.sum(axis=0) > 0
    j_n = np.eye(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        buff = j_sdo / norm_mat
        d_n = d_sdo / norm_mat
    j_n[:, pop_cols] = buff[:, pop_cols]
    d_n[np.isnan(d_n)] = 0.0
    return d_n, j_n


def reparameterize_sdo(l_mat: np.ndarray, j_mat: np.ndarray, px0: np.ndarray) -> np.ndarray:
    """Port of +SAT/+sdoUtils/reparameterizeSdo.m (2-D).

    px0 square -> lambda = column sums (pre-spike distribution); column vector ->
    transposed. lambda is normalised to sum 1; result = normsdo(L, J) .* lambda (per column).
    """
    px0 = np.asarray(px0, dtype=float)
    if px0.ndim == 2 and px0.shape[0] == px0.shape[1]:
        lam = px0.sum(axis=0)
    else:
        lam = px0.ravel()
    lam = lam / lam.sum()
    norm_l, _ = normsdo(l_mat, j_mat)
    return norm_l * lam[None, :]


def ffdiag(b, a, arr: np.ndarray, conform: bool = False, nonneg_rtol: float = 0.0) -> np.ndarray:
    """Port of +SAT/+sdoUtils/ffdiag.m: zero-phase smoothing ALONG the diagonals.

    The matrix is sheared so that each diagonal becomes a row of a
    (2N-1) x N array; every row is filtfilt-ed over its N columns; then unsheared.
    b defaults to getgausskernel(1,1); a is ignored by MATLAB (uses 1).
    """
    if b is None or (np.size(b) == 0):
        b = getgausskernel(1, 1)
    arr = np.asarray(arr, dtype=float)
    n = arr.shape[1]
    shear = np.zeros((2 * n - 1, n))
    t0, t1 = n - 1, 2 * n - 1  # 0-based start, exclusive end
    for d in range(n):
        shear[t0:t1, d] = arr[:, d]
        t0 -= 1
        t1 -= 1
    # MATLAB: filtfilt(b, 1, shearArr')'  -> filter each row of shearArr along its columns
    f_shear = _matlab_filtfilt(b, np.array([1.0]), shear.T, axis=0).T
    out = np.zeros((n, n))
    t0, t1 = n - 1, 2 * n - 1
    for d in range(n):
        out[:, d] = f_shear[t0:t1, d]
        t0 -= 1
        t1 -= 1
    if conform:
        out = conformsdo(out, nonneg_rtol=nonneg_rtol)
    return out


def islinearsdo(l_mat: np.ndarray, tol: float = 1e-12) -> bool:
    """Port of +SAT/+sdoUtils/islinearsdo.m (single page)."""
    m = np.asarray(l_mat, dtype=float)
    if np.any(np.abs(m.sum(axis=0)) > tol):
        return False
    if np.any(np.diag(m) > 0):
        return False
    if np.count_nonzero(np.triu(m, 1) < 0) > 0:
        return False
    if np.count_nonzero(np.tril(m, -1) < 0) > 0:
        return False
    if np.any(np.abs(m) > 1):
        return False
    return True


def normpdfcol2zero(arr: np.ndarray) -> np.ndarray:
    """Port of utils/normpdfcol2zero.m: rescale negative entries so each column sums to 0."""
    zi = arr.sum(axis=0)
    zp = np.abs(arr).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        msk = np.tile((zp + zi) / (zp - zi), (arr.shape[0], 1))
    msk[arr >= 0] = 1.0
    return arr * msk


def conformsdo(sdo_mat: np.ndarray, nonneg_rtol: float = 0.0) -> np.ndarray:
    """Port of +SAT/+sdoUtils/conformsdo.m (2-D input).

    Forces a matrix toward the properties of a linear operator (columns sum to 0,
    non-positive diagonal, non-negative off-diagonal), preserving column magnitude.
    Non-negative matrices with total > 1/sqrt(N) are returned unchanged.

    nonneg_rtol: DEVIATION knob (default 0 = exactly MATLAB). Entries with
    -nonneg_rtol*max|M| <= x < 0 are not counted as negative in the early-return
    check. See PORTING_NOTES.md: round-off negatives (~1e-26) from ffdiag on joint
    SDOs otherwise send joint matrices down the operator branch and blow up plots.
    """
    s = np.array(sdo_mat, dtype=float, copy=True)
    n = s.shape[0]
    lie = np.eye(n, dtype=bool)

    neg_thresh = -nonneg_rtol * np.abs(s).max() if nonneg_rtol > 0 else 0.0
    if np.count_nonzero(s < neg_thresh) == 0 and s.sum() > 1 / np.sqrt(n):
        return s

    # NOTE: the "scale overall magnitude to 2" step (allMagSum) is inside a
    # %{ ... %} block in conformsdo.m and therefore NOT applied.

    l_mat = s.copy()
    if islinearsdo(l_mat):
        return l_mat  # MATLAB 'return' with L = (scaled) input page

    col_mag = np.abs(s).sum(axis=0)
    li_odneg = s < 0
    li_odneg[lie] = False
    mag_odneg = (np.abs(s) * li_odneg).sum(axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        sc_row = col_mag / (col_mag - mag_odneg)
    sc_row[np.isnan(sc_row)] = 1.0
    l_mat = l_mat * sc_row[None, :]
    l_mat = l_mat * (~li_odneg)

    main_diag = np.diag(s).copy()
    li_odpos = ~li_odneg
    li_odpos[lie] = False
    li_md = main_diag > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        sc_row2 = col_mag / (col_mag - main_diag * li_md)
    sc_mat2 = np.tile(sc_row2, (n, 1))
    sc_mat2[np.isnan(sc_mat2)] = 1.0
    sc_mat2[np.isinf(sc_mat2)] = 1.0

    new_diag = np.minimum(0.0, main_diag)
    l_mat = l_mat * (sc_mat2 * li_odpos)
    l_mat[lie] = new_diag

    l2_diag = np.diag(l_mat).copy()
    col_sum_pos = np.maximum(0.0, l_mat.sum(axis=0))
    l_mat[lie] = l2_diag - col_sum_pos

    l_mat = normpdfcol2zero(l_mat)

    l_col_mag = np.abs(l_mat).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d_mag = col_mag / l_col_mag
    d_mag[np.isnan(d_mag)] = 1.0
    d_mag[np.isinf(d_mag)] = 0.0
    l_mat = l_mat * d_mag[None, :]

    inv_col_mag = 1.0 / np.max(np.maximum(np.abs(l_mat), 1.0), axis=0)
    return l_mat * inv_col_mag[None, :]


def split_symmetry(sdo_m: np.ndarray, method: int = 1, nonneg_rtol: float = 0.0):
    """Port of +SAT/+sdoUtils/splitSymmetry.m (2-D input) -> (driftSDO, diffSDO).

    method 1 ('diagonalized antisymmetry'): the symmetric part common to the
    above/below-diagonal elements forms the diffusion SDO (diagonal set to minus the
    column sums); drift = sdo - diffusion. Both are passed through conformsdo.
    """
    s = np.asarray(sdo_m, dtype=float)
    n = s.shape[0]
    if method == 1:
        lo = np.triu(s, 1)
        hi_t = np.tril(s, -1).T
        h_pos = hi_t - lo
        common = np.zeros((n, n))
        common[h_pos > 0] = lo[h_pos > 0]
        common[h_pos < 0] = hi_t[h_pos < 0]
        c_mat = common + common.T
        diff = c_mat - np.diag(c_mat.sum(axis=0))
        drift = s - diff
    elif method == 2:
        shear = np.zeros((2 * n - 1, n))
        for xx in range(n):
            x0 = n - xx - 1
            shear[x0:x0 + n, xx] = s[:, xx]
        h_pos = shear - np.flipud(shear)
        drift_shear = h_pos * (h_pos > 0)
        drift = np.zeros((n, n))
        for xx in range(n):
            x0 = n - xx - 1
            drift[:, xx] = drift_shear[x0:x0 + n, xx]
        drift = drift - np.diag(drift.sum(axis=0))
        diff = s - drift
    else:
        raise ValueError(method)
    return conformsdo(drift, nonneg_rtol), conformsdo(diff, nonneg_rtol)
