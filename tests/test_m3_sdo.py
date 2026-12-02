"""Milestone 3: spike-triggered px, sdo3, SDO and STIRPD vs MATLAB."""

import numpy as np
import pytest
import scipy.io as sio

from sdo.compute import observed_sdo_pair, sdo3
from sdo.io import REPO_ROOT
from sdo.plot.colormap import get_sdo_colormap_array
from sdo.px import ffxt, get_trialwise_pxt_pair, getgausskernel, normpdfcol2unity
from sdo.sdo_utils import conformsdo, ffdiag, islinearsdo, normsdo
from sdo.state import discretize_xt

XT, PP = 6 - 1, 4 - 1
TOL = 1e-12


@pytest.fixture(scope="module")
def xtd(xt):
    return discretize_xt(xt)


@pytest.fixture(scope="module")
def pair(xtd, pp):
    return observed_sdo_pair(xtd, pp, XT, PP)


# ---------------- unit tests ----------------
def test_gauss_kernel():
    k = getgausskernel(1, 1)
    np.testing.assert_allclose(k, np.exp(-np.array([1, 0, 1]) / 2) / np.exp(-np.array([1, 0, 1]) / 2).sum())


def test_ffxt_preserves_mass_interior():
    x = np.zeros((20, 1)); x[10] = 1
    y = ffxt(getgausskernel(1, 1), 1, x)
    assert y.shape == (20, 1) and y[10, 0] < 1 and abs(y.sum() - 1) < 1e-12


def test_normpdfcol2unity():
    a = np.array([[1.0, 0.0], [3.0, 0.0]])
    np.testing.assert_array_equal(normpdfcol2unity(a), [[0.25, 0], [0.75, 0]])


def test_sdo3_pages_equal_loop():
    rng = np.random.default_rng(0)
    p0 = rng.random((20, 7, 5)); p1 = rng.random((20, 7, 5))
    lm, mm = sdo3(p0, p1, rescale=False)
    for b in range(5):
        l1, m1 = sdo3(p0[:, :, b], p1[:, :, b], rescale=False)
        np.testing.assert_allclose(lm[:, :, b], l1, atol=1e-13)
        np.testing.assert_allclose(mm[:, :, b], m1, atol=1e-13)
    np.testing.assert_allclose(lm.sum(axis=0), 0, atol=1e-12)


def test_conformsdo_yields_linear_operator(pair):
    c = conformsdo(ffdiag(None, 1, pair.sdos))
    assert np.all(np.diag(c) <= 1e-15)
    off = c[~np.eye(20, dtype=bool)]
    assert np.all(off >= -1e-15)
    np.testing.assert_allclose(c.sum(axis=0), 0, atol=1e-12)
    assert islinearsdo(c, tol=1e-10)


def test_normsdo_px0(pair):
    d, j = normsdo(pair.sdos, pair.sdos_joint)
    pop = pair.sdos_joint.sum(axis=0) > 0
    np.testing.assert_allclose(j[:, pop].sum(axis=0), 1, atol=1e-12)


def test_sdo_colormap_white_at_zero():
    m = np.linspace(-0.15, 0.05, 400).reshape(20, 20)
    cm = get_sdo_colormap_array(m)
    cv = np.linspace(m.min(), m.max(), 256)
    zi = np.argmin(np.abs(cv))
    np.testing.assert_allclose(cm[zi], [1, 1, 1])
    assert cm.shape == (256, 3) and np.all((cm >= 0) & (cm <= 1))


# ---------------- invariants ----------------
def test_invariants(pair):
    assert pair.n_events == 444
    np.testing.assert_allclose(pair.sdos.sum(axis=0), 0, atol=1e-14)
    assert np.all(pair.sdos_joint >= 0)
    assert pair.sdos_joint.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(pair.stirpd.sum(axis=0), 1, atol=1e-12)
    for a in pair.px0 + pair.px1:
        np.testing.assert_allclose(a.sum(axis=0), 1, atol=1e-12)


# ---------------- MATLAB comparisons ----------------
def test_px_and_indices_match_matlab(xtd, pp, ref):
    m3 = ref["m3"]
    p0, p1, i0, i1 = get_trialwise_pxt_pair(xtd, pp, XT, PP, px_npoints=(20, 20), px_filter=(1, 1))
    q0, q1, _, _ = get_trialwise_pxt_pair(xtd, pp, XT, PP, px_npoints=(20, 20), px_filter=(0, 0))
    for tr in range(3):
        np.testing.assert_array_equal(i0[tr], m3.ix0[tr])
        np.testing.assert_array_equal(i1[tr], m3.ix1[tr])
        np.testing.assert_allclose(q0[tr], m3.px0_nofilt[tr], atol=TOL, rtol=0)
        np.testing.assert_allclose(q1[tr], m3.px1_nofilt[tr], atol=TOL, rtol=0)
        np.testing.assert_allclose(p0[tr], m3.px0[tr], atol=TOL, rtol=0)
        np.testing.assert_allclose(p1[tr], m3.px1[tr], atol=TOL, rtol=0)
        l_tr, m_tr = sdo3(p0[tr], p1[tr], rescale=False)
        np.testing.assert_allclose(l_tr, m3.trL[tr], atol=1e-11, rtol=0)
        np.testing.assert_allclose(m_tr, m3.trJ[tr], atol=1e-11, rtol=0)


def test_pair_sdo_matches_matlab(pair, ref):
    m3 = ref["m3"]
    assert pair.n_events == m3.nEvents
    np.testing.assert_allclose(pair.sdos, m3.sdos, atol=TOL, rtol=0)
    np.testing.assert_allclose(pair.sdos_joint, m3.sdosJoint, atol=TOL, rtol=0)
    np.testing.assert_array_equal(pair.stirpd, m3.stirpd)
    np.testing.assert_array_equal(np.isinf(pair.levels), np.isinf(m3.levels))
    np.testing.assert_allclose(pair.levels[1:-1], m3.levels[1:-1], rtol=1e-12)


def test_all_pairs_match_matlab(xtd, pp):
    path = REPO_ROOT / "reference" / "demo_ref_allpairs.mat"
    if not path.exists():
        pytest.skip("demo_ref_allpairs.mat not found")
    a = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    for m in range(xtd.n_channels):
        for u in range(pp.n_channels):
            r = observed_sdo_pair(xtd, pp, m, u)
            np.testing.assert_allclose(r.sdos, a["sdos"][:, :, m, u], atol=TOL, rtol=0)
            np.testing.assert_allclose(r.sdos_joint, a["sdosJoint"][:, :, m, u], atol=TOL, rtol=0)
            np.testing.assert_array_equal(r.stirpd, a["stirpd"][:, :, m, u])
