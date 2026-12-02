"""Milestone 7: prediction error (H1-H7). Unit tests + MATLAB golden comparison
(reference/demo_pred_ref.mat from scripts/export_matlab_prediction.m; skipped if absent)."""

import numpy as np
import pytest
import scipy.io as sio
from scipy import stats as sps

from sdo.compute import SdoChannel
from sdo.io import REPO_ROOT
from sdo.predict import (
    H_NAMES, PX_PROPERTIES, _kruskalwallis, calc_prediction_error, get_cohen_d, get_h0_array,
    get_markov_from_xt, get_prediction_matrices, get_prediction_pxt, get_x_from_px,
    perievent_envelope, pxt_import, sdotype, test_sig2,
)
from sdo.state import discretize_xt

XT, PP = 6 - 1, 4 - 1
PRED_REF = REPO_ROOT / "reference" / "demo_pred_ref.mat"


# ---------------- unit tests ----------------
def test_markov_hand_case():
    m = get_markov_from_xt(np.array([1, 2, 2, 1, 2]), 3)
    # from 1: ->2 twice; from 2: ->2, ->1; state 3 unobserved -> identity column
    np.testing.assert_allclose(m, [[0, 0.5, 0], [1, 0.5, 0], [0, 0, 1]])


def test_markov_columns_are_observations():
    x = np.array([[1, 3], [2, 3]])  # transitions 1->2 and 3->3
    np.testing.assert_allclose(get_markov_from_xt(x, 3)[:, [0, 2]], [[0, 0], [1, 0], [0, 1]])


def test_h0_array_gaussian_columns():
    h = get_h0_array(5, 1, 1)
    np.testing.assert_allclose(np.diag(h), sps.norm.pdf(0))  # peak on the diagonal
    np.testing.assert_allclose(h[1, 0], sps.norm.pdf(1))
    assert np.allclose(get_h0_array(5, 1, 1, "L").sum(0), 0)
    np.testing.assert_array_equal(get_h0_array(4, 0, 0), np.eye(4))


def test_sdotype():
    assert sdotype(np.zeros((4, 4))) == "L"
    assert sdotype(np.eye(4)) == "M"
    assert sdotype(np.eye(4) - np.diag([1, 1, 1, 1.0])) == "L"


def test_kruskalwallis_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 300).astype(float)  # heavy ties
    g = np.repeat([1, 2, 3], 100)
    p, _ = _kruskalwallis(x, g)
    assert np.isclose(p, sps.kruskal(x[g == 1], x[g == 2], x[g == 3]).pvalue)


def test_cohen_d_antisymmetric():
    d = get_cohen_d(np.random.default_rng(0).random((100, 3)))
    np.testing.assert_allclose(d, -d.T)
    np.testing.assert_allclose(np.diag(d), 0)


def test_x_from_px_first_max():
    px = np.array([[0.5, 0.0], [0.5, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(get_x_from_px(px), [1, 1])


# ---------------- MATLAB golden comparison ----------------
@pytest.fixture(scope="module")
def pref():
    if not PRED_REF.exists():
        pytest.skip(f"{PRED_REF} not found (run scripts/export_matlab_prediction.m)")
    return sio.loadmat(PRED_REF, squeeze_me=True, struct_as_record=False)


@pytest.fixture(scope="module")
def pipeline(xt, pp, pref):
    xtd = discretize_xt(xt)
    s = pref["sdo_in"]
    ch = SdoChannel(signal_type="VE", neuron_names=["u"], levels=s.levels, sdos=[s.sdo],
                    sdos_joint=[s.sdoJoint], bkgrnd_sdo=s.sdoBkgrnd,
                    bkgrnd_joint_sdo=s.sdoBkgrndJoint)
    kw = dict(n_shift=1, z_delay=0, filter_wid=0, filter_std=0)
    px0 = pxt_import(xtd, pp, XT, PP, -10, **kw)
    px1 = pxt_import(xtd, pp, XT, PP, 10, **kw)
    at0, at1 = perievent_envelope(xtd, pp, XT, PP)
    H = get_prediction_matrices(ch, 0, at0, at1, PX_PROPERTIES, xtd.fs)
    pd = get_prediction_pxt(H, px0)
    x1 = get_x_from_px(px1.data)
    pds = {k: get_x_from_px(v) for k, v in pd.items()}
    es = calc_prediction_error(pds["t0t1"], x1, pds, px1.data, pd, 20)
    return dict(px0=px0, px1=px1, at0=at0, at1=at1, H=H, pd=pd, es=es)


def test_px_properties(pref):
    p = pref["pxProperties"]
    for k, v in PX_PROPERTIES.items():
        assert getattr(p, k) == v, k


def test_pxt_import_exact(pipeline, pref):
    for name in ("px0", "px1"):
        py, ml = pipeline[name], pref[name]
        np.testing.assert_allclose(py.data, ml.data, atol=1e-14, rtol=0, err_msg=name)
        np.testing.assert_array_equal(py.data_x, ml.data_x)
        np.testing.assert_array_equal(py.xs, ml.xs)
        np.testing.assert_allclose(py.markov_matrix, ml.markovMatrix, atol=1e-14, rtol=0)
        np.testing.assert_allclose(py.background_mkv, ml.backgroundMkv, atol=1e-14, rtol=0)


def test_perievent_envelope_exact(pipeline, pref):
    np.testing.assert_array_equal(pipeline["at0"], pref["at0"])
    np.testing.assert_array_equal(pipeline["at1"], pref["at1"])


def test_transition_matrices_exact(pipeline, pref):
    assert list(pref["pxtNames"]) == H_NAMES
    for h, name in enumerate(H_NAMES):
        np.testing.assert_allclose(pipeline["H"][name], pref["transitionMat"][:, :, h],
                                   atol=1e-12, rtol=1e-10, err_msg=name)


def test_predictions_exact(pipeline, pref):
    for h, name in enumerate(H_NAMES):
        np.testing.assert_allclose(pipeline["pd"][name], pref["pd_px1"][:, :, h],
                                   atol=1e-12, rtol=0, err_msg=name)


SCALARS = ["L0_running", "L1_running", "L2_running", "KLD", "logLikelihood", "DStat",
           "L0_x_state", "L1_x_state", "L2_x_state", "L_inf"]


def test_error_struct_exact(pipeline, pref):
    ml = np.atleast_1d(pref["errorStruct"])
    for h, e in enumerate(pipeline["es"]):
        m = ml[h]
        assert m.fieldname == e["fieldname"]
        np.testing.assert_array_equal(e["x0States"], m.x0States)
        for f in SCALARS:
            np.testing.assert_allclose(np.asarray(e[f], dtype=float),
                                       np.asarray(getattr(m, f), dtype=float),
                                       atol=1e-10, rtol=1e-10, err_msg=f"{e['fieldname']}.{f}")


def test_significance_vs_matlab(pipeline, pref):
    pop, xw = test_sig2(pipeline["es"], rng=np.random.default_rng(1))
    ml_pop = np.atleast_1d(pref["errorSig_HH"])
    for S, M in zip(pop, ml_pop):
        assert S["errorMetric"] == M.errorMetric
        # Tie counts (sumt) depend on last-bit equality of the metric values: KLD agrees with
        # MATLAB to ~1e-14 but ties differently (PORTING_NOTES), shifting the KW variance by ~1e-7.
        tol = 1e-6 if S["errorMetric"] == "KLD" else 1e-8
        np.testing.assert_array_equal(S["kruskalWallis_stats"]["meanranks"], M.kw_meanranks)
        np.testing.assert_allclose(S["kruskalWallis_pval"], M.kruskalWallis_pval, rtol=tol, atol=1e-300)
        np.testing.assert_allclose(S["multicompare_tbl"], M.multicompare_tbl, rtol=tol, atol=1e-12)
        np.testing.assert_array_equal(S["HxH_multicomp"], np.asarray(M.HxH_multicomp, dtype=bool))
        # bootstrap: random -> statistical
        np.testing.assert_allclose(S["bootstrap_mean"], M.bootstrap_mean,
                                   atol=4 * np.max(M.bootstrap_std) / np.sqrt(1000) + 1e-12)
        ok = np.asarray(M.bootstrap_std) > 0
        r = np.asarray(S["bootstrap_std"])[ok] / np.asarray(M.bootstrap_std)[ok]
        assert np.all((r > 0.85) & (r < 1.15)), r
    for S, M in zip(xw, np.atleast_1d(pref["errorSig_xWise"])):
        np.testing.assert_allclose(S["kruskalWallis_pval"], M.kruskalWallis_pval, rtol=1e-8, atol=1e-300)
