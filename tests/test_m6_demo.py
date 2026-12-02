"""Milestone 6: plotHeader figure set, helper ports, and the full demo vs MATLAB (all pairs)."""

import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io as sio

from sdo.compute import SdoChannel
from sdo.io import REPO_ROOT
from sdo.plot.header import plot_header
from sdo.plot.significance import array_sig
from sdo.sdo_utils import split_symmetry
from sdo.stats import data_at_percentile, perform_stats, sig_ssquared_calculator, test_stat_sig


def test_data_at_percentile():
    assert data_at_percentile(np.arange(1.0, 101.0), 0.95) == 95.0
    assert data_at_percentile(np.array([5.0, 1.0]), 0.1) == 1.0  # index floored at 1
    assert data_at_percentile(np.arange(1.0, 101.0), 95) == 95.0  # pct > 1 -> /100


def test_sig_ssquared_calculator_shapes():
    rng = np.random.default_rng(0)
    sh = rng.normal(size=(20, 20, 50))
    _, ss, st = sig_ssquared_calculator(sh, np.zeros((20, 20)), 0.05)
    assert ss.shape == (50,) and np.isscalar(st)
    m = sh.mean(axis=2)
    assert st == pytest.approx(((0 - m) ** 2).sum())
    _, ss1, _ = sig_ssquared_calculator(sh[:1], np.zeros((1, 20)), 0.05)  # [1 x N x Z]
    assert ss1.shape == (50,)


def test_split_symmetry_is_operator_pair():
    rng = np.random.default_rng(1)
    a = np.abs(rng.normal(size=(20, 20))) * 0.01
    a -= np.diag(a.sum(axis=0))
    drift, diff = split_symmetry(a)
    for mat in (drift, diff):
        np.testing.assert_allclose(mat.sum(axis=0), 0, atol=1e-12)


@pytest.fixture(scope="module")
def matlab_channel(ref):
    """A SdoChannel built entirely from MATLAB arrays (deterministic plot inputs)."""
    m3, m4, m5 = ref["m3"], ref["m4"], ref["m5"]
    ch = SdoChannel(signal_type="VE", neuron_names=["channel17_unit3"], levels=m3.levels,
                    sdos=[m3.sdos], sdos_joint=[m3.sdosJoint],
                    bkgrnd_sdo=m4.bkgrndSDO_sub, bkgrnd_joint_sdo=m4.bkgrndJointSDO_sub,
                    shuffles=[dict(SDOShuff=m5.SDOShuff, SDOJointShuff=m5.SDOJointShuff,
                                   SDOShuff_mean=m5.SDOShuff_mean, SDOJointShuff_mean=m5.SDOJointShuff_mean)],
                    stirpd=[m3.stirpd], stats=[{"nEvents": 444}])
    return test_stat_sig(perform_stats([ch]))[0]


def test_plot_header_produces_all_figures(matlab_channel):
    figs = plot_header(matlab_channel, 0, fs=2000)
    assert len(figs) == 9
    for f in figs.values():
        plt.close(f)


def test_array_sig_matrix_sane(matlab_channel):
    fig, mat = array_sig(matlab_channel, 0)
    plt.close(fig)
    assert set(np.unique(mat)) <= {-1, 0, 1}
    # VE x channel17_unit3: strong upward drift -> significant cells above the diagonal at high states
    assert mat[17:, 10:].max() == 1 and (mat != 0).sum() > 50


@pytest.mark.slow
def test_full_demo_all_pairs_vs_matlab():
    path = REPO_ROOT / "reference" / "demo_ref_allpairs.mat"
    if not path.exists():
        pytest.skip("demo_ref_allpairs.mat not found")
    spec = importlib.util.spec_from_file_location("run_demo", REPO_ROOT / "scripts" / "run_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sdo, _, _ = mod.run(seed=0, lean=True, verbose=False)
    a = sio.loadmat(path, squeeze_me=True)
    assert [c.signal_type for c in sdo] == list(a["signalType"])
    for m, ch in enumerate(sdo):
        for u in range(len(ch.sdos)):
            np.testing.assert_allclose(ch.sdos[u], a["sdos"][:, :, m, u], atol=1e-12, rtol=0)
            np.testing.assert_allclose(ch.sdos_joint[u], a["sdosJoint"][:, :, m, u], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(ch.stirpd[u], a["stirpd"][:, :, m, u])
            sd_ml = a["shuffStd"][:, :, m, u]
            sh = ch.shuffles[u]
            ok = (sd_ml > 1e-6) & (sh["SDOShuff_std"] > 1e-6)
            if ok.any():
                assert 0.9 < np.median(sd_ml[ok] / sh["SDOShuff_std"][ok]) < 1.1
                assert np.max(np.abs(sh["SDOShuff_mean"] - a["shuffMean"][:, :, m, u])[ok] / sd_ml[ok]) < 0.35
