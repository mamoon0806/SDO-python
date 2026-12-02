"""Milestone 5: ISI shuffles, shuffled SDOs, performStats, testStatSig vs MATLAB."""

import numpy as np
import pytest

from sdo.compute import SdoChannel, all_points_px, populate_sdo_array3, shuffle_sdo_pair
from sdo.io import DEMO_PP, load_pp_data
from sdo.sdo_utils import conformsdo, ffdiag
from sdo.shuffle import shuffle_pp, shuffle_spikes_inside_range
from sdo.state import discretize_xt
from sdo.stats import ecdf_threshold, kl_div, mat_triangle_up_down_difference, perform_stats, test_stat_sig

XT, PP = 6 - 1, 4 - 1
SCALAR_TESTS = ["kld_px0_raw", "kld2_px1px0_px0Normed", "sse_sdoMat_px0Normed",
                "sse_px1px0_px0Normed", "se_upDown_xWise_raw", "sse_upDown_raw"]


@pytest.fixture(scope="module")
def xtd(xt):
    return discretize_xt(xt)


@pytest.fixture(scope="module")
def px_all(xtd):
    return all_points_px(xtd, XT)


# ---------------- unit tests ----------------
def test_isi_shuffle_structure():
    ts = np.array([0.1, 0.25, 0.3, 0.7, 1.0])
    sh = shuffle_spikes_inside_range(ts, ts[0], ts[-1], 50, np.random.default_rng(0))
    assert sh.shape == (50, 5)
    np.testing.assert_array_equal(sh[:, 0], ts[0])  # first spike fixed (Interval ~ 0)
    np.testing.assert_allclose(sh[:, -1], ts[-1], atol=1e-12)
    np.testing.assert_allclose(np.sort(np.diff(sh, axis=1), axis=1), np.tile(np.sort(np.diff(ts)), (50, 1)))


def test_single_spike_repmat():
    pp = load_pp_data(DEMO_PP)
    u = pp.trials[0][0]
    u.times, u.n_events = u.times[:1], 1
    shuffle_pp(pp, np.random.default_rng(0), n_shuffles=7, use_channels=[0])
    assert pp.trials[0][0].shuffle.shape == (7, 1)
    np.testing.assert_array_equal(pp.trials[0][0].shuffle[:, 0], u.times[0])


def test_ecdf_threshold():
    y = np.arange(1, 1001, dtype=float)
    assert ecdf_threshold(y, 0.95) == 951.0  # F = k/1000 must be strictly > 0.95
    assert ecdf_threshold(y, 1 - 0.05 / 400) == 1000.0
    assert ecdf_threshold(np.array([3.0, 1.0, 1.0, 2.0]), 0.4) == 1.0  # ties: F(1) = 0.5


def test_kl_div_zero_for_identical():
    m = np.random.default_rng(0).random((20, 20, 3))
    np.testing.assert_allclose(kl_div(m, m, (1, 2)), 0, atol=1e-15)


def test_up_down_difference():
    m = np.zeros((3, 3)); m[2, 0] = 1.0; m[0, 2] = 0.25  # below diag: up; above diag: down
    np.testing.assert_allclose(mat_triangle_up_down_difference(m)[0, :, 0], [1, 0, -0.25])


def test_conformsdo_default_is_strict():
    j = np.full((4, 4), 0.1); j[0, 3] = -1e-26
    assert not np.allclose(conformsdo(j), j)  # MATLAB: tiny negative -> operator branch
    np.testing.assert_array_equal(conformsdo(j, nonneg_rtol=1e-12), j)  # plot tolerance


# ---------------- exact checks with MATLAB inputs ----------------
def test_shuffle_sdo_exact_with_matlab_shuffles(xtd, px_all, ref):
    m5 = ref["m5"]
    pp = load_pp_data(DEMO_PP)
    for tr in range(3):
        pp.trials[tr][PP].shuffle = np.atleast_2d(m5.shuffle_times[tr])
    d, j = shuffle_sdo_pair(*px_all, pp, PP, xtd.fs)
    np.testing.assert_allclose(d, m5.SDOShuff, atol=1e-14, rtol=0)
    np.testing.assert_allclose(j, m5.SDOJointShuff, atol=1e-14, rtol=0)
    np.testing.assert_allclose(d.mean(2), m5.SDOShuff_mean, atol=1e-14, rtol=0)
    np.testing.assert_allclose(d.std(2), m5.SDOShuff_std, atol=1e-14, rtol=0)
    np.testing.assert_allclose(j.std(2), m5.SDOJointShuff_std, atol=1e-14, rtol=0)


def test_matlab_shuffles_keep_first_spike(ref):
    m5 = ref["m5"]
    pp = load_pp_data(DEMO_PP)
    for tr in range(3):
        np.testing.assert_array_equal(np.atleast_2d(m5.shuffle_times[tr])[:, 0], pp.trials[tr][PP].times[0])


@pytest.fixture(scope="module")
def stats_from_matlab_inputs(ref):
    m3, m4, m5 = ref["m3"], ref["m4"], ref["m5"]
    ch = SdoChannel(signal_type="VE", neuron_names=["channel17_unit3"], levels=m3.levels,
                    sdos=[m3.sdos], sdos_joint=[m3.sdosJoint],
                    bkgrnd_sdo=m4.bkgrndSDO_sub, bkgrnd_joint_sdo=m4.bkgrndJointSDO_sub,
                    shuffles=[dict(SDOShuff=m5.SDOShuff, SDOJointShuff=m5.SDOJointShuff)],
                    stats=[{"nEvents": 444}])
    return test_stat_sig(perform_stats([ch]), 0.05)[0].stats[0]


def test_perform_stats_exact(stats_from_matlab_inputs, ref):
    ml = ref["m5"].stats.comparisons
    py = stats_from_matlab_inputs["comparisons"]
    assert set(py) == set(ml._fieldnames)
    for comp in ml._fieldnames:
        mc = getattr(ml, comp)
        assert set(py[comp]) == set(mc._fieldnames)
        for f in mc._fieldnames:
            a = np.squeeze(py[comp][f])
            b = np.squeeze(np.asarray(getattr(mc, f), dtype=float))
            assert a.shape == b.shape, (comp, f)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14, err_msg=f"{comp}.{f}")


def test_test_stat_sig_exact(stats_from_matlab_inputs, ref):
    ml = ref["m5"].stats
    st = stats_from_matlab_inputs
    assert st["pVal"] == ml.pVal
    for who in ("isSig_Unit", "isSig_Bkgd"):
        mh = getattr(ml, who)
        for f in mh._fieldnames:
            a = np.asarray(st[who][f]).astype(bool).ravel()
            b = np.atleast_1d(np.asarray(getattr(mh, f))).astype(bool).ravel()
            np.testing.assert_array_equal(a, b, err_msg=f"{who}.{f}")


# ---------------- full Python pipeline (own shuffles), statistical ----------------
def _run(xtd, seed):
    pp = load_pp_data(DEMO_PP)
    rng = np.random.default_rng(seed)
    shuffle_pp(pp, rng, use_channels=[PP])
    sdo = populate_sdo_array3(xtd, pp, [XT], [PP], rng=rng, verbose=False)
    return test_stat_sig(perform_stats(sdo))[0]


def test_full_pipeline_statistical_vs_matlab(xtd, ref):
    m3, m5 = ref["m3"], ref["m5"]
    ch = _run(xtd, seed=0)
    # deterministic parts still exact inside the full pipeline
    np.testing.assert_allclose(ch.sdos[0], m3.sdos, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(ch.stirpd[0], m3.stirpd)
    sh = ch.shuffles[0]
    # shuffle spread reproduces MATLAB (including the reshape quirk's inflated spread)
    ok = sh["SDOShuff_std"] > 1e-6
    ratio = np.median(m5.SDOShuff_std[ok] / sh["SDOShuff_std"][ok])
    assert 0.9 < ratio < 1.1, ratio
    # shuffle mean: differences small relative to the shuffle spread
    rel = np.abs(sh["SDOShuff_mean"] - m5.SDOShuff_mean)[ok] / m5.SDOShuff_std[ok]
    assert np.max(rel) < 0.2
    # significance decisions
    mlh = m5.stats.isSig_Unit
    for t in SCALAR_TESTS:
        assert bool(np.any(ch.stats[0]["isSig_Unit"][t])) == bool(np.any(np.asarray(getattr(mlh, t)))), t
    cells = ch.stats[0]["isSig_Unit"]["se_pxx_px0Norm"]
    assert np.mean(cells == np.asarray(mlh.se_pxx_px0Norm).astype(bool)) > 0.98


@pytest.mark.slow
def test_full_pipeline_multiseed(xtd, ref):
    m5 = ref["m5"]
    means = np.array([_run(xtd, s).shuffles[0]["SDOShuff_mean"] for s in range(6)])
    sd = means.std(axis=0)
    ok = sd > 0
    z = np.abs(m5.SDOShuff_mean - means.mean(axis=0))[ok] / sd[ok]
    assert np.mean(z > 4) < 0.02


# ---------------- optional corrected modes (off by default) ----------------
def test_corrected_grouping_pages_are_whole_trains(xtd, px_all):
    """fix_shuffle_grouping: page p == sdo3 over exactly the spikes of shuffled train p."""
    from sdo.compute import sdo3
    from sdo.matlab import matlab_round
    pp = load_pp_data(DEMO_PP)
    shuffle_pp(pp, np.random.default_rng(1), n_shuffles=5, use_channels=[PP])
    d, j = shuffle_sdo_pair(*px_all, pp, PP, xtd.fs, fix_shuffle_grouping=True)
    p = 3
    jj = 0
    for tr in range(3):
        idx = matlab_round(pp.trials[tr][PP].shuffle[p] * xtd.fs).astype(int)
        idx[idx == 0] = 1
        jj = jj + sdo3(px_all[0][tr][:, idx - 1], px_all[1][tr][:, idx - 1], rescale=False)[1]
    np.testing.assert_allclose(j[:, :, p], jj / pp.n_trial_events[PP].sum(), atol=1e-15)
    d0, _ = shuffle_sdo_pair(*px_all, pp, PP, xtd.fs)  # default stays faithful
    assert not np.allclose(d0, d)
    np.testing.assert_allclose(d0.mean(2), d.mean(2), atol=1e-14)  # mean unaffected


def test_corrected_state_wise_only_changes_multistate(stats_from_matlab_inputs, ref):
    import copy
    m3, m4, m5 = ref["m3"], ref["m4"], ref["m5"]
    ch = SdoChannel(signal_type="VE", neuron_names=["u"], levels=m3.levels,
                    sdos=[m3.sdos], sdos_joint=[m3.sdosJoint],
                    bkgrnd_sdo=m4.bkgrndSDO_sub, bkgrnd_joint_sdo=m4.bkgrndJointSDO_sub,
                    shuffles=[dict(SDOShuff=m5.SDOShuff, SDOJointShuff=m5.SDOJointShuff)],
                    stats=[{"nEvents": 444}])
    st = test_stat_sig(perform_stats([ch]), 0.05, fix_state_wise=True)[0].stats[0]
    base = stats_from_matlab_inputs
    for t in SCALAR_TESTS:
        if t != "se_upDown_xWise_raw":
            np.testing.assert_array_equal(st["isSig_Unit"][t], base["isSig_Unit"][t])
    assert st["isSig_Unit"]["se_upDown_xWise_raw"].shape == (20,)
