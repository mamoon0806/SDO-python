"""MATLAB-style class wrappers (XtDataCell, PpDataCell, SdoMultiMat) == functional pipeline."""

import numpy as np
import pytest
import scipy.io as sio

from sdo.classes import PpDataCell, SdoMultiMat, XtDataCell
from sdo.compute import SdoChannel, populate_sdo_array3
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data
from sdo.predict import PX_PROPERTIES
from sdo.shuffle import shuffle_pp
from sdo.state import discretize_xt
from sdo.stats import perform_stats, test_stat_sig

XT_CH_NO, PP_CH_NO = 6, 4  # MATLAB 1-based, as the wrappers take them


def _cells():
    xtdc = XtDataCell().import_(DEMO_XT)
    xtdc.data_field, xtdc.map_method, xtdc.n_bins = "envelope", "log", 20
    xtdc.discretize()
    return xtdc, PpDataCell().import_(DEMO_PP)


def test_subsample_is_one_based_and_keeps_tr_time_len():
    xtdc, ppdc = _cells()
    full = ppdc.tr_time_len.copy()
    sub = ppdc.subsample([2, 3], [PP_CH_NO])
    assert sub.n_trials == 2 and sub.n_channels == 1
    assert sub.sensor == [ppdc.sensor[PP_CH_NO - 1]]
    np.testing.assert_array_equal(sub.tr_time_len, full[1:])  # parent's, not recomputed
    xs = xtdc.subsample(None, XT_CH_NO)
    assert xs.sensor == [xtdc.sensor[XT_CH_NO - 1]] and xs.n_trials == 3
    with pytest.raises(IndexError):
        ppdc.subsample(None, [0])  # 0 is not a MATLAB channel number


def test_compute_matches_functional_pipeline():
    """Same seed and draw order -> bit-identical to the 0-based functional calls."""
    xtdc, ppdc = _cells()
    rng = np.random.default_rng(3)
    ppdc.shuffle(use_channels=PP_CH_NO, n_shuffles=100, rng=rng)
    smm = SdoMultiMat().compute(xtdc, ppdc, XT_CH_NO, PP_CH_NO, rng=rng, verbose=False)

    xt = discretize_xt(load_xt_data(DEMO_XT))
    pp = load_pp_data(DEMO_PP)
    rng = np.random.default_rng(3)
    shuffle_pp(pp, rng, n_shuffles=100, use_channels=[PP_CH_NO - 1])
    ch = populate_sdo_array3(xt, pp, [XT_CH_NO - 1], [PP_CH_NO - 1], rng=rng, verbose=False)
    test_stat_sig(perform_stats(ch))
    ch = ch[0]

    assert smm.n_xt_channels == 1 and smm.n_pp_channels == 1  # relative to the selection
    s = smm.extract(1, 1)
    np.testing.assert_array_equal(s.sdo, ch.sdos[0])
    np.testing.assert_array_equal(s.sdo_bkgrnd, ch.bkgrnd_sdo)
    np.testing.assert_array_equal(s.shuffles["SDOShuff_std"], ch.shuffles[0]["SDOShuff_std"])
    np.testing.assert_array_equal(s.stirpd, ch.stirpd[0])
    for k, v in ch.stats[0]["isSig_Unit"].items():
        np.testing.assert_array_equal(s.stats["isSig_Unit"][k], v, err_msg=k)
    assert s.pp_ch_name == ppdc.sensor[PP_CH_NO - 1]
    assert smm.px_properties["px1DurationMs"] == 10 and smm.sdo_struct[0].params["px"]["nShift"] == 1
    assert smm.get_sdos(1, 1).shape == (20, 20, 1)
    rows = smm.find_sig_sdos(0)
    assert rows[0]["xtChannelNo"] == 1 and rows[0]["nSpikes"] == 444


def test_prediction_error_via_wrapper_matches_matlab():
    path = REPO_ROOT / "reference" / "demo_pred_ref.mat"
    if not path.exists():
        pytest.skip("reference/demo_pred_ref.mat not found")
    r = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    s = r["sdo_in"]
    xtdc, ppdc = _cells()
    smm = SdoMultiMat()
    ch = SdoChannel(signal_type="VE", neuron_names=[""] * PP_CH_NO, levels=s.levels,
                    sdos=[None] * (PP_CH_NO - 1) + [s.sdo],
                    sdos_joint=[None] * (PP_CH_NO - 1) + [s.sdoJoint],
                    bkgrnd_sdo=s.sdoBkgrnd, bkgrnd_joint_sdo=s.sdoBkgrndJoint)
    smm.sdo_struct = [None] * (XT_CH_NO - 1) + [ch]  # inject MATLAB's SDOs for pair (6, 4)
    smm.px_properties = dict(PX_PROPERTIES)
    smm._populated = True
    pe = smm.get_prediction_error(xtdc, ppdc, XT_CH_NO, PP_CH_NO, test_significance=False)
    for e, m in zip(pe.error_struct, np.atleast_1d(r["errorStruct"])):
        np.testing.assert_allclose(e["KLD"], np.asarray(m.KLD, float), atol=1e-10)
        np.testing.assert_array_equal(e["L1_running"], np.asarray(m.L1_running, float))


def test_compute_required_first():
    with pytest.raises(RuntimeError):
        SdoMultiMat().extract(1, 1)
