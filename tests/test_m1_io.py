"""Milestone 1: loading the example data (port of xtDataCell/ppDataCell import)."""

import numpy as np
import pytest

XT_SENSORS = ["AD", "VI", "RI", "SA", "GL", "VE", "RA", "BI", "SM", "G", "TA"]


def test_xt_structure(xt):
    assert xt.n_trials == 3
    assert xt.n_channels == 11
    assert xt.sensor == XT_SENSORS
    assert xt.fs == 2000
    # every channel in a trial shares length. Only channel 1 carries `times`
    # (others are empty in the example data); MATLAB only reads channel 1's
    # times (xtDataCell.import -> trTimeLen).
    for chans in xt.trials:
        lens = {len(c.envelope) for c in chans}
        assert len(lens) == 1
        assert chans[0].times.shape == chans[0].envelope.shape
        for c in chans:
            assert c.fs == 2000


def test_pp_structure(pp):
    assert pp.n_trials == 3
    assert pp.n_channels == 13
    assert pp.sensor[3] == "channel17_unit3"
    for units in pp.trials:
        for u in units:
            assert u.n_events == u.times.size
            assert np.all(np.diff(u.times) >= 0)


def test_demo_pair(xt, pp):
    assert xt.sensor[6 - 1] == "VE"
    assert pp.sensor[4 - 1] == "channel17_unit3"
    np.testing.assert_array_equal(pp.n_trial_events[3], [308, 97, 39])


def test_tr_time_len(xt):
    # times(end) of channel 1 == (N-1)/fs for contiguous data starting at 0
    for tr, chans in enumerate(xt.trials):
        n = len(chans[0].envelope)
        assert xt.tr_time_len[tr] == pytest.approx((n - 1) / 2000)


# ---------------- comparisons against MATLAB export ----------------
def test_m1_matches_matlab(xt, pp, ref):
    m1 = ref["m1"]
    assert xt.n_trials == m1.xt_nTrials and xt.n_channels == m1.xt_nChannels
    assert pp.n_trials == m1.pp_nTrials and pp.n_channels == m1.pp_nChannels
    assert list(xt.sensor) == list(m1.xt_sensor)
    assert list(pp.sensor) == list(m1.pp_sensor)
    assert xt.fs == m1.xt_fs and pp.fs == m1.pp_fs
    np.testing.assert_allclose(xt.tr_time_len, m1.xt_trTimeLen, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pp.tr_time_len, m1.pp_trTimeLen, rtol=0, atol=1e-12)
    mx, mn = xt.channel_range()
    np.testing.assert_array_equal(mx, m1.channelAmpMax)
    np.testing.assert_array_equal(mn, m1.channelAmpMin)
    np.testing.assert_array_equal(pp.n_trial_events, m1.nTrialEvents)
