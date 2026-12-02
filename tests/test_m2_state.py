"""Milestone 2: state mapping (getXtSignalLevels, discretize, xtDataCell.discretize)."""

import numpy as np
import pytest

from sdo.state import (
    discretize_xt,
    get_xt_signal_levels,
    matlab_discretize,
    matlab_linspace,
)

XT_CH = 6 - 1  # VE (0-based)


# ---------------- unit tests: MATLAB semantics ----------------
def test_discretize_hand_cases():
    e = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.array([-0.1, 0.0, 0.5, 1.0, 1.999, 2.0, 2.5, 3.0, 3.1, np.nan])
    got = matlab_discretize(x, e)
    exp = np.array([np.nan, 1, 1, 2, 2, 3, 3, 3, np.nan, np.nan])  # last bin right-closed
    np.testing.assert_array_equal(got, exp)


def test_discretize_inf_edges():
    e = np.array([-np.inf, 1.0, 2.0, np.inf])
    got = matlab_discretize(np.array([-1e9, 1.0, 5.0, np.inf]), e)
    np.testing.assert_array_equal(got, [1, 2, 3, 3])


def test_linspace_endpoints_and_formula():
    y = matlab_linspace(np.log(0.3), np.log(92.0), 21)
    assert y[0] == np.log(0.3) and y[-1] == np.log(92.0)
    k = np.arange(21.0)
    np.testing.assert_array_equal(
        y[1:-1], (np.log(0.3) + (k * (np.log(92.0) - np.log(0.3))) / 20)[1:-1]
    )


def test_signal_levels_log_floor():
    lv = get_xt_signal_levels(10.0, 0.0, 20, "log")  # min floored to 1e-6
    assert lv[0] == pytest.approx(1e-6) and lv[-1] == pytest.approx(10.0)
    assert lv.size == 21


# ---------------- whole-dataset behaviour ----------------
@pytest.fixture(scope="module")
def xtd(xt):
    return discretize_xt(xt)


def test_states_in_range(xtd):
    for chans in xtd.trials:
        for c in chans:
            s = c.state_signal
            assert s.shape == c.envelope.shape
            assert not np.isnan(s).any()  # +-inf clipping -> every sample mapped
            assert s.min() >= 1 and s.max() <= 20
            assert np.isinf(c.signal_levels[0]) and np.isinf(c.signal_levels[-1])


# ---------------- comparison against MATLAB ----------------
def test_signal_levels_match_matlab(xtd, ref):
    m2 = ref["m2"]
    py = np.vstack([xtd.trials[0][ch].signal_levels for ch in range(xtd.n_channels)])
    assert py.shape == m2.signalLevels.shape
    # +-inf ends identical; interior to 1e-12 relative
    np.testing.assert_array_equal(py[:, [0, -1]], m2.signalLevels[:, [0, -1]])
    np.testing.assert_allclose(py[:, 1:-1], m2.signalLevels[:, 1:-1], rtol=1e-12, atol=0)


def test_unclipped_levels_match_matlab(xt, ref):
    m2 = ref["m2"]
    mx, mn = xt.channel_range()
    for ch in range(xt.n_channels):
        lv = get_xt_signal_levels(mx[ch].max(), mn[ch].min(), 20, "log")
        np.testing.assert_allclose(lv, m2.signalLevels_unclipped[ch], rtol=1e-12, atol=0)


def test_state_signal_matches_matlab_exactly(xtd, ref):
    m2 = ref["m2"]
    for tr in range(xtd.n_trials):
        py = xtd.trials[tr][XT_CH].state_signal
        ml = np.asarray(m2.stateSignal_ch[tr], dtype=float)
        assert py.shape == ml.shape
        n_diff = int(np.sum(py != ml))
        assert n_diff == 0, f"trial {tr + 1}: {n_diff} samples differ"


def test_state_signal_all_channels_vs_matlab_levels(xtd, ref):
    """Bitwise level equality for every channel: discretizing with MATLAB's own
    edges must give the same states as with ours (guards against ulp drift)."""
    m2 = ref["m2"]
    for ch in range(xtd.n_channels):
        for tr in range(xtd.n_trials):
            c = xtd.trials[tr][ch]
            np.testing.assert_array_equal(
                c.state_signal, matlab_discretize(c.envelope, m2.signalLevels[ch])
            )
