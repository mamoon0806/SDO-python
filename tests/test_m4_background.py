"""Milestone 4: background SDO (all-points px, sdo3, random subsample) vs MATLAB."""

import numpy as np
import pytest
import scipy.io as sio

from sdo.compute import all_points_px, background_sdo
from sdo.io import REPO_ROOT
from sdo.state import discretize_xt

XT = 6 - 1


@pytest.fixture(scope="module")
def xtd(xt):
    return discretize_xt(xt)


@pytest.fixture(scope="module")
def px_all(xtd):
    return all_points_px(xtd, XT)


def test_all_points_shapes(xtd, px_all):
    p0, p1 = px_all
    for tr in range(xtd.n_trials):
        n = xtd.trials[tr][XT].envelope.size
        assert p0[tr].shape == (20, n) and p1[tr].shape == (20, n)
        np.testing.assert_allclose(p0[tr].sum(axis=0), 1, atol=1e-12)


def test_background_invariants(px_all):
    d, j = background_sdo(*px_all, max_draws=np.inf)
    np.testing.assert_allclose(d.sum(axis=0), 0, atol=1e-14)
    assert j.sum() == pytest.approx(1, abs=1e-12) and np.all(j >= 0)


def test_subsample_is_seeded(px_all):
    a = background_sdo(*px_all, rng=np.random.default_rng(1))[0]
    b = background_sdo(*px_all, rng=np.random.default_rng(1))[0]
    c = background_sdo(*px_all, rng=np.random.default_rng(2))[0]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_background_all_samples_matches_matlab(px_all, ref):
    m4 = ref["m4"]
    d, j = background_sdo(*px_all, max_draws=np.inf)
    np.testing.assert_allclose(d, m4.bkgrndSDO_all, atol=1e-12, rtol=0)
    np.testing.assert_allclose(j, m4.bkgrndJointSDO_all, atol=1e-12, rtol=0)


def _statistical_match(px0, px1, ml_d, ml_j, n_seeds):
    """MATLAB's subsampled background must look like one more draw from the
    distribution of Python's seeded subsamples around the all-samples value."""
    d_all, j_all = background_sdo(px0, px1, max_draws=np.inf)
    for ml, ref_all, k in ((ml_d, d_all, 0), (ml_j, j_all, 1)):
        draws = np.array([background_sdo(px0, px1, rng=np.random.default_rng(s))[k]
                          for s in range(n_seeds)])
        fro = np.linalg.norm(draws - ref_all, axis=(1, 2))
        ml_fro = np.linalg.norm(ml - ref_all)
        # distance from the all-samples value is within the spread of Python draws
        assert fro.mean() - 4 * fro.std() <= ml_fro <= fro.mean() + 4 * fro.std(), (ml_fro, fro.mean(), fro.std())
        # element-wise z-scores: heavy outliers are rare
        sd = draws.std(axis=0)
        mu = draws.mean(axis=0)
        z = np.abs(ml - mu)[sd > 0] / sd[sd > 0]
        assert np.mean(z > 4) < 0.02
        # cells that never vary in Python draws should equal those draws (rare/unvisited states)
        const = sd == 0
        np.testing.assert_allclose(ml[const], draws[0][const], atol=1e-8)


def test_background_subsample_statistical_vs_matlab(px_all, ref):
    m4 = ref["m4"]
    _statistical_match(*px_all, m4.bkgrndSDO_sub, m4.bkgrndJointSDO_sub, n_seeds=40)


@pytest.mark.slow
def test_background_all_channels_statistical_vs_matlab(xtd):
    path = REPO_ROOT / "reference" / "demo_ref_allpairs.mat"
    if not path.exists():
        pytest.skip("demo_ref_allpairs.mat not found")
    a = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    for m in range(xtd.n_channels):
        p0, p1 = all_points_px(xtd, m)
        _statistical_match(p0, p1, a["bkgrndSDO"][:, :, m], a["bkgrndJointSDO"][:, :, m], n_seeds=20)
