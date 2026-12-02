"""Shared fixtures: demo data and (optional) MATLAB reference export."""

from pathlib import Path

import pytest
import scipy.io as sio

from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data

REF_PATH = REPO_ROOT / "reference" / "demo_ref.mat"


@pytest.fixture(scope="session")
def xt():
    return load_xt_data(DEMO_XT)


@pytest.fixture(scope="session")
def pp():
    return load_pp_data(DEMO_PP)


@pytest.fixture(scope="session")
def ref():
    """MATLAB reference produced by scripts/export_matlab_reference.m (skips if absent)."""
    if not REF_PATH.exists():
        pytest.skip(f"MATLAB reference not found: {REF_PATH} (run scripts/export_matlab_reference.m)")
    return sio.loadmat(REF_PATH, squeeze_me=True, struct_as_record=False)
