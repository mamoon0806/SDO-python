"""Milestone 4: background SDO for the demo xt channel; joint/diff figure with Unit + Background.

Usage: uv run python scripts/run_m4_background.py [XT_CH_NO PP_CH_NO] (MATLAB 1-based; default 6 4)
"""

import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

from sdo.compute import all_points_px, background_sdo, observed_sdo_pair
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data
from sdo.plot.joint_diff import plot_joint_diff_sdo
from sdo.state import discretize_xt

XT_CH_NO, PP_CH_NO = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 4)
SEED = 0

xt = discretize_xt(load_xt_data(DEMO_XT))
pp = load_pp_data(DEMO_PP)
m, u = XT_CH_NO - 1, PP_CH_NO - 1
unit = observed_sdo_pair(xt, pp, m, u)
p0, p1 = all_points_px(xt, m)
bk_d, bk_j = background_sdo(p0, p1, rng=np.random.default_rng(SEED))  # as the demo: 10000 draws/trial
bk_d_all, _ = background_sdo(p0, p1, max_draws=np.inf)
print(f"background ({xt.sensor[m]}): subsample vs all-samples max |diff| = {np.abs(bk_d - bk_d_all).max():.2e}")

out = REPO_ROOT / "plots"
tag = f"{xt.sensor[m]}_{pp.sensor[u]}"
for norm in ("px0", "unity"):
    fig = plot_joint_diff_sdo([unit.sdos, bk_d], [unit.sdos_joint, bk_j], col_names=("Unit", "Background"),
                              neuron_name=pp.sensor[u], signal_type=xt.sensor[m], normalization=norm)
    fig.savefig(out / f"m4_jointdiff_{norm}_{tag}.png", dpi=130)
print("figures saved to", out)
