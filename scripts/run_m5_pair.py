"""Milestone 5: full populateSDOArray3 + performStats + testStatSig for one pair;
3-column joint/diff figures (Unit, Background, Shuffle Mean) as MATLAB fig01/fig02.

Usage: uv run python scripts/run_m5_pair.py [XT_CH_NO PP_CH_NO] (MATLAB 1-based; default 6 4)
"""

import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

from sdo.compute import populate_sdo_array3
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data
from sdo.plot.joint_diff import plot_joint_diff_sdo
from sdo.shuffle import shuffle_pp
from sdo.state import discretize_xt
from sdo.stats import perform_stats, test_stat_sig

XT_CH_NO, PP_CH_NO = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 4)
SEED = 0

rng = np.random.default_rng(SEED)
xt = discretize_xt(load_xt_data(DEMO_XT))
pp = load_pp_data(DEMO_PP)
m, u = XT_CH_NO - 1, PP_CH_NO - 1
shuffle_pp(pp, rng, use_channels=[u])
sdo = populate_sdo_array3(xt, pp, [m], [u], rng=rng)
sdo = test_stat_sig(perform_stats(sdo), 0.05)
ch = sdo[0]
st = ch.stats[0]

print(f"\n{ch.neuron_names[0]} -> {ch.signal_type}: nEvents={st['nEvents']}")
for k, v in st["isSig_Unit"].items():
    print(f"  isSig_Unit.{k:24s} {int(np.sum(v))}" + (" cells" if np.ndim(v) == 2 else ""))

out = REPO_ROOT / "plots"
tag = f"{ch.signal_type}_{ch.neuron_names[0]}"
sh = ch.shuffles[0]
for norm in ("px0", "unity"):
    fig = plot_joint_diff_sdo(
        [ch.sdos[0], ch.bkgrnd_sdo, sh["SDOShuff_mean"]],
        [ch.sdos_joint[0], ch.bkgrnd_joint_sdo, sh["SDOJointShuff_mean"]],
        col_names=("Unit", "Background", "Shuffle Mean"),
        neuron_name=ch.neuron_names[0], signal_type=ch.signal_type, normalization=norm,
    )
    fig.savefig(out / f"m5_jointdiff_{norm}_{tag}.png", dpi=130)
print("figures saved to", out)
