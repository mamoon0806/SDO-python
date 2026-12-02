"""Milestone 3: spike-triggered SDO + STIRPD for the demo pair, with figures.

Usage: uv run python scripts/run_m3_pair.py [XT_CH_NO PP_CH_NO]   (MATLAB 1-based; default 6 4)
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdo.compute import observed_sdo_pair
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data
from sdo.plot.joint_diff import plot_joint_diff_sdo
from sdo.plot.stirpd import plot_stirpd
from sdo.state import discretize_xt

XT_CH_NO, PP_CH_NO = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 4)

xt = discretize_xt(load_xt_data(DEMO_XT))
pp = load_pp_data(DEMO_PP)
m, u = XT_CH_NO - 1, PP_CH_NO - 1
res = observed_sdo_pair(xt, pp, m, u)
sig, unit = xt.sensor[m], pp.sensor[u]
n_px0 = res.stirpd.shape[1] // 2

print(f"{unit} -> {sig}: nEvents = {res.n_events}")
print("sdos column sums (should be ~0): max |.| = %.2e" % np.abs(res.sdos.sum(axis=0)).max())
print("sdosJoint total (should be 1):   %.15f" % res.sdos_joint.sum())
print("stirpd column sums (should be 1): ", np.unique(np.round(res.stirpd.sum(axis=0), 12)))

out = REPO_ROOT / "plots"
out.mkdir(exist_ok=True)
tag = f"{sig}_{unit}"

fig = plot_stirpd(res.stirpd, n_px0, n_spikes=res.n_events, bin_dura_ms=1000 / xt.fs,
                  title=f"{unit} → {sig}")
fig.savefig(out / f"m3_stirpd_{tag}.png", dpi=130)

for norm in ("px0", "unity"):
    fig = plot_joint_diff_sdo([res.sdos], [res.sdos_joint], col_names=("Unit",),
                              neuron_name=unit, signal_type=sig, normalization=norm)
    fig.savefig(out / f"m3_jointdiff_{norm}_{tag}.png", dpi=130)

# raw (un-normalised, unfiltered) matrices, for direct inspection
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
from sdo.plot.colormap import get_sdo_colormap
for a, mat, name, cm in [(ax[0], res.sdos, "sdos (raw)", get_sdo_colormap(res.sdos)),
                         (ax[1], res.sdos_joint, "sdosJoint (raw)", "viridis")]:
    im = a.imshow(mat, origin="lower", extent=(0.5, 20.5, 0.5, 20.5), cmap=cm)
    a.plot([0, 20], [0, 20], "k--")
    a.set_title(name); a.set_xlabel("$x_0$ State"); a.set_ylabel("$x_1$ State")
    fig.colorbar(im, ax=a)
fig.suptitle(f"{unit} on {sig} (unfiltered, unnormalised)")
fig.savefig(out / f"m3_raw_{tag}.png", dpi=130)
print("figures saved to", out)
