"""Milestone 2 visual check (SOP step 2b: qualitatively validate the discretization).

Plots, for the demo xt channel: a segment of the envelope with the state edges, the
state signal, and the state occupancy histogram per trial.
Usage: uv run python scripts/plot_states.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdo.io import DEMO_XT, REPO_ROOT, load_xt_data
from sdo.state import discretize_xt

XT_CH_NO = 6
SEG_S = (10.0, 14.0)  # seconds shown

xt = discretize_xt(load_xt_data(DEMO_XT))
ch = XT_CH_NO - 1
fs = xt.fs
fig, ax = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)

c = xt.trials[0][ch]
i0, i1 = int(SEG_S[0] * fs), int(SEG_S[1] * fs)
t = np.arange(i0, i1) / fs
ax[0].plot(t, c.envelope[i0:i1], lw=0.6, color="k")
for e in c.signal_levels[1:-1]:
    ax[0].axhline(e, color="tab:blue", lw=0.4, alpha=0.6)
ax[0].set_yscale("log")
ax[0].set_title(f"{xt.sensor[ch]} envelope (trial 1) with {xt.n_bins} log-spaced state edges")
ax[0].set_ylabel("amplitude")

ax[1].step(t, c.state_signal[i0:i1], where="post", lw=0.6, color="tab:red")
ax[1].set_ylim(0.5, xt.n_bins + 0.5)
ax[1].set_ylabel("state")
ax[1].set_xlabel("time (s)")
ax[1].set_title("stateSignal")

for tr in range(xt.n_trials):
    s = xt.trials[tr][ch].state_signal
    h = np.bincount(s.astype(int), minlength=xt.n_bins + 1)[1:] / s.size
    ax[2].plot(np.arange(1, xt.n_bins + 1), h, marker="o", label=f"trial {tr + 1}")
ax[2].set_xlabel("state")
ax[2].set_ylabel("P(state)")
ax[2].set_xticks(range(1, xt.n_bins + 1))
ax[2].legend()
ax[2].set_title("State occupancy")

out = REPO_ROOT / "plots" / "m2_states_VE.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print("saved", out)
