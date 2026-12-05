"""Illustration figures for docs/SDO_EXPLAINED.md.

Usage:  uv run python scripts/make_doc_figures.py [--out docs/img] [--seed 0]

Computes the demo pair only (xt channel 6 'VE' x pp unit 4, MATLAB 1-based) with the
demo parameters, then draws step-by-step pictures of what happens to the data.
Also prints the numbers quoted in the document.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdo.compute import populate_sdo_array3
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data
from sdo.matlab import matlab_round
from sdo.plot.colormap import get_sdo_colormap
from sdo.plot.stirpd import plot_stirpd
from sdo.px import get_pxt_from_xt
from sdo.sdo_utils import normsdo
from sdo.shuffle import shuffle_pp
from sdo.state import discretize_xt
from sdo.sdo_utils import reparameterize_sdo
from sdo.stats import perform_stats, test_stat_sig

XT, PP = 5, 3  # 0-based: VE x channel17_unit3
N_PTS = 20  # 10 ms at 2 kHz

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "img"))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)

xt = discretize_xt(load_xt_data(DEMO_XT))
pp = load_pp_data(DEMO_PP)
fs = xt.fs
c = xt.trials[0][XT]
env, states, edges = c.envelope, c.state_signal, c.signal_levels
spk = pp.trials[0][PP].times
n = xt.n_bins
st_ax = np.arange(1, n + 1)


def save(fig, name):
    fig.savefig(out / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def sdo_imshow(ax, m, title, cmap=None):
    if cmap is None:
        cmap = get_sdo_colormap(m[np.isfinite(m)])
        lim = None
    else:
        lim = (0, m.max())
    im = ax.imshow(m, origin="lower", cmap=cmap, extent=(0.5, n + 0.5, 0.5, n + 0.5),
                   vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
    ax.plot([0.5, n + 0.5], [0.5, n + 0.5], color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("x0: state BEFORE the spike")
    ax.set_ylabel("x1: state AFTER the spike")
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, shrink=0.85)


# ------------------------------------------------------------------ 1. states
t0 = 20.0
sel = (np.arange(env.size) / fs >= t0) & (np.arange(env.size) / fs < t0 + 2)
tt = np.arange(env.size)[sel] / fs
sp = spk[(spk >= t0) & (spk < t0 + 2)]
fig, axs = plt.subplots(1, 3, layout="constrained", figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[3, 3, 1.3]))
ax = axs[0]
ax.plot(tt, env[sel], lw=0.7)
for e in edges[1:-1]:
    ax.axhline(e, color="0.85", lw=0.5, zorder=0)
ax.vlines(sp, 0.9, 1.15, transform=ax.get_xaxis_transform(), color="r", lw=0.8, clip_on=False)
ax.set_yscale("log")
ax.set_xlabel("time (s), trial 1")
ax.set_ylabel("VE envelope (log scale)")
ax.set_title("(a) envelope, the 19 interior state edges (grey), spikes of unit 4 (red)", fontsize=10)
ax = axs[1]
ax.step(tt, states[sel], where="post", lw=0.7)
ax.vlines(sp, 0.9, 1.15, transform=ax.get_xaxis_transform(), color="r", lw=0.8, clip_on=False)
ax.set_ylim(0.5, n + 0.5)
ax.set_xlabel("time (s), trial 1")
ax.set_ylabel("state (1-20)")
ax.set_title("(b) the same signal after discretize: an integer state per sample", fontsize=10)
ax = axs[2]
occ = np.bincount(states.astype(int), minlength=n + 1)[1:]
ax.barh(st_ax, occ / occ.sum(), color="0.5")
ax.set_ylim(0.5, n + 0.5)
ax.set_xlabel("fraction of samples")
ax.set_title("(c) state occupancy", fontsize=10)
save(fig, "01_states.png")

# ------------------------------------------------------------------ 2. one spike
k = int(np.argmin(np.abs(spk - 20.5)))
st = matlab_round(fs * spk[k:k + 1])
raw0, raw1, i0, i1 = get_pxt_from_xt(env, st, edges, navg=(N_PTS, N_PTS), n_shift=1)
sm0, sm1, _, _ = get_pxt_from_xt(env, st, edges, navg=(N_PTS, N_PTS), smoothwid=1,
                                 smoothstd=1, n_shift=1)
win = np.arange(int(st[0]) - 25, int(st[0]) + 26)  # 1-based samples
fig, axs = plt.subplots(1, 4, layout="constrained", figsize=(19, 4.4))
ax = axs[0]
ax.step((win - st[0]) / fs * 1000, states[win - 1], where="mid", color="0.3")
ax.axvspan((i0.min() - st[0] - 0.5) / fs * 1000, (i0.max() - st[0] + 0.5) / fs * 1000,
           color="tab:blue", alpha=0.15, label="pre window -> px0")
ax.axvspan((i1.min() - st[0] - 0.5) / fs * 1000, (i1.max() - st[0] + 0.5) / fs * 1000,
           color="tab:orange", alpha=0.15, label="post window -> px1")
ax.axvline(0, color="r", lw=1)
ax.set_xlabel("time from spike (ms)")
ax.set_ylabel("state")
ax.legend(fontsize=8, loc="lower left")
ax.set_title(f"(a) one spike (trial 1, t = {spk[k]:.4f} s)", fontsize=10)
for ax, r, s, lab, col in ((axs[1], raw0, sm0, "px0", "tab:blue"),
                           (axs[2], raw1, sm1, "px1", "tab:orange")):
    ax.bar(st_ax, r[:, 0], color=col, alpha=0.4, label="counts / 20")
    ax.plot(st_ax, s[:, 0], "k.-", label="after Gaussian smoothing")
    ax.set_xlabel("state")
    ax.set_ylabel("probability")
    ax.legend(fontsize=8)
    ax.set_title(f"(b) {lab} for this spike" if lab == "px0" else f"(c) {lab} for this spike",
                 fontsize=10)
sdo_imshow(axs[3], sm1 @ sm0.T, "(d) outer product px1 · px0ᵀ\n(this spike's 'vote')",
           cmap="viridis")
save(fig, "02_one_spike.png")

# ------------------------------------------------------------------ full pair
shuffle_pp(pp, rng, use_channels=[PP])
ch = populate_sdo_array3(xt, pp, [XT], [PP], rng=rng, verbose=False)
test_stat_sig(perform_stats(ch))
ch = ch[0]
M, L = ch.sdos_joint[0], ch.sdos[0]
px0 = M.sum(axis=0)
P = normsdo(M, M)[0]
Ln = normsdo(L, M)[0]

fig, axs = plt.subplots(1, 4, layout="constrained", figsize=(21, 4.8), gridspec_kw=dict(width_ratios=[1, 0.6, 1, 1]))
sdo_imshow(axs[0], M, "(a) joint SDO M = mean of px1·px0ᵀ\nP(x0, x1 | spike)", cmap="viridis")
ax = axs[1]
bk_px0 = ch.bkgrnd_joint_sdo.sum(axis=0)
ax.bar(st_ax - 0.2, px0, width=0.4, label="before spikes (unit)")
ax.bar(st_ax + 0.2, bk_px0, width=0.4, color="0.6", label="all samples (background)")
ax.set_xlabel("x0 state")
ax.set_ylabel("probability")
ax.legend(fontsize=8)
ax.set_title("(b) column sums of M = p(x0 | spike)", fontsize=10)
sdo_imshow(axs[2], P, "(c) columns ÷ column sums\nP(x1 | x0, spike)", cmap="viridis")
sdo_imshow(axs[3], Ln, "(d) differential SDO, conditional form\nP(x1 | x0, spike) − I")
save(fig, "03_sdo_anatomy.png")

# ------------------------------------------------------------------ null comparison
sh = ch.shuffles[0]
mats = [
    (normsdo(L, M)[0], "(a) unit: P(x1|x0, spike) − I"),
    (normsdo(ch.bkgrnd_sdo, ch.bkgrnd_joint_sdo)[0], "(b) background: P(x1|x0) − I"),
    (normsdo(sh["SDOShuff_mean"], sh["SDOJointShuff_mean"])[0],
     "(c) shuffle mean: P(x1|x0, fake spike) − I"),
]
diff = mats[0][0] - mats[2][0]
diff[:, px0 < 0.002] = np.nan  # columns where the unit (almost) never fired carry no information
fig, axs = plt.subplots(1, 4, layout="constrained", figsize=(23, 4.8))
lim = max(np.abs(m).max() for m, _ in mats)
for ax, (m, t) in zip(axs, mats):
    sdo_imshow(ax, m, t)
sdo_imshow(axs[3], diff, "(d) unit − shuffle mean (the spike-specific part)\nblank: columns where the unit never fired")
save(fig, "04_null_comparison.png")

# ------------------------------------------------------------------ reparameterisation
fig, axs = plt.subplots(1, 3, layout="constrained", figsize=(16, 4.6))
sdo_imshow(axs[0], ch.bkgrnd_sdo, "(a) background diff SDO, raw\n(weighted by background p(x0))")
sdo_imshow(axs[1], reparameterize_sdo(ch.bkgrnd_sdo, ch.bkgrnd_joint_sdo, M),
           "(b) background reparameterised\n(P(x1|x0) − I) × unit p(x0)")
sdo_imshow(axs[2], L, "(c) unit diff SDO, raw\n(weighted by unit p(x0))")
save(fig, "05_reparameterise.png")

# ------------------------------------------------------------------ STIRPD
f = plt.figure(figsize=(11, 5.5))
plot_stirpd(ch.stirpd[0], N_PTS, n_spikes=ch.stats[0]["nEvents"], bin_dura_ms=1000 / fs,
            title="channel17_unit3 → VE", ax=f.add_subplot())
save(f, "06_stirpd.png")

# ------------------------------------------------------------------ numbers for the text
print(f"spike used in fig 2: trial 1, t={spk[k]:.4f}s, sample {int(st[0])}, "
      f"pre samples {int(i0.min())}-{int(i0.max())}, post {int(i1.min())}-{int(i1.max())}")
print("raw px0 nonzero:", {int(s): round(float(v), 3) for s, v in zip(st_ax, raw0[:, 0]) if v})
print("raw px1 nonzero:", {int(s): round(float(v), 3) for s, v in zip(st_ax, raw1[:, 0]) if v})
print("gauss kernel:", np.round(np.exp(-np.arange(-1, 2) ** 2 / 2) / np.exp(-np.arange(-1, 2) ** 2 / 2).sum(), 4))
print(f"nSpikes={ch.stats[0]['nEvents']}, sum(M)={M.sum():.6f}, max|colsum(L)|={np.abs(L.sum(0)).max():.2e}")
print("unit p(x0) mode state:", int(np.argmax(px0)) + 1, " background p(x0) mode:", int(np.argmax(bk_px0)) + 1)
print("mean x0 state unit / bkgd:", round(float(st_ax @ px0), 2), round(float(st_ax @ bk_px0), 2))
iu, ib = ch.stats[0]["isSig_Unit"], ch.stats[0]["isSig_Bkgd"]
for kk in iu:
    print(f"  {kk:28s} unit sig: {int(np.sum(iu[kk]))}/{np.size(iu[kk])}   "
          f"bkgd sig: {int(np.sum(ib[kk]))}/{np.size(ib[kk])}")
print("median shuffle std (diff SDO):", float(np.median(sh["SDOShuff_std"])))
print(f"Saved figures to {out}")
