"""Port of +SAT/+plot/plotHeader.m (+ sdoMultiMat.plot / plotStirpd): the full figure set
for one xt channel x pp unit. Returns a dict name -> matplotlib Figure."""

from __future__ import annotations

import matplotlib.pyplot as plt

from ..compute import SdoChannel
from .joint_diff import PLOT_NONNEG_RTOL, plot_joint_diff_sdo
from .quiver_shear import quiver_sdo, shear_sdo
from .significance import array_sig, px0_sig, rising_falling_state
from .split_symmetry import plot_split_symmetry_sdo
from .stirpd import plot_stirpd


def plot_header(ch: SdoChannel, u: int, fs: float, filt=True, nonneg_rtol=None) -> dict:
    tol = PLOT_NONNEG_RTOL if nonneg_rtol is None else nonneg_rtol
    sh = ch.shuffles[u]
    d3 = [ch.sdos[u], ch.bkgrnd_sdo, sh["SDOShuff_mean"]]
    j3 = [ch.sdos_joint[u], ch.bkgrnd_joint_sdo, sh["SDOJointShuff_mean"]]
    kw = dict(neuron_name=ch.neuron_names[u], signal_type=ch.signal_type, filt=filt, nonneg_rtol=tol)
    figs = {}
    print(f"Plotting {ch.signal_type} x {ch.neuron_names[u]}")
    figs["01_jointdiff_px0"] = plot_joint_diff_sdo(d3, j3, normalization="px0", **kw)
    figs["02_jointdiff_unity"] = plot_joint_diff_sdo(d3, j3, normalization="unity", **kw)
    figs["03_split_symmetry"] = plot_split_symmetry_sdo(d3, j3, normalization="px0", **kw)
    figs["04_rising_falling"] = rising_falling_state(ch, u)
    figs["05_array_sig"] = array_sig(ch, u, normalization="px0")[0]
    figs["06_px0_sig"] = px0_sig(ch, u)
    figs["07_quiver"] = quiver_sdo(ch.sdos[u], filt=filt, nonneg_rtol=tol)
    figs["08_shear"] = shear_sdo(ch.sdos[u], filt=filt, nonneg_rtol=tol)
    n_px0 = ch.stirpd[u].shape[1] // 2
    f = plt.figure(figsize=(11, 6.5))
    plot_stirpd(ch.stirpd[u], n_px0, n_spikes=ch.stats[u]["nEvents"], bin_dura_ms=1000 / fs,
                title=f"{ch.neuron_names[u]} → {ch.signal_type}", ax=f.add_subplot())
    figs["09_stirpd"] = f
    return figs
