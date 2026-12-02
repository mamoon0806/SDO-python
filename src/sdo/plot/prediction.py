"""Prediction-error figures: port of predictionError.plot -> +SAT/+predict/plotErrorStruct.m.

Figure order (as MATLAB creates them for the demo):
  1  error_v_state         mean L0/L1/L2 error by x0 state (stacked bars)
  2  px_v_x                predicted px1 per hypothesis vs. observed x1
  3  error_rates           cumulative L0/L1/L2 error, x0-state ordered
  4  relative_error_rates  SDO-t0t1 and STA-SDO cumulative differences
  5-7 pxDistance           violins of KLD, logLikelihood, DStat (+ bootstrap median CI)
  8-17 testSig             per metric (L0, L1, KLD, logLikelihood, DStat): EDF and BS-distribution

Random parts (pxDistance bootstrap, testSig pairedresample) use numpy RNG -> statistical match.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from .common import underscores2spaces

GREEN_OLIVE = (0, 0.804, 0.4)


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def assign_plotter_properties(field_names) -> dict:
    """Port of +SAT/+predict/assignPlotterProperties.m (first 7 hypotheses; the rest random)."""
    base = [
        ((230 / 255, 0, 0), "--", 2.0),
        ((179 / 255, 179 / 255, 0), "-", 1.5),
        ((0, 0.4470, 0.7410), "-", 1.0),
        ((34 / 255, 0, 204 / 255), ":", 1.5),
        ((0, 0, 0), "-", 1.0),
        ((21 / 255, 128 / 255, 0), "-", 1.0),
        ((0.8500, 0.3250, 0.0980), "-", 2.0),
    ]
    rng = np.random.default_rng()
    out = {}
    for i, f in enumerate(field_names):
        c, ls, lw = base[i] if i < len(base) else (tuple(rng.random(3)), "-", 1.0)
        out[f] = dict(color=c, LineStyle=ls, LineWidth=lw)
    return out


def _ls(s):
    return {":": (0, (1, 1.5))}.get(s, s)


def capitalize_line(s: str) -> str:
    """Port of utils/capitalizeLine.m."""
    return s[:1].upper() + s[1:]


def get_ideal_axis_length(y: float, mode: str) -> float:
    """Port of utils/getidealaxislength.m (including the 'min' branch's /denom quirk)."""
    n_digits = len(str(int(abs(_mround(y)))))
    denom = 10 ** (n_digits - 1)
    if mode == "max":
        y_max = math.ceil(y / denom) * denom
        y_len = min(y_max, _mround(math.floor(y / denom) * denom * 1.5))
        return y_max if y_len == 0 else y_len
    y_min = math.floor(y / denom) * denom
    y_len = max(y_min, _mround(math.ceil(y / denom) / denom * 1.5))  # MATLAB: /denom (sic)
    return y_min if y_len == 0 else y_len


def _mround(x):
    return math.copysign(math.floor(abs(x) + 0.5), x)


def paired_resample(data: np.ndarray, n_shuffles: int, rng) -> np.ndarray:
    """Port of utils/pairedresample.m: [nObs x nGroups] -> [nObs x nGroups x nShuffles],
    the same resampled rows for every group."""
    n_obs = data.shape[0]
    li = rng.integers(0, n_obs, size=(n_obs, n_shuffles))
    return np.transpose(data[li], (0, 2, 1))


def ksdensity(y: np.ndarray, npoints: int = 100):
    """MATLAB ksdensity defaults: normal kernel, robust Silverman bandwidth, 100 points over
    [min - 3 bw, max + 3 bw]. Returns (f, u, bw)."""
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    n = y.size
    sig = np.median(np.abs(y - np.median(y))) / 0.6745
    if sig <= 0:
        sig = y.max() - y.min()
    bw = sig * (4 / (3 * n)) ** 0.2 if sig > 0 else 1.0
    u = np.linspace(y.min() - 3 * bw, y.max() + 3 * bw, npoints)
    z = (u[:, None] - y[None, :]) / bw
    f = np.exp(-0.5 * z**2).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))
    return f, u, bw


def violin(ax, Y: np.ndarray, facecolor=None, edgecolor="k", facealpha=0.5, mc="k", medc="r"):
    """Port of external/violin/violin.m (default options, column per violin)."""
    Y = np.asarray(Y, dtype=float)
    m = Y.shape[1]
    if facecolor is None:
        facecolor = [(1, 0.5, 0)] * m
    F, U = [], []
    for i in range(m):
        f, u, _ = ksdensity(Y[:, i])
        F.append(f / f.max() * 0.3)
        U.append(u)
    MED = np.nanmedian(Y, axis=0)
    MX = np.nanmean(Y, axis=0)
    p_mean = p_med = None
    for i in range(m):
        x = i + 1
        f, u = F[i], U[i]
        ax.fill(np.r_[f + x, (x - f)[::-1]], np.r_[u, u[::-1]], color=facecolor[i],
                alpha=facealpha, ec="none")
        ax.plot(np.r_[f + x, (x - f)[::-1]], np.r_[u, u[::-1]], color=edgecolor, lw=0.5)
        for val, col, key in ((MX[i], mc, "mean"), (MED[i], medc, "med")):
            w = np.interp(val, u, f)
            (h,) = ax.plot([x + w, x - w], [val, val], color=col, lw=2)
            if key == "mean":
                p_mean = h
            else:
                p_med = h
    ax.set_xlim(0.5, m + 0.5)
    ax.set_ylim(min(u.min() for u in U), max(u.max() for u in U))
    ax.tick_params(length=0)
    return [p_mean, p_med], MX, MED


# --------------------------------------------------------------------------- #
# plotters
# --------------------------------------------------------------------------- #
def error_v_state(error_struct, plot_prop=None, method="mean"):
    """Port of +SAT/+predict/+plot/error_v_state.m (method 'mean' as plotErrorStruct calls it)."""
    x0 = np.sort(error_struct[0]["x0States"])
    n_bins = len(error_struct[0]["L0_x_state"])
    sfields = [e["fieldname"] for e in error_struct]
    etitles = ["1/0  Error", "Magnitude of Error", "Squared Magnitude of Error"]
    nx0 = np.histogram(x0, bins=np.arange(1, n_bins + 2))[0].astype(float)  # last bin closed
    meth = capitalize_line(method)
    fig, axs = plt.subplots(1, 3, figsize=(17, 10))
    for ee, ax in enumerate(axs):
        dat = np.zeros((n_bins, len(sfields)))
        with np.errstate(invalid="ignore", divide="ignore"):
            for hh, e in enumerate(error_struct):
                dat[:, hh] = e[f"L{ee}_x_state"] / nx0
        bottom = np.zeros(n_bins)
        xs = np.arange(1, n_bins + 1)
        for hh, f in enumerate(sfields):
            v = np.nan_to_num(dat[:, hh])
            color = plot_prop[f]["color"] if plot_prop else None
            ax.bar(xs, v, bottom=bottom, width=0.8, color=color, edgecolor="k", lw=0.5, label=f)
            bottom = bottom + v
        ax.set_title(f"{meth} {etitles[ee]} prediction error, by state", fontweight="bold")
        ax.legend(loc="upper right")
        ax.set_xlabel("$x_0$ State")
        ax.set_ylabel(f"{meth} [{etitles[ee]}|$x_0$]")
        ax.set_xlim(0, n_bins + 1)
    fig.tight_layout()
    return fig


def px_v_x(pd_px1: dict, x1: np.ndarray, sub_index=None):
    """Port of +SAT/+predict/+plot/px_v_x.m."""
    x1 = np.asarray(x1)
    sub = np.arange(x1.size) if sub_index is None else np.asarray(sub_index)
    n_spk = sub.size
    order = np.argsort(x1[sub], kind="stable")
    x1_x = x1[sub][order]
    x1_idx = sub[order]
    names = list(pd_px1)
    ncols = math.ceil(math.sqrt(len(names)))
    nrows = math.ceil(len(names) / ncols)
    vmax = max(np.max(v) for v in pd_px1.values())
    cmap = plt.get_cmap("bone_r")
    fig, axs = plt.subplots(nrows, ncols, figsize=(17, 10), squeeze=False)
    for hh, name in enumerate(names):
        ax = axs.flat[hh]
        m = pd_px1[name][:, x1_idx]
        im = ax.imshow(m, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                       extent=(0.5, n_spk + 0.5, 0.5, m.shape[0] + 0.5), interpolation="nearest")
        ax.scatter(np.arange(1, n_spk + 1), x1_x, c="r", marker="x", s=20, linewidths=0.8)
        ax.set_title(r"PMF p[x,(s,s+$\Delta$t)] v. x(s)", fontweight="bold")
        ax.set_xlabel(rf"X(s,s+$\Delta$t)-Sorted subset of {n_spk} events")
        ax.set_ylabel(r"P[x,(s,s+$\Delta$t)]")
        fig.colorbar(im, ax=ax)
        ax.text(5, 2, name, color="k", fontsize=18)
        ax.text(n_spk - 10, 2, "Observed\npost-spike state", color="r", fontsize=8, ha="right")
    for ax in list(axs.flat)[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def _cum_error_subplot(ax, error_struct, target, plot_prop):
    """getCumulativeErrorRateSubplot in error_rates.m (yyaxis version)."""
    x0 = error_struct[0]["x0States"]
    xi = np.argsort(x0, kind="stable")
    x0s = x0[xi]
    n = x0.size
    for e in error_struct:
        y = np.cumsum(np.asarray(e[target], dtype=float)[xi])
        xs = np.arange(1, n + 1)
        if plot_prop:
            p = plot_prop[e["fieldname"]]
            ax.plot(xs, y, color=p["color"], ls=_ls(p["LineStyle"]), lw=p["LineWidth"],
                    label=e["fieldname"])
        else:
            ax.plot(xs, y, label=e["fieldname"])
    ax.set_xlabel(f"({underscores2spaces(error_struct[0]['reference'])} State-ordered) Spiking Events")
    ax.set_ylabel("Cumulative Error")
    ax2 = _state_overlay(ax, x0s)
    ax.legend(loc="upper left")
    return ax2


def _state_overlay(ax, x0s):
    n = x0s.size
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, n + 1), x0s, color=GREEN_OLIVE, lw=0.8)
    ax2.set_ylabel("$T_0$ State of sorted Spike", color=GREEN_OLIVE)
    ax2.tick_params(axis="y", colors=GREEN_OLIVE)
    ax2.set_ylim(1, x0s.max())
    ax.set_xlim(0, n)
    return ax2


def error_rates(error_struct, plot_prop=None):
    """Port of +SAT/+predict/+plot/error_rates.m (png path: yyaxis overlay)."""
    fig, axs = plt.subplots(1, 3, figsize=(17, 10))
    for ax, (f, t) in zip(axs, [("L0_running", "Cumulative L0 (0/1) error"),
                                ("L1_running", "Cumulative L1 error"),
                                ("L2_running", "Cumulative L2 error")]):
        _cum_error_subplot(ax, error_struct, f, plot_prop)
        ax.set_title(t, fontweight="bold")
    fig.tight_layout()
    return fig


def relative_error_rates(error_struct, comp_cell=(("SDO", "t0t1"), ("STA", "SDO"))):
    """Port of +SAT/+predict/+plot/relative_error_rates.m."""
    x0 = error_struct[0]["x0States"]
    xi = np.argsort(x0, kind="stable")
    x0s = x0[xi]
    n = x0.size
    by = {e["fieldname"]: e for e in error_struct}
    fig, axs = plt.subplots(1, 3, figsize=(17, 10))
    for ee, ax in enumerate(axs):
        f = f"L{ee}_running"
        for a, b in comp_cell:
            d = (np.cumsum(np.asarray(by[a][f], float)[xi])
                 - np.cumsum(np.asarray(by[b][f], float)[xi]))
            ax.plot(np.arange(1, n + 1), d, lw=0.8, label=f"{a}-{b}")
        _state_overlay(ax, x0s)
        ax.legend(loc="upper left")
        ax.set_title(rf"Cumulative $\Delta$L{ee} error", fontweight="bold")
        ax.set_xlim(1, n)
        ax.autoscale(axis="y", tight=True)  # axis([1,N_SPIKES,-inf,inf])
    fig.tight_layout()
    return fig


def px_distance(error_struct, px_field, n_draws=1000, plot_prop=None, rng=None):
    """Port of +SAT/+predict/+plot/pxDistance.m.

    Quirk kept: the bootstrap draws randi(N_SPIKES, N_DRAWS) -> an N_DRAWS x N_DRAWS index
    matrix, so each bootstrap median is over N_DRAWS (=1000) samples, not N_SPIKES.
    """
    rng = np.random.default_rng() if rng is None else rng
    z_score = 2
    sfields = [e["fieldname"] for e in error_struct]
    metric = np.vstack([np.asarray(e[px_field], dtype=float).ravel() for e in error_struct])
    n_spk = metric.shape[1]
    fig, ax = plt.subplots(figsize=(17, 10))
    fc = [plot_prop[f]["color"] for f in sfields] if plot_prop else None
    handles, _, _ = violin(ax, metric.T, facecolor=fc)
    labels = ["Mean", "Median"]
    if n_draws:
        li = rng.integers(0, n_spk, size=(n_draws, n_draws))
        boot = np.vstack([np.median(metric[hh][li], axis=0) for hh in range(len(sfields))])
        med = np.median(metric, axis=1)
        sem = boot.std(axis=1, ddof=1)
        h = ax.errorbar(np.arange(1, len(sfields) + 1), med, yerr=z_score * sem, ls="none",
                        color="k", capsize=3, lw=0.6)
        handles.append(h)
        labels.append("data1")  # MATLAB's auto-updated legend entry for the errorbar
        ax.set_ylabel(rf"{px_field}$\pm$ 95% C.I. S.E.M")
    else:
        ax.set_ylabel(px_field)
    ax.legend(handles, labels, loc="upper right", frameon=False, fontsize=14)
    ax.set_xticks(np.arange(1, len(sfields) + 1), sfields)
    ax.set_title(f"{px_field} distribution; HH- Predicted x Observed Distributions",
                 fontweight="bold")
    return fig


def test_sig_plots(error_struct, data_field, p_val=0.05, n_shuffles=1000, stat_type="sum",
                   plot_prop=None, rng=None):
    """Port of the plotting part of +SAT/+predict/testSig.m (one data field): bootstrap EDF
    with (1-p) CI, and its first difference ("BS-Distribution").

    The anova1 / multcompare tables testSig also computes are discarded by plotErrorStruct
    (nargout = 0), so they are not computed here.
    """
    rng = np.random.default_rng() if rng is None else rng
    names = [e["fieldname"] for e in error_struct]
    hh_err = np.column_stack([np.asarray(e[data_field], dtype=float).ravel() for e in error_struct])
    shuff = paired_resample(hh_err, n_shuffles, rng)  # [nObs x nH x nShuff]
    if stat_type.lower() == "sum":
        dist = shuff.sum(axis=0).T
    elif stat_type.lower() == "mean":
        dist = shuff.mean(axis=0).T
    else:
        dist = np.median(shuff, axis=0).T  # [nShuff x nH]
    e_min = math.floor(dist.min()) - 1
    e_max = math.ceil(dist.max()) + 1
    if e_min > 1 and e_max > e_min:
        e_min = get_ideal_axis_length(e_min, "min")
        e_max = get_ideal_axis_length(e_max, "max")
    e_min, e_max = int(e_min), int(e_max)
    n_hh = len(names)
    edf = np.zeros((e_max - e_min, n_hh))
    for xi in range(1, e_max - e_min + 1):
        edf[xi - 1] = np.sum(dist < e_min + xi, axis=0) / n_shuffles
    x_bar = dist.mean(axis=0)
    ci = np.zeros(n_hh)
    for hh in range(n_hh):
        pos = np.nonzero(edf[:, hh] > 1 - p_val)[0]
        ci[hh] = e_min + (pos[0] + 1) - x_bar[hh] if pos.size else 0

    fname = underscores2spaces(data_field)
    # x positions: MATLAB plots against row index and relabels ticks as index + eMin.
    xs = np.arange(1, edf.shape[0] + 1) + e_min

    def _lines(ax, Y, x):
        for hh, n in enumerate(names):
            if plot_prop:
                p = plot_prop[n]
                ax.plot(x, Y[:, hh], color=p["color"], ls=_ls(p["LineStyle"]), lw=p["LineWidth"],
                        label=n)
            else:
                ax.plot(x, Y[:, hh], label=n)

    f1, ax = plt.subplots(figsize=(17, 10))
    _lines(ax, edf, xs)
    ax.errorbar(x_bar, 0.5 * np.ones(n_hh), xerr=np.abs(ci), ls="none", color="k", capsize=4,
                lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("p(Error < X| Hypothesis)")
    ax.set_xlabel(f"{stat_type} Error")
    ax.set_title(f"{stat_type} {fname} EDF w/ {(1 - p_val) * 100:g}% CI", fontweight="bold")
    ax.legend(loc="upper right")

    f2, ax = plt.subplots(figsize=(17, 10))
    _lines(ax, np.diff(edf, axis=0), xs[:-1])
    ax.set_xlabel("Cumulative Error")
    ax.set_ylabel("p(Error)")
    ax.set_title(f"{stat_type} {fname} BS-Distribution", fontweight="bold")
    ax.legend(loc="upper right")
    return f1, f2, dict(edf=edf, e_min=e_min, x_bar=x_bar, ci=ci, dist=dist)


test_sig_plots.__test__ = False


def plot_error_struct(error_struct, x1=None, alpha=0.05, n_shuffles=1000, plot_prop=None,
                      stat_type="sum", rng=None) -> dict:
    """Port of +SAT/+predict/plotErrorStruct.m. Returns {name: figure} in MATLAB order."""
    rng = np.random.default_rng() if rng is None else rng
    sfields = [e["fieldname"] for e in error_struct]
    plot_prop = plot_prop or assign_plotter_properties(sfields)
    figs = {}
    figs["pred01_error_v_state"] = error_v_state(error_struct, plot_prop)
    x1 = error_struct[0]["x0States"] if x1 is None else x1
    figs["pred02_px_v_x"] = px_v_x({e["fieldname"]: e["predicted_px"] for e in error_struct}, x1)
    figs["pred03_error_rates"] = error_rates(error_struct, plot_prop)
    figs["pred04_relative_error_rates"] = relative_error_rates(error_struct)
    k = 5
    for f in ("KLD", "logLikelihood", "DStat"):
        figs[f"pred{k:02d}_pxDistance_{f}"] = px_distance(error_struct, f, n_shuffles, plot_prop, rng)
        k += 1
    for f in ("L0_running", "L1_running", "KLD", "logLikelihood", "DStat"):
        a, b, _ = test_sig_plots(error_struct, f, alpha, n_shuffles, stat_type, plot_prop, rng)
        figs[f"pred{k:02d}_BootStrapEDF-{f}"] = a
        figs[f"pred{k + 1:02d}_BootStrapDist-{f}"] = b
        k += 2
    return figs


def plot_prediction_error(pe, reference="x1", rng=None) -> dict:
    """Port of predictionError.plot (saveFig 0, reference 'x1')."""
    x1 = pe.ground_truth["x1" if reference == "x1" else "xs"]
    return plot_error_struct(pe.error_struct, x1=x1, alpha=pe.p_val, n_shuffles=pe.n_shuffles,
                             rng=rng)
