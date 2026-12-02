"""Class wrappers that mirror the MATLAB toolkit's objects.

    MATLAB                               Python
    xtdc = xtDataCell(); xtdc.import(x)  xtdc = XtDataCell(); xtdc.import_(x)
    xtdc.dataField = 'envelope'          xtdc.data_field = "envelope"
    xtdc = xtdc.discretize()             xtdc.discretize()
    ppdc = ppDataCell(); ppdc.import(p)  ppdc = PpDataCell(); ppdc.import_(p)
    ppdc.shuffle                         ppdc.shuffle(rng=rng)
    smm = sdoMultiMat()                  smm = SdoMultiMat()
    smm.compute(xtdc, ppdc)              smm.compute(xtdc, ppdc, rng=rng)
    smm.plot(6, 4)                       smm.plot(6, 4)
    smm.plotStirpd(6, 4)                 smm.plot_stirpd(6, 4)
    pe = smm.getPredictionError(...)     pe = smm.get_prediction_error(xtdc, ppdc, 6, 4)
    plot(pe)                             pe.plot()

**Channel and trial numbers in this module are MATLAB-style 1-based** (XT_CH_NO = 6 means the
sixth xt channel), so MATLAB scripts translate line by line. The functional API underneath
(sdo.compute, sdo.stats, ...) stays 0-based.

These classes are thin: every computation is delegated to the verified functions.
`import` is a Python keyword, hence `import_`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .compute import SdoChannel, populate_sdo_array3
from .io import PpData, XtData, load_pp_data, load_xt_data
from .predict import get_prediction_error
from .sdo_utils import normsdo, split_symmetry
from .shuffle import shuffle_pp
from .state import discretize_xt
from .stats import perform_stats, test_stat_sig


def _idx(nums, n_total):
    """1-based MATLAB channel/trial numbers (None/[] -> all) -> 0-based list."""
    if nums is None:
        return list(range(n_total))
    nums = np.atleast_1d(nums).astype(int).tolist()
    if not nums:
        return list(range(n_total))
    if min(nums) < 1 or max(nums) > n_total:
        raise IndexError(f"channel/trial numbers are 1-based, 1..{n_total}; got {nums}")
    return [k - 1 for k in nums]


def _rng(rng):
    if rng is None or isinstance(rng, (int, np.integer)):
        return np.random.default_rng(rng)
    return rng


# --------------------------------------------------------------------------- #
# xtDataCell / ppDataCell
# --------------------------------------------------------------------------- #
class XtDataCell:
    """Mirror of xtDataCell.m (import, discretize, subsample). Wraps an `XtData`."""

    def __init__(self, data: XtData | None = None):
        self.data: XtData | None = data

    def import_(self, xt_data: XtData | str | Path) -> "XtDataCell":
        """xtDataCell.import: from a loaded XtData or a .mat path (first variable in the file)."""
        self.data = xt_data if isinstance(xt_data, XtData) else load_xt_data(xt_data)
        return self

    # -- state-mapping properties (forwarded to the data) --
    def _get(self, name):
        return getattr(self.data, name)

    data_field = property(lambda s: s._get("data_field"), lambda s, v: setattr(s.data, "data_field", v))
    map_method = property(lambda s: s._get("map_method"), lambda s, v: setattr(s.data, "map_method", v))
    max_mode = property(lambda s: s._get("max_mode"), lambda s, v: setattr(s.data, "max_mode", v))
    n_bins = property(lambda s: s._get("n_bins"), lambda s, v: setattr(s.data, "n_bins", int(v)))

    n_trials = property(lambda s: s.data.n_trials)
    n_channels = property(lambda s: s.data.n_channels)
    fs = property(lambda s: s.data.fs)
    sensor = property(lambda s: s.data.sensor)
    tr_time_len = property(lambda s: s.data.tr_time_len)
    discretized_data = property(lambda s: s.data.discretized)

    def discretize(self) -> "XtDataCell":
        """xtDataCell.discretize: state levels + stateSignal for every channel."""
        discretize_xt(self.data)
        return self

    def subsample(self, use_trials=None, use_channels=None) -> "XtDataCell":
        """xtDataCell.subsample (1-based): a copy with the selected trials/channels.
        trTimeLen is kept from the parent, as in dataCellSuperClass.subsample."""
        tr = _idx(use_trials, self.n_trials)
        ch = _idx(use_channels, self.n_channels)
        d = copy.copy(self.data)
        d.trials = [[self.data.trials[t][c] for c in ch] for t in tr]
        d.metadata = [self.data.metadata[t] for t in tr] if self.data.metadata else self.data.metadata
        d.tr_time_len_fixed = np.asarray(self.data.tr_time_len)[tr]
        return XtDataCell(d)

    def __repr__(self):
        if self.data is None:
            return "XtDataCell(empty)"
        return (f"XtDataCell({self.n_trials} trials x {self.n_channels} channels, fs={self.fs:g}, "
                f"dataField={self.data_field!r}, discretized={self.discretized_data})")


class PpDataCell:
    """Mirror of ppDataCell.m (import, shuffle, subsample). Wraps a `PpData`."""

    def __init__(self, data: PpData | None = None):
        self.data: PpData | None = data

    def import_(self, pp_data: PpData | str | Path) -> "PpDataCell":
        self.data = pp_data if isinstance(pp_data, PpData) else load_pp_data(pp_data)
        return self

    n_shuffles = property(lambda s: s.data.n_shuffles, lambda s, v: setattr(s.data, "n_shuffles", int(v)))
    shuff_method = property(lambda s: s.data.shuff_method)
    n_trials = property(lambda s: s.data.n_trials)
    n_channels = property(lambda s: s.data.n_channels)
    fs = property(lambda s: s.data.fs)
    sensor = property(lambda s: s.data.sensor)
    n_trial_events = property(lambda s: s.data.n_trial_events)
    tr_time_len = property(lambda s: s.data.tr_time_len)
    shuffled_spikes = property(lambda s: s.data.shuffled)

    def shuffle(self, use_channels=None, n_shuffles=None, rng=None) -> "PpDataCell":
        """ppDataCell.shuffle (ISI method). rng: numpy Generator or int seed."""
        ch = None if use_channels is None else _idx(use_channels, self.n_channels)
        shuffle_pp(self.data, _rng(rng), n_shuffles=n_shuffles, use_channels=ch)
        return self

    def subsample(self, use_trials=None, use_channels=None) -> "PpDataCell":
        """ppDataCell.subsample (1-based). trTimeLen is kept from the parent (it is the max
        spike time over *all* units, and MATLAB does not recompute it)."""
        tr = _idx(use_trials, self.n_trials)
        ch = _idx(use_channels, self.n_channels)
        d = copy.copy(self.data)
        d.trials = [[self.data.trials[t][c] for c in ch] for t in tr]
        d.metadata = [self.data.metadata[t] for t in tr] if self.data.metadata else self.data.metadata
        d.tr_time_len_fixed = np.asarray(self.data.tr_time_len)[tr]
        return PpDataCell(d)

    def __repr__(self):
        if self.data is None:
            return "PpDataCell(empty)"
        return (f"PpDataCell({self.n_trials} trials x {self.n_channels} units, "
                f"shuffled={self.shuffled_spikes})")


# --------------------------------------------------------------------------- #
# sdoMat (one xt x pp pair)
# --------------------------------------------------------------------------- #
@dataclass
class SdoMat:
    """Mirror of sdoMat.m as filled by sdoMultiMat.extract / importSdoStruct (one pair)."""

    xt_ch_name: str
    pp_ch_name: str
    state_mapping: np.ndarray
    sdo: np.ndarray
    sdo_joint: np.ndarray
    sdo_bkgrnd: np.ndarray
    sdo_bkgrnd_joint: np.ndarray
    shuffles: dict
    stirpd: np.ndarray
    stats: dict
    n_events: int
    px_properties: dict
    fs: float
    sig_pval: float = 0.05
    px0_dura_ms: float = -10
    px1_dura_ms: float = 10
    n_states: int = 20
    _channel: SdoChannel | None = field(default=None, repr=False)
    _u: int = field(default=0, repr=False)

    def plot(self, filt=True) -> dict:
        """sdoMat.plot -> SAT.plot.plotHeader figure set (incl. STIRPD). Returns {name: fig}."""
        from .plot.header import plot_header
        return plot_header(self._channel, self._u, self.fs, filt=filt)

    def norm_sdo(self, method="px0") -> np.ndarray:
        return normsdo(self.sdo, self.sdo_joint, method)[0]


# --------------------------------------------------------------------------- #
# sdoMultiMat
# --------------------------------------------------------------------------- #
class SdoMultiMat:
    """Mirror of sdoMultiMat.m: computes and holds the SDOs of every xt x pp pair.

    Attributes mirror the MATLAB properties (snake_case): fs, n_xt_channels, n_pp_channels,
    px0_dura_ms, px1_dura_ms, z_delay, n_shift, filter_wid, filter_std, n_events_used,
    sig_pval, n_sig_values, z_score, sig_mat, sdo_struct (list[SdoChannel]),
    xt_properties, pp_properties, px_properties.
    """

    def __init__(self):
        self.fs = 0.0
        self.n_xt_channels = 0
        self.n_pp_channels = 0
        self.px0_dura_ms = -10
        self.px1_dura_ms = 10
        self.z_delay = 0
        self.n_shift = 1
        self.filter_wid = 0
        self.filter_std = 0
        self.n_events_used = 0
        self.sig_pval = 0.05
        self.n_sig_values = 1
        self.z_score = False
        self.sig_mat = []
        self.sdo_struct: list[SdoChannel] = []
        self.xt_properties: dict | None = None
        self.pp_properties: dict | None = None
        self.px_properties: dict | None = None
        self._populated = False

    # ------------------------------------------------------------------ compute
    def compute(self, xtdc: XtDataCell, ppdc: PpDataCell, use_xt_channels=None,
                use_pp_channels=None, use_trials=None, *, method: str = "original",
                rng=None, lean: bool = False, keep_pairs=(), verbose: bool = True,
                fix_shuffle_grouping: bool = False, fix_state_wise: bool = False) -> "SdoMultiMat":
        """sdoMultiMat.compute: populateSDOArray3 -> performStats -> testStatSig.

        Channel/trial numbers are 1-based (default: all). As in MATLAB, the result is indexed
        relative to the selected channels. ppdc must already be shuffled (ppdc.shuffle).
        rng: numpy Generator or int seed for the background subsample. Passing the same
        Generator used for ppdc.shuffle reproduces scripts/run_demo.py exactly.
        lean: drop the raw [20 x 20 x nShuffles] stacks after each channel's statistics
        (keeps mean/std; MATLAB keeps them, ~1 GB for the demo). keep_pairs: 1-based
        (xt, pp) pairs whose stacks are kept anyway, e.g. {(6, 4)}.
        fix_*: NON-FAITHFUL corrected modes (off by default, see PORTING_NOTES.md).
        """
        if method != "original":
            raise NotImplementedError("only method='original' (the demo's) is ported")
        rng = _rng(rng)
        xs = xtdc.subsample(use_trials, use_xt_channels)
        ps = ppdc.subsample(use_trials, use_pp_channels)
        if not xs.discretized_data:
            xs.discretize()
        xt, pp = xs.data, ps.data
        self.fs = xt.fs
        self.n_events_used = pp.n_trial_events.sum(axis=1)
        n_pts = int(round(self.px1_dura_ms * xt.fs / 1000))  # MATLAB passes px1DuraMs for both

        keep = {tuple(p) for p in keep_pairs}
        sdo = []
        for m in range(xt.n_channels):
            ch = populate_sdo_array3(xt, pp, [m], px_npoints=n_pts, px_shift=self.n_shift,
                                     px_delay=self.z_delay, rng=rng, verbose=False,
                                     fix_shuffle_grouping=fix_shuffle_grouping)
            perform_stats(ch)
            if pp.n_shuffles > 0:
                test_stat_sig(ch, self.sig_pval, self.z_score, fix_state_wise=fix_state_wise)
            if lean:
                for u, sh in enumerate(ch[0].shuffles):
                    if (m + 1, u + 1) not in keep:
                        sh["SDOShuff"] = sh["SDOJointShuff"] = None
            sdo.extend(ch)
            if verbose:
                print(f"Finished Ch#{m + 1}/{xt.n_channels}")

        self.sdo_struct = sdo
        self.n_xt_channels = len(sdo)
        self.n_pp_channels = len(sdo[0].sdos)
        self._populated = True
        self.xt_properties = dict(xtDataName="", DataFieldname=xt.data_field, IDFieldname="sensor",
                                  MapMethod=xt.map_method, MaxMode=xt.max_mode)
        self.pp_properties = dict(ppDataName="", IDFieldname="sensor")
        self.px_properties = dict(px0DurationMs=self.px0_dura_ms, px1DurationMs=self.px1_dura_ms,
                                  smoothingFilterWidth=self.filter_wid,
                                  smoothingFilterStd=self.filter_std,
                                  x1StartShift=self.n_shift, x0x1Delay=self.z_delay,
                                  nShift=self.n_shift, zDelay=self.z_delay)
        for ch in sdo:
            ch.params = dict(xt=self.xt_properties, pp=self.pp_properties, px=self.px_properties)
        return self

    def _check(self):
        if not self._populated:
            raise RuntimeError("SDO Structures have not been generated. "
                               "Please use the 'compute' method first")

    # ------------------------------------------------------------------ access
    def extract(self, xt_ch_no: int, pp_ch_no: int) -> SdoMat:
        """sdoMultiMat.extract -> SdoMat for one pair (1-based)."""
        self._check()
        m, u = xt_ch_no - 1, pp_ch_no - 1
        ch = self.sdo_struct[m]
        return SdoMat(
            xt_ch_name=ch.signal_type, pp_ch_name=ch.neuron_names[u], state_mapping=ch.levels,
            sdo=ch.sdos[u], sdo_joint=ch.sdos_joint[u], sdo_bkgrnd=ch.bkgrnd_sdo,
            sdo_bkgrnd_joint=ch.bkgrnd_joint_sdo, shuffles=ch.shuffles[u], stirpd=ch.stirpd[u],
            stats=ch.stats[u], n_events=int(ch.stats[u].get("nEvents", 0)),
            px_properties=self.px_properties, fs=self.fs, sig_pval=self.sig_pval,
            px0_dura_ms=self.px0_dura_ms, px1_dura_ms=self.px1_dura_ms,
            n_states=len(ch.levels) - 1, _channel=ch, _u=u)

    def get_sdos(self, use_xt_channels=1, use_pp_channels=1):
        """sdoMultiMat.getSdos: [nBins x nBins x nPp] stack per xt channel (unwrapped if one)."""
        self._check()
        xs = _idx(use_xt_channels, self.n_xt_channels)
        us = _idx(use_pp_channels, self.n_pp_channels)
        out = [np.stack([self.sdo_struct[m].sdos[u] for u in us], axis=2) for m in xs]
        return out[0] if len(xs) == 1 else out

    def get_norm_sdos(self, use_xt_channels=1, use_pp_channels=1, background=False):
        """sdoMultiMat.getNormSdos (px0-normalized).

        Quirk kept: the background branch indexes sdoStruct by the loop position (m_i),
        not by the requested channel number.
        """
        self._check()
        xs = _idx(use_xt_channels, self.n_xt_channels)
        us = _idx(use_pp_channels, self.n_pp_channels)
        out = []
        for m_i, m in enumerate(xs):
            if background:
                ch = self.sdo_struct[m_i]  # MATLAB: obj.sdoStruct(m_i) (sic)
                out.append(normsdo(ch.bkgrnd_sdo, ch.bkgrnd_joint_sdo)[0])
            else:
                ch = self.sdo_struct[m]
                out.append(np.stack([normsdo(ch.sdos[u], ch.sdos_joint[u])[0] for u in us], axis=2))
        return out[0] if len(xs) == 1 else out

    def find_sig_sdos(self, sig_thresh: int | None = None) -> list[dict]:
        """sdoMultiMat.findSigSdos -> SAT.sdoUtils.findSigSdos (1-based channel numbers)."""
        self._check()
        thr = self.n_sig_values if sig_thresh is None else sig_thresh
        rows = []
        for m, ch in enumerate(self.sdo_struct):
            for u, st in enumerate(ch.stats):
                score = sum(bool(np.any(v)) for v in st["isSig_Unit"].values())
                bkgd = sum(bool(np.any(v)) for v in st["isSig_Bkgd"].values())
                rows.append(dict(xtChannelNo=m + 1, ppChannelNo=u + 1,
                                 xtChannelID=ch.signal_type, ppChannelID=ch.neuron_names[u],
                                 nSpikes=st.get("nEvents", 0),
                                 sigPx0=st["isSig_Unit"]["kld_px0_raw"],
                                 nSigValues=score, nBackgroundSigVals=bkgd))
        self.sig_mat = [r for r in rows if r["nSigValues"] >= thr]
        return self.sig_mat

    # ------------------------------------------------------------------ prediction
    def get_prediction_error(self, xtdc: XtDataCell, ppdc: PpDataCell, xt_ch_no: int = 1,
                             pp_ch_no: int = 1, *, plot: bool = False,
                             test_significance: bool = True, rng=None):
        """sdoMultiMat.getPredictionError (H1-H7) for one pair. Returns a PredictionError
        (call .plot() for the 17 MATLAB figures).

        As in MATLAB, xt_ch_no/pp_ch_no index both the full xtdc/ppdc and this object's
        sdo_struct, so compute() should have used all channels.
        """
        self._check()
        if not xtdc.discretized_data:
            xtdc.discretize()
        pe, _ = get_prediction_error(self.sdo_struct, xtdc.data, ppdc.data, xt_ch_no - 1,
                                     pp_ch_no - 1, rng=_rng(rng),
                                     test_significance=test_significance,
                                     px=self.px_properties)
        if plot:
            pe.plot()
        return pe

    # ------------------------------------------------------------------ plots
    def plot(self, xt_ch_no=1, pp_ch_no=1, filt=True) -> dict:
        """sdoMultiMat.plot -> plotHeader (+ STIRPD) for every requested pair.
        Returns {name: figure}; names are prefixed with the pair when several are plotted."""
        from .plot.header import plot_header
        self._check()
        xs = np.atleast_1d(xt_ch_no)
        us = np.atleast_1d(pp_ch_no)
        figs = {}
        for m in xs:
            for u in us:
                f = plot_header(self.sdo_struct[m - 1], u - 1, self.fs, filt=filt)
                pre = "" if xs.size == us.size == 1 else f"xt{m}_pp{u}_"
                figs.update({pre + k: v for k, v in f.items()})
        return figs

    def plot_stirpd(self, use_xt_channels=1, use_pp_channels=1):
        """sdoMultiMat.plotStirpd: grid of STIRPDs (bone colormap), suptitle 'STA-P(x)'."""
        import math

        import matplotlib.pyplot as plt

        from .plot.stirpd import plot_stirpd
        self._check()
        xs = _idx(use_xt_channels, self.n_xt_channels)
        us = _idx(use_pp_channels, self.n_pp_channels)
        n = len(xs) * len(us)
        ncols = math.ceil(math.sqrt(n))
        nrows = math.ceil(n / ncols)
        fig, axs = plt.subplots(nrows, ncols, figsize=(11 * ncols ** 0.5, 6.5 * nrows ** 0.5),
                                squeeze=False)
        n_px0 = int(round(abs(self.px0_dura_ms * self.fs / 1000)))
        k = 0
        for m in xs:
            ch = self.sdo_struct[m]
            for u in us:
                plot_stirpd(ch.stirpd[u], n_px0, n_spikes=ch.stats[u]["nEvents"],
                            bin_dura_ms=1000 / self.fs,
                            title=f"{ch.neuron_names[u]} → {ch.signal_type}",
                            ax=axs.flat[k], colorbar=True, suptitle=None)
                k += 1
        for ax in list(axs.flat)[n:]:
            ax.set_visible(False)
        fig.suptitle("STA-P(x)")
        return fig

    def plot_matrix(self, use_xt_channels=1, use_pp_channels=1, mat_field="sdos", norm=False):
        """sdoMultiMat.plotMatrix: grid of raw matrices ('sdos', 'sdosJoint', 'drift',
        'bkgrndSDO'), SDO colormap with a dashed diagonal."""
        import math

        import matplotlib.pyplot as plt

        from .plot.colormap import get_sdo_colormap
        self._check()
        xs = _idx(use_xt_channels, self.n_xt_channels)
        us = _idx(use_pp_channels, self.n_pp_channels)
        n = len(xs) * len(us)
        ncols = math.ceil(math.sqrt(n))
        nrows = math.ceil(n / ncols)
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)
        k = 0
        for m in xs:
            ch = self.sdo_struct[m]
            for u in us:
                if mat_field == "sdos":
                    mat = ch.sdos[u]
                elif mat_field == "sdosJoint":
                    mat = ch.sdos_joint[u]
                elif mat_field == "bkgrndSDO":
                    mat = ch.bkgrnd_sdo
                elif mat_field == "drift":
                    mat = split_symmetry(ch.sdos[u])[0]
                else:
                    raise ValueError(mat_field)
                if norm:
                    mat = normsdo(mat, ch.sdos_joint[u])[0]
                ax = axs.flat[k]
                nb = mat.shape[0]
                cmap = "viridis" if mat_field == "sdosJoint" else get_sdo_colormap(mat)
                ax.imshow(mat, origin="lower", cmap=cmap, interpolation="nearest",
                          extent=(0.5, nb + 0.5, 0.5, nb + 0.5))
                ax.plot([1, nb], [1, nb], "--", color="white" if mat_field == "sdosJoint" else "k")
                ax.set_title(f"{ch.neuron_names[u]} → {ch.signal_type}")
                k += 1
        for ax in list(axs.flat)[n:]:
            ax.set_visible(False)
        return fig

    def optimize(self, *a, **k):
        raise NotImplementedError("sdoMultiMat.optimize (SAT.sdoUtils.optimize) is not ported")

    def __repr__(self):
        if not self._populated:
            return "SdoMultiMat(not computed)"
        return (f"SdoMultiMat({self.n_xt_channels} xt x {self.n_pp_channels} pp channels, "
                f"fs={self.fs:g}, px=[{self.px0_dura_ms}, {self.px1_dura_ms}] ms)")
