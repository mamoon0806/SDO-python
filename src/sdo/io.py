"""Loading of xtData / ppData MATLAB data holders.

Port of the data-reading parts of:
  - xtDataCell.m  (import, setChannelRange)
  - ppDataCell.m  (import)
Data layout follows SDOAnalysisToolkitSOP.pdf pp. 23-26:
  xtData / ppData are {2 x nTrials} cells; row 1 holds a 1 x nChannels struct
  array per trial, row 2 holds per-trial metadata.

Indexing: trials and channels are 0-based here. MATLAB channel numbers
(1-based, as used in sdoAnalysis_demo.m) must be converted by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio


# --------------------------------------------------------------------------- #
# Containers
# --------------------------------------------------------------------------- #
@dataclass
class XtChannel:
    """One time-series channel in one trial (a single xtData{1,tr}(ch) struct)."""

    sensor: str
    fs: float
    envelope: np.ndarray  # 1-D float64
    times: np.ndarray  # 1-D float64
    extra: dict[str, Any] = field(default_factory=dict)  # raw, offset, ... (unused by demo)
    # Populated by sdo.state.discretize_xt (xtDataCell.discretize):
    state_signal: np.ndarray | None = None  # 1-based state per sample (float, NaN if unmapped)
    signal_levels: np.ndarray | None = None  # [nBins+1] edges


@dataclass
class PpChannel:
    """One point-process unit in one trial (a single ppData{1,tr}(u) struct)."""

    sensor: str
    fs: float
    times: np.ndarray  # 1-D float64, spike times in seconds
    n_events: int
    extra: dict[str, Any] = field(default_factory=dict)  # envelope/waveforms etc.
    # Populated by sdo.shuffle.shuffle_pp (ppDataCell.shuffle): [nShuffles x nEvents] spike times
    shuffle: np.ndarray | None = None


@dataclass
class XtData:
    """Equivalent of an imported xtDataCell (data + derived properties)."""

    trials: list[list[XtChannel]]  # trials[tr][ch]
    metadata: list[Any]
    data_field: str = "envelope"
    # xtDataCell state-mapping properties (defaults as in xtDataCell.m)
    map_method: str = "log"
    max_mode: str = "xTrialxSeg"
    n_bins: int = 20
    # set by subsample(): MATLAB's dataCellSuperClass.subsample keeps the parent's trTimeLen
    tr_time_len_fixed: np.ndarray | None = None

    @property
    def discretized(self) -> bool:
        """xtDataCell.discretizedData: stateSignal of trial 1, channel 1 is non-empty."""
        s = self.trials[0][0].state_signal
        return s is not None and s.size > 0

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    @property
    def n_channels(self) -> int:
        return len(self.trials[0])

    @property
    def sensor(self) -> list[str]:
        return [c.sensor for c in self.trials[0]]

    @property
    def fs(self) -> float:
        # xtDataCell.import: obj.fs = dataHolder{1,1}.fs  (first channel, first trial)
        return self.trials[0][0].fs

    @property
    def tr_time_len(self) -> np.ndarray:
        """xtDataCell.import: trTimeLen(tr) = dataHolder{1,tr}(1).times(end), 0 if empty."""
        if self.tr_time_len_fixed is not None:
            return self.tr_time_len_fixed
        out = np.zeros(self.n_trials)
        for tr, chans in enumerate(self.trials):
            t = chans[0].times
            out[tr] = t[-1] if t.size else 0.0
        return out

    def channel_range(self) -> tuple[np.ndarray, np.ndarray]:
        """Port of xtDataCell.setChannelRange.

        Returns (channelAmpMax, channelAmpMin), each [nChannels x nTrials],
        computed on ``self.data_field``.
        """
        mx = np.zeros((self.n_channels, self.n_trials))
        mn = np.zeros((self.n_channels, self.n_trials))
        for tr, chans in enumerate(self.trials):
            for ch, c in enumerate(chans):
                x = _get_field(c, self.data_field)
                mx[ch, tr] = np.max(x)
                mn[ch, tr] = np.min(x)
        return mx, mn


@dataclass
class PpData:
    """Equivalent of an imported ppDataCell."""

    trials: list[list[PpChannel]]  # trials[tr][unit]
    metadata: list[Any]
    data_field: str = "times"
    # ppDataCell shuffle properties (defaults as in ppDataCell.m)
    n_shuffles: int = 1000
    shuff_method: str = "isi"
    # set by subsample(): MATLAB's ppDataCell.subsample keeps the parent's trTimeLen
    tr_time_len_fixed: np.ndarray | None = None

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    @property
    def n_channels(self) -> int:
        return len(self.trials[0])

    @property
    def sensor(self) -> list[str]:
        return [u.sensor for u in self.trials[0]]

    @property
    def shuffled(self) -> bool:
        """ppDataCell.shuffledSpikes (approximately): any unit/trial has a shuffle array."""
        return any(un.shuffle is not None for units in self.trials for un in units)

    @property
    def fs(self) -> float:
        return self.trials[0][0].fs

    @property
    def n_trial_events(self) -> np.ndarray:
        """ppDataCell.nTrialEvents: [nChannels x nTrials] of nEvents."""
        out = np.zeros((self.n_channels, self.n_trials), dtype=int)
        for tr, units in enumerate(self.trials):
            for u, unit in enumerate(units):
                out[u, tr] = unit.n_events
        return out

    @property
    def tr_time_len(self) -> np.ndarray:
        """ppDataCell.import: trTimeLen(tr) = max spike time over all units (0 if none)."""
        if self.tr_time_len_fixed is not None:
            return self.tr_time_len_fixed
        out = np.zeros(self.n_trials)
        for tr, units in enumerate(self.trials):
            for unit in units:
                if unit.times.size and unit.times.max() > out[tr]:
                    out[tr] = unit.times.max()
        return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_first_variable(path: str | Path) -> np.ndarray:
    """Load the first variable of a .mat file (sdoAnalysis_demo.m: xtData0.(xtfield{1}))."""
    path = Path(path)
    try:
        d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as e:  # v7.3 / HDF5
        raise NotImplementedError(
            f"{path} is a v7.3 (HDF5) MAT-file; re-save with -v7 or add an h5py reader."
        ) from e
    keys = [k for k in d if not k.startswith("__")]
    if not keys:
        raise ValueError(f"No variables in {path}")
    cell = d[keys[0]]
    if cell.ndim == 1:  # a 1 x nTrials cell squeezed to 1-D: no metadata row
        cell = cell.reshape(1, -1)
    return cell


def _as_struct_list(x: Any) -> list[Any]:
    """A struct array squeezed by scipy may be a single mat_struct; normalize to list."""
    if isinstance(x, np.ndarray):
        return list(x.ravel())
    return [x]


def _as_1d(x: Any) -> np.ndarray:
    """Field values: squeeze_me turns 1-element vectors into scalars; undo that."""
    return np.atleast_1d(np.asarray(x, dtype=float)).ravel()


def _get_field(obj: Any, name: str) -> np.ndarray:
    if hasattr(obj, name):
        return getattr(obj, name)
    return obj.extra[name]


def load_xt_data(path: str | Path, data_field: str = "envelope") -> XtData:
    """Port of xtDataCell.import (data-holder reading part)."""
    cell = _load_first_variable(path)
    n_trials = cell.shape[1]
    trials: list[list[XtChannel]] = []
    for tr in range(n_trials):
        chans = []
        for s in _as_struct_list(cell[0, tr]):
            fields = set(s._fieldnames)
            # xtDataCell.import: try 'sensor', fall back to 'electrode'
            name = s.sensor if "sensor" in fields else s.electrode
            extra = {
                f: getattr(s, f)
                for f in fields - {"sensor", "electrode", "fs", "envelope", "times"}
            }
            chans.append(
                XtChannel(
                    sensor=str(name),
                    fs=float(s.fs),
                    envelope=_as_1d(s.envelope),
                    times=_as_1d(s.times),
                    extra=extra,
                )
            )
        trials.append(chans)
    metadata = list(cell[1, :]) if cell.shape[0] > 1 else [None] * n_trials
    return XtData(trials=trials, metadata=metadata, data_field=data_field)


def load_pp_data(path: str | Path) -> PpData:
    """Port of ppDataCell.import.

    Field fallbacks follow ppDataCell.m: 'sensor'|'electrode', 'times'|'time',
    'nEvents'|'counts'.
    """
    cell = _load_first_variable(path)
    n_trials = cell.shape[1]
    trials: list[list[PpChannel]] = []
    for tr in range(n_trials):
        units = []
        for s in _as_struct_list(cell[0, tr]):
            fields = set(s._fieldnames)
            name = s.sensor if "sensor" in fields else s.electrode
            if "times" in fields:
                times = s.times
                n_events = s.nEvents
            else:
                times = s.time
                n_events = s.counts
            extra = {
                f: getattr(s, f)
                for f in fields
                - {"sensor", "electrode", "fs", "times", "time", "nEvents", "counts"}
            }
            units.append(
                PpChannel(
                    sensor=str(name),
                    fs=float(s.fs),
                    times=_as_1d(times) if np.size(times) else np.zeros(0),
                    n_events=int(n_events),
                    extra=extra,
                )
            )
        trials.append(units)
    metadata = list(cell[1, :]) if cell.shape[0] > 1 else [None] * n_trials
    return PpData(trials=trials, metadata=metadata)


# Paths of the bundled demo data
REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "matlab_source" / "sat-master" / "demoData"
DEMO_XT = DEMO_DIR / "example_xtData.mat"
DEMO_PP = DEMO_DIR / "example_ppData.mat"
