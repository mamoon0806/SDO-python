"""Spike-time shuffling for null-hypothesis SDOs.

Ports of:
  - utils/shuffleSpikesInsideRange.m   (ISI shuffle)
  - ppDataCell.shuffle                  ('isi' method; 'cif' not ported)
"""

from __future__ import annotations

import numpy as np

from .io import PpData


def shuffle_spikes_inside_range(
    time_stamps: np.ndarray,
    t_start: float,
    t_stop: float,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Port of utils/shuffleSpikesInsideRange.m. Returns [n_draws x nSpikes].

    Each draw randomly permutes the inter-spike intervals and cumulatively sums
    them from a random start in [t_start, t_start + Interval], where
    Interval = t_stop - t_start - sum(ISIs). With t_start/t_stop = first/last spike
    (as ppDataCell.shuffle calls it), Interval ~ 0, so every shuffled train keeps
    the first spike fixed and only the ISI order changes.
    """
    ts = np.asarray(time_stamps, dtype=float).ravel()
    ts = ts[(ts <= t_stop) & (ts >= t_start)]
    del_t = np.diff(ts)
    # [~, indx] = sort(rand(N_DRAWS, length(delT)), 2): a random permutation per row
    indx = np.argsort(rng.random((n_draws, del_t.size)), axis=1, kind="stable")
    interval = t_stop - t_start - del_t.sum()
    init_point = np.floor(rng.random(n_draws) * interval) + t_start
    init_point[init_point < t_start] = t_start
    return np.cumsum(np.hstack([init_point[:, None], del_t[indx]]), axis=1)


def shuffle_pp(
    pp: PpData,
    rng: np.random.Generator | None = None,
    n_shuffles: int | None = None,
    use_channels=None,
) -> PpData:
    """Port of ppDataCell.shuffle ('isi'). Writes PpChannel.shuffle in place.

    Units with > 1 spike in a trial: shuffleSpikesInsideRange(ts, ts(1), ts(end), N).
    Otherwise: repmat(ts, N, 1) (i.e. N copies of the single spike, or N x 0 if none).
    """
    if rng is None:
        rng = np.random.default_rng()
    n_shuffles = pp.n_shuffles if n_shuffles is None else n_shuffles
    if pp.shuff_method.lower() != "isi":
        raise NotImplementedError("Only the 'isi' shuffle method is ported")
    chans = range(pp.n_channels) if use_channels is None else use_channels
    for ch in chans:
        for tr in range(pp.n_trials):
            unit = pp.trials[tr][ch]
            ts = unit.times
            if unit.n_events > 1:
                unit.shuffle = shuffle_spikes_inside_range(ts, ts[0], ts[-1], n_shuffles, rng)
            else:
                unit.shuffle = np.tile(ts.reshape(1, -1), (n_shuffles, 1))
    return pp
