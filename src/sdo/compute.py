"""SDO estimation.

Ports of:
  - +SAT/+compute/sdo3.m                    ('original' SDO estimator)
  - +SAT/+compute/populateSDOArray3.m       ('original' method: STIRPD, spike-triggered,
                                             background and shuffled SDOs)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .io import PpData, XtData
from .px import get_trialwise_pxt_pair
from .matlab import matlab_round
from .stirpd import stirpd_pair


def sdo3(px0: np.ndarray, px1: np.ndarray, rescale: bool = True):
    """Port of +SAT/+compute/sdo3.m (obswise = 0).

    px0, px1: [N_STATES x N_XT] or [N_STATES x N_XT x N_BLOCKS] (per-page).
    M = px1 @ px0.T  (sum over events of outer products; rows = post state x1,
    columns = pre state x0);  L = M - diag(sum(M, 1)).
    rescale=True divides by N_XT (populateSDOArray3 calls with rescale=false).
    Returns (L, M).
    """
    px0 = np.asarray(px0, dtype=float)
    px1 = np.asarray(px1, dtype=float)
    n_xt = px0.shape[1]
    if px0.ndim == 3 and px0.shape[2] > 1:
        # pagemtimes(px1, permute(px0,[2,1,3]))
        m = np.einsum("ikb,jkb->ijb", px1, px0)
        col = m.sum(axis=0)  # [N_STATES x N_BLOCKS]
        n = m.shape[0]
        lmat = m.copy()
        lmat[np.arange(n), np.arange(n), :] -= col
    else:
        if px0.ndim == 3:
            px0, px1 = px0[:, :, 0], px1[:, :, 0]
        m = px1 @ px0.T
        lmat = m - np.diag(m.sum(axis=0))
    if rescale:
        lmat = lmat / n_xt
        m = m / n_xt
    return lmat, m


MAX_BACKGROUND_DRAWS = 10000  # populateSDOArray3.m default (vars.maxBackgroundDraws)


def all_points_px(
    xt: XtData,
    xt_ch: int,
    px_npoints: int | None = None,
    px_filter=(1, 1),
    px_shift: int = 1,
    px_delay: int = 0,
):
    """'All points' distributions for one xt channel (0-based), every trial.

    populateSDOArray3.m: getTrialwisePxt(xtData, [], useTrials, m, ...) -> pxt0Cell/pxt1Cell.
    Column k of trial tr is the px0/px1 for an event at sample k+1 (1-based). Used for the
    background SDO and (milestone 5) for looking up shuffled-spike distributions.
    Returns (px0_all, px1_all): lists over trials of [nBins x nSamples].
    """
    if px_npoints is None:
        px_npoints = int(round(10 * xt.fs / 1000))
    px0, px1, _, _ = get_trialwise_pxt_pair(
        xt, None, xt_ch, None,
        px_npoints=(px_npoints, px_npoints), px_filter=px_filter,
        px_shift=px_shift, px_delay=px_delay,
    )
    return px0, px1


def background_sdo(
    px0_all: list,
    px1_all: list,
    max_draws: float = MAX_BACKGROUND_DRAWS,
    rng: np.random.Generator | None = None,
):
    """Background block of populateSDOArray3.m ('original' method).

    Per trial: if nSamples > max_draws, draw ``randi(nSamples, [1, max_draws])``
    (uniform, WITH replacement); otherwise use every sample. sdo3 (rescale=false)
    per trial, summed, divided by the total number of draws.
    ``max_draws=np.inf`` gives the deterministic all-samples background.
    Returns (bkgrndSDO, bkgrndJointSDO).
    """
    if rng is None:
        rng = np.random.default_rng()
    n_bins = px0_all[0].shape[0]
    delta = np.zeros((n_bins, n_bins))
    joint = np.zeros((n_bins, n_bins))
    n_total = 0
    for p0, p1 in zip(px0_all, px1_all):
        n_len = p1.shape[1]
        if n_len > max_draws:
            idx = rng.integers(0, n_len, size=int(max_draws))  # randi(n_len) - 1
            n_len = int(max_draws)
            l_tr, m_tr = sdo3(p0[:, idx], p1[:, idx], rescale=False)
        else:
            l_tr, m_tr = sdo3(p0, p1, rescale=False)
        n_total += n_len
        delta += l_tr
        joint += m_tr
    return delta / n_total, joint / n_total


@dataclass
class SdoPair:
    """Spike-triggered results for one xt channel x one pp unit (sdoStruct(m) fields)."""

    sdos: np.ndarray  # differential SDO  [nBins x nBins]
    sdos_joint: np.ndarray  # joint SDO        [nBins x nBins]
    stirpd: np.ndarray  # [nBins x (n_px0 + n_px1)]
    n_events: int
    levels: np.ndarray
    px0: list  # per-trial observed px0 (smoothed)
    px1: list


def observed_sdo_pair(
    xt: XtData,
    pp: PpData,
    xt_ch: int,
    pp_ch: int,
    px_npoints: int | None = None,
    px_filter=(1, 1),
    px_shift: int = 1,
    px_delay: int = 0,
) -> SdoPair:
    """Spike-triggered part of populateSDOArray3.m for one (xt_ch, pp_ch), 0-based.

    Defaults mirror sdoMultiMat.compute -> populateSDOArray3:
      px0nPoints = px1nPoints = px1DuraMs * fs / 1000 (= 20 at 2 kHz, 10 ms),
      pxFilter = [1,1] (populateSDOArray3 default; not overridden by sdoMultiMat),
      pxShift = 1, pxDelay = 0, method 'original' (sdo3, rescale=false).
    Per-trial sdo3 results are summed and divided by the total number of spikes.
    """
    if px_npoints is None:
        px_npoints = int(round(10 * xt.fs / 1000))
    n_bins = xt.n_bins

    px0, px1, _, _ = get_trialwise_pxt_pair(
        xt, pp, xt_ch, pp_ch,
        px_npoints=(px_npoints, px_npoints), px_filter=px_filter,
        px_shift=px_shift, px_delay=px_delay,
    )

    n_tr_ev = pp.n_trial_events[pp_ch]
    unit_delta = np.zeros((n_bins, n_bins))
    unit_joint = np.zeros((n_bins, n_bins))
    for tr in range(xt.n_trials):
        if n_tr_ev[tr] < 1:
            continue
        l_tr, m_tr = sdo3(px0[tr], px1[tr], rescale=False)
        unit_delta += l_tr
        unit_joint += m_tr
    n_total = int(n_tr_ev.sum())
    if n_total == 0:
        n_total = 1  # populateSDOArray3: avoid divide by 0

    stirpd, _, _ = stirpd_pair(
        xt, pp, xt_ch, pp_ch, n_px0=px_npoints, n_px1=px_npoints,
        px_shift=px_shift, px_delay=px_delay,
    )
    return SdoPair(
        sdos=unit_delta / n_total,
        sdos_joint=unit_joint / n_total,
        stirpd=stirpd,
        n_events=n_total,
        levels=xt.trials[0][xt_ch].signal_levels,
        px0=px0,
        px1=px1,
    )


# --------------------------------------------------------------------------- #
# Shuffled SDOs
# --------------------------------------------------------------------------- #
def shuffle_sdo_pair(px0_all: list, px1_all: list, pp: PpData, pp_ch: int, fs: float,
                     fix_shuffle_grouping: bool = False):
    """Shuffle block of populateSDOArray3.m for one xt channel / pp unit (0-based).

    For each trial with spikes:
      shuffRaster = round(shuffle * fs)             [nShuff x nSpk]  (getRasterIndices)
      flat = reshape(shuffRaster, 1, nSpk*nShuff)   column-major -> shuffle index varies fastest
      flat(flat == 0) = 1
      px = pxtAll(:, flat); reshape(px, nBins, nSpk, nShuff)   column-major
      sdo3 per page (rescale=false), summed over trials.
    NOTE (faithful quirk): the two column-major reshapes do NOT line up, so "page" p
    gathers a contiguous block of nSpk entries of ``flat`` -- i.e. a mix of
    (shuffle, spike) pairs -- rather than all spikes of shuffle p. Each page is
    still a sum of nSpk random spike-time draws.
    fix_shuffle_grouping=True (NON-FAITHFUL, off by default; see PORTING_NOTES.md) flattens
    the raster row-major instead, so page p holds exactly the nSpk spikes of shuffled train p.
    Returns (SDOShuff, SDOJointShuff) [nBins x nBins x nShuff], divided by total spikes.
    """
    n_bins = px0_all[0].shape[0]
    n_tr_ev = pp.n_trial_events[pp_ch]
    n_shuff = None
    delta = joint = None
    for tr, (p0, p1) in enumerate(zip(px0_all, px1_all)):
        n_spk = int(n_tr_ev[tr])
        if n_spk < 1:
            continue
        sh = pp.trials[tr][pp_ch].shuffle
        if sh is None:
            raise RuntimeError("PpData not shuffled (sdo.shuffle.shuffle_pp)")
        n_shuff = sh.shape[0]
        if delta is None:
            delta = np.zeros((n_bins, n_bins, n_shuff))
            joint = np.zeros((n_bins, n_bins, n_shuff))
        raster = matlab_round(sh * fs)  # ppDataCell.getRasterIndices: round(ts*SAMPLE_HZ)
        # MATLAB: reshape(shuffRaster, 1, nSpk*nShuff) (column-major). The corrected mode
        # uses spike-index-fastest order so it lines up with the [nBins x nSpk x nShuff] reshape.
        flat = raster.reshape(-1, order="C" if fix_shuffle_grouping else "F").astype(np.int64)
        flat[flat == 0] = 1
        if flat.max() > p0.shape[1] or flat.min() < 1:
            raise IndexError("shuffled spike index outside the trial (MATLAB would error)")
        s0 = p0[:, flat - 1].reshape(n_bins, n_spk, n_shuff, order="F")
        s1 = p1[:, flat - 1].reshape(n_bins, n_spk, n_shuff, order="F")
        l_tr, m_tr = sdo3(s0, s1, rescale=False)
        if l_tr.ndim == 2:  # nShuff == 1
            l_tr, m_tr = l_tr[:, :, None], m_tr[:, :, None]
        delta += l_tr
        joint += m_tr
    n_total = int(n_tr_ev.sum()) or 1
    if delta is None:  # no spikes at all
        n_shuff = pp.n_shuffles
        delta = np.zeros((n_bins, n_bins, n_shuff))
        joint = np.zeros((n_bins, n_bins, n_shuff))
    return delta / n_total, joint / n_total


# --------------------------------------------------------------------------- #
# Full populateSDOArray3 ('original')
# --------------------------------------------------------------------------- #
@dataclass
class SdoChannel:
    """One element of the MATLAB ``sdo`` struct array (one xt channel).

    MATLAB field -> attribute: signalType -> signal_type, neuronNames -> neuron_names,
    levels, unit, sdos{u} -> sdos[u], sdosJoint{u} -> sdos_joint[u],
    bkgrndSDO -> bkgrnd_sdo, bkgrndJointSDO -> bkgrnd_joint_sdo,
    shuffles{u} -> shuffles[u] (dict: SDOShuff, SDOJointShuff, SDOShuff_mean, SDOShuff_std,
    SDOJointShuff_mean, SDOJointShuff_std), stirpd{u} -> stirpd[u], stats{u} -> stats[u] (dict).
    """

    signal_type: str
    neuron_names: list
    levels: np.ndarray
    sdos: list = field(default_factory=list)
    sdos_joint: list = field(default_factory=list)
    bkgrnd_sdo: np.ndarray | None = None
    bkgrnd_joint_sdo: np.ndarray | None = None
    shuffles: list = field(default_factory=list)
    stirpd: list = field(default_factory=list)
    stats: list = field(default_factory=list)
    unit: str = "%"
    params: dict = field(default_factory=dict)


def populate_sdo_array3(
    xt: XtData,
    pp: PpData,
    xt_channels=None,
    pp_channels=None,
    px_npoints: int | None = None,
    px_filter=(1, 1),
    px_shift: int = 1,
    px_delay: int = 0,
    max_background_draws: float = MAX_BACKGROUND_DRAWS,
    rng: np.random.Generator | None = None,
    keep_shuffles: bool = True,
    verbose: bool = True,
    fix_shuffle_grouping: bool = False,
) -> list[SdoChannel]:
    """Port of +SAT/+compute/populateSDOArray3.m (method 'original', no condenseShuffles).

    ``pp`` must already be shuffled (sdo.shuffle.shuffle_pp) -- as in the demo
    (ppdc.shuffle before smm.compute). Channels are 0-based; default all.
    Order of random draws: background subsample per xt channel per trial (shuffles
    are pre-drawn by shuffle_pp).
    keep_shuffles=False drops the raw SDOShuff stacks after computing mean/std
    (MATLAB keeps them; ~3 MB per pair).
    fix_shuffle_grouping: NON-FAITHFUL corrected mode, off by default (see shuffle_sdo_pair).
    """
    if rng is None:
        rng = np.random.default_rng()
    if px_npoints is None:
        px_npoints = int(round(10 * xt.fs / 1000))
    xt_channels = range(xt.n_channels) if xt_channels is None else list(xt_channels)
    pp_channels = range(pp.n_channels) if pp_channels is None else list(pp_channels)
    if not pp.shuffled:
        shuffle_pp_needed = "PpData has no shuffles; call sdo.shuffle.shuffle_pp first"
        raise RuntimeError(shuffle_pp_needed)

    out: list[SdoChannel] = []
    for m in xt_channels:
        ch = SdoChannel(
            signal_type=xt.sensor[m],
            neuron_names=[pp.sensor[u] for u in pp_channels],
            levels=xt.trials[0][m].signal_levels,
        )
        p0_all, p1_all = all_points_px(xt, m, px_npoints, px_filter, px_shift, px_delay)
        ch.bkgrnd_sdo, ch.bkgrnd_joint_sdo = background_sdo(
            p0_all, p1_all, max_draws=max_background_draws, rng=rng
        )
        for u in pp_channels:
            obs = observed_sdo_pair(xt, pp, m, u, px_npoints, px_filter, px_shift, px_delay)
            ch.sdos.append(obs.sdos)
            ch.sdos_joint.append(obs.sdos_joint)
            ch.stirpd.append(obs.stirpd)
            d_sh, j_sh = shuffle_sdo_pair(p0_all, p1_all, pp, u, xt.fs,
                                            fix_shuffle_grouping=fix_shuffle_grouping)
            sh = {
                "SDOShuff_mean": d_sh.mean(axis=2),
                "SDOShuff_std": d_sh.std(axis=2, ddof=0),
                "SDOJointShuff_mean": j_sh.mean(axis=2),
                "SDOJointShuff_std": j_sh.std(axis=2, ddof=0),
                "SDOShuff": d_sh if keep_shuffles else None,
                "SDOJointShuff": j_sh if keep_shuffles else None,
            }
            ch.shuffles.append(sh)
            ch.stats.append({"nEvents": obs.n_events})
        out.append(ch)
        if verbose:
            print(f"Finished Ch#{len(out)}/{len(xt_channels)} ({ch.signal_type})")
    return out
