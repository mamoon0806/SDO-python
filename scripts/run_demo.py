"""Python equivalent of matlab_source/sat-master/sdoAnalysis_demo.m.

Steps (as the MATLAB demo):
  1. load example_xtData / example_ppData
  2. xtDataCell: dataField 'envelope', mapMethod 'log', nBins 20 -> discretize
  3. ppDataCell: shuffle (ISI, 1000)
  4. sdoMultiMat.compute: populateSDOArray3 for all xt x pp pairs, performStats, testStatSig
  5. smm.plot(XT_CH_NO, PP_CH_NO) -> plotHeader figure set + STIRPD
  6. smm.getPredictionError(XT_CH_NO, PP_CH_NO) -> H1-H7 error summary + plot(predictionError) (17 figures)

Usage:
  uv run python scripts/run_demo.py [--xt 6] [--pp 4] [--seed 0] [--lean] [--out plots/demo]
  --fix-shuffle-grouping / --fix-state-wise : NON-FAITHFUL corrected modes (off by default),
           see PORTING_NOTES.md "Optional corrected modes".
  --lean : drop raw 20x20x1000 shuffle stacks after each channel's stats are computed
           (keeps mean/std; MATLAB keeps them all, ~1 GB). The plotted pair keeps its stacks.
"""

from __future__ import annotations

import argparse
import pickle
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdo.compute import populate_sdo_array3
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT, load_pp_data, load_xt_data
from sdo.plot.header import plot_header
from sdo.plot.prediction import plot_prediction_error
from sdo.predict import get_prediction_error
from sdo.shuffle import shuffle_pp
from sdo.state import discretize_xt
from sdo.stats import perform_stats, test_stat_sig


def run(xt_ch_no=6, pp_ch_no=4, seed=0, lean=False, verbose=True,
        fix_shuffle_grouping=False, fix_state_wise=False):
    """Returns (sdo list[SdoChannel], xt, pp). Channel numbers are MATLAB 1-based."""
    rng = np.random.default_rng(seed)
    xt = load_xt_data(DEMO_XT)
    xt.data_field, xt.map_method, xt.n_bins = "envelope", "log", 20
    discretize_xt(xt)
    pp = load_pp_data(DEMO_PP)
    shuffle_pp(pp, rng)  # ppdc.shuffle

    sdo = []
    for m in range(xt.n_channels):
        t0 = time.time()
        ch = populate_sdo_array3(xt, pp, [m], rng=rng, verbose=False,
                                 fix_shuffle_grouping=fix_shuffle_grouping)
        perform_stats(ch)
        test_stat_sig(ch, 0.05, False, fix_state_wise=fix_state_wise)
        if lean:
            for u, sh in enumerate(ch[0].shuffles):
                if not (m == xt_ch_no - 1 and u == pp_ch_no - 1):
                    sh["SDOShuff"] = sh["SDOJointShuff"] = None
        sdo.extend(ch)
        if verbose:
            print(f"Elapsed time is {time.time() - t0:.1f} seconds.\nFinished Ch#{m + 1}/{xt.n_channels}")
    return sdo, xt, pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xt", type=int, default=6)
    ap.add_argument("--pp", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lean", action="store_true")
    ap.add_argument("--fix-shuffle-grouping", action="store_true")
    ap.add_argument("--fix-state-wise", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "plots" / "demo"))
    ap.add_argument("--save", default="", help="optional path to pickle the sdo list")
    a = ap.parse_args()

    sdo, xt, pp = run(a.xt, a.pp, a.seed, a.lean, fix_shuffle_grouping=a.fix_shuffle_grouping,
                       fix_state_wise=a.fix_state_wise)
    if a.save:
        with open(a.save, "wb") as fh:
            pickle.dump(sdo, fh)

    from pathlib import Path

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ch = sdo[a.xt - 1]
    figs = plot_header(ch, a.pp - 1, xt.fs)
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.png", dpi=110)
        plt.close(fig)
    st = ch.stats[a.pp - 1]
    print("\nSignificance (unit vs shuffles):")
    for k, v in st["isSig_Unit"].items():
        print(f"  {k:24s} {int(np.sum(v))}")
    print(f"Saved {len(figs)} figures to {out}")

    # __ Internal prediction error by matrix hypotheses (H1-H7)
    pe, _ = get_prediction_error(sdo, xt, pp, a.xt - 1, a.pp - 1,
                                 rng=np.random.default_rng(a.seed + 1))
    print("\nPrediction error (mean per spike):")
    print(f"  {'H':10s} {'L0':>7s} {'L1':>7s} {'KLD':>7s} {'logLik':>8s}")
    for e in pe.error_struct:
        print(f"  {e['fieldname']:10s} {e['L0_running'].mean():7.3f} {e['L1_running'].mean():7.3f}"
              f" {e['KLD'].mean():7.3f} {e['logLikelihood'].mean():8.4f}")
    pred_figs = plot_prediction_error(pe, rng=np.random.default_rng(a.seed + 2))
    for name, fig in pred_figs.items():
        fig.savefig(out / f"{name}.png", dpi=110)
        plt.close(fig)
    print(f"Saved {len(pred_figs)} prediction-error figures to {out}")
    print("COMPLETE!")


if __name__ == "__main__":
    main()
