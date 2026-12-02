"""sdoAnalysis_demo.m, line by line, with the MATLAB-style classes (sdo.classes).

Usage:  uv run python scripts/sdo_analysis_demo.py [--out plots/demo_classes] [--seed 0]

Same results as scripts/run_demo.py with the same seed (it draws random numbers in the same
order). Channel numbers are MATLAB 1-based, as in the .m file.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdo.classes import PpDataCell, SdoMultiMat, XtDataCell
from sdo.io import DEMO_PP, DEMO_XT, REPO_ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO_ROOT / "plots" / "demo_classes"))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

XT_CH_NO = 6
PP_CH_NO = 4

# __ Import and state-map the time series (xtDataCell)
xtdc = XtDataCell()
xtdc.import_(DEMO_XT)
xtdc.data_field = "envelope"
xtdc.map_method = "log"
xtdc.n_bins = 20
xtdc.discretize()

# __ Import and shuffle the spike trains (ppDataCell)
ppdc = PpDataCell()
ppdc.import_(DEMO_PP)
ppdc.shuffle(rng=rng)

# __ Compute SDOs for every xt x pp pair (sdoMultiMat)
smm = SdoMultiMat()
smm.compute(xtdc, ppdc, rng=rng, lean=True, keep_pairs={(XT_CH_NO, PP_CH_NO)})

# __ Plot one pair, its STIRPD, and the H1-H7 prediction error
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
figs = smm.plot(XT_CH_NO, PP_CH_NO)
figs["10_plotStirpd"] = smm.plot_stirpd(XT_CH_NO, PP_CH_NO)
prediction_error = smm.get_prediction_error(xtdc, ppdc, XT_CH_NO, PP_CH_NO,
                                            rng=np.random.default_rng(a.seed + 1))
figs.update(prediction_error.plot(rng=np.random.default_rng(a.seed + 2)))
for name, f in figs.items():
    f.savefig(out / f"{name}.png", dpi=110)
    plt.close(f)
print(smm)
print(f"Saved {len(figs)} figures to {out}")
print("COMPLETE!")
