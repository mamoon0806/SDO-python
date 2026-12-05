# SDO-python

A Python port of the MATLAB **[SDO Analysis Toolkit](https://github.com/GiszterLab/SdoAnalysisToolkit)**
(Giszter Lab, Drexel University College of Medicine). It computes **stochastic dynamic operators (SDOs)**, which
describe how a spike from a neuron (a point process) changes the distribution of states of a continuous signal
such as an EMG envelope. It also includes the toolkit's statistics, figures and H1–H7 prediction-error analysis.

This is a **faithful port**. It reproduces what the MATLAB code does, including its quirks, and was checked
against outputs exported from MATLAB. The demo (`sdoAnalysis_demo.m`) runs from start to finish in Python and
gives the same SDOs, statistics and figures.

**New to SDOs?** [`docs/SDO_EXPLAINED.md`](docs/SDO_EXPLAINED.md) walks through the pipeline step by step:
what happens to the data, the maths behind each step, and why the analysis conditions on the pre-spike state.

## Install

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mamoon0806/SDO-python.git
cd SDO-python
uv sync

# The example data ships with the MATLAB toolkit (not committed here):
git clone https://github.com/GiszterLab/SdoAnalysisToolkit.git matlab_source
```

The demo scripts load the example data from `matlab_source/sat-master/demoData/`. Your own data can be loaded
from any path.

## Quick start: the MATLAB demo, in Python

```bash
uv run python scripts/sdo_analysis_demo.py   # class-based, mirrors sdoAnalysis_demo.m line by line
uv run python scripts/run_demo.py --lean     # same pipeline with the plain functions; prints a summary
```

Both scripts compute the SDOs for all 11 × 13 channel pairs, which takes about 3 minutes. They then write the
figures for the demo pair (xt channel 6 × unit 4) to `plots/`: the `plotHeader` set, the STIRPD, and the 17
prediction-error figures.

## Usage

The classes in `sdo.classes` mirror the MATLAB objects, so a MATLAB script can be translated line by line.
**Channel numbers are 1-based, as in MATLAB.**

| MATLAB | Python |
|---|---|
| `xtdc = xtDataCell(); xtdc.import(xtData);` | `xtdc = XtDataCell(); xtdc.import_(path_or_XtData)` |
| `xtdc.dataField = 'envelope'; xtdc.mapMethod = 'log'; xtdc.nBins = 20;` | `xtdc.data_field = "envelope"; xtdc.map_method = "log"; xtdc.n_bins = 20` |
| `xtdc = xtdc.discretize();` | `xtdc.discretize()` |
| `ppdc = ppDataCell(); ppdc.import(ppData); ppdc.shuffle;` | `ppdc = PpDataCell(); ppdc.import_(path); ppdc.shuffle(rng=rng)` |
| `smm = sdoMultiMat(); smm.compute(xtdc, ppdc);` | `smm = SdoMultiMat(); smm.compute(xtdc, ppdc, rng=rng)` |
| `smm.plot(6, 4); smm.plotStirpd(6, 4);` | `figs = smm.plot(6, 4); fig = smm.plot_stirpd(6, 4)` |
| `sdo = smm.extract(6, 4);` | `sdo = smm.extract(6, 4)` → `sdo.sdo`, `sdo.sdo_joint`, `sdo.stats`, … |
| `pe = smm.getPredictionError(xtdc, ppdc, 6, 4); plot(pe)` | `pe = smm.get_prediction_error(xtdc, ppdc, 6, 4); pe.plot()` |

```python
import numpy as np
from sdo.classes import XtDataCell, PpDataCell, SdoMultiMat

rng = np.random.default_rng(0)

xtdc = XtDataCell().import_("my_xtData.mat")
xtdc.data_field, xtdc.map_method, xtdc.n_bins = "envelope", "log", 20
xtdc.discretize()

ppdc = PpDataCell().import_("my_ppData.mat")
ppdc.shuffle(rng=rng)                       # 1000 ISI shuffles per unit

smm = SdoMultiMat().compute(xtdc, ppdc, rng=rng)
sdo = smm.extract(6, 4)                     # one xt-channel x unit pair
print(sdo.sdo.shape, sdo.stats["isSig_Unit"].keys())

figs = smm.plot(6, 4)                       # {name: matplotlib Figure}
pe = smm.get_prediction_error(xtdc, ppdc, 6, 4)
pe_figs = pe.plot()
```

Other `SdoMultiMat` methods: `get_sdos`, `get_norm_sdos`, `find_sig_sdos` and `plot_matrix`. `compute` also accepts
`use_xt_channels`, `use_pp_channels` and `use_trials` (1-based), and `lean=True`. `lean=True` drops the raw shuffle
stacks after each channel's statistics are computed (about 1 GB for the demo); use `keep_pairs={(6, 4)}` to keep
them for pairs you want to plot.

Underneath the classes is a functional API with **0-based** indices, one function per MATLAB function. Each
docstring names the `.m` file it ports.

| Module | Contents (MATLAB origin) |
|---|---|
| `sdo.io` | `load_xt_data`, `load_pp_data` → `XtData` / `PpData` |
| `sdo.state` | `getXtSignalLevels`, `xtDataCell.discretize` |
| `sdo.px` | `getPxtFromXt`, `get_pxt_core`, `getTrialwisePxt`, `ffxt`, `normpdfcol2unity` |
| `sdo.shuffle` | `shuffleSpikesInsideRange`, `ppDataCell.shuffle` |
| `sdo.stirpd` | `getPerieventIndices`, `getStirpd` |
| `sdo.compute` | `sdo3`, `populateSDOArray3` → `list[SdoChannel]` |
| `sdo.stats` | `performStats`, `testStatSig` |
| `sdo.sdo_utils` | `normsdo`, `ffdiag`, `splitSymmetry`, `conformsdo`, … |
| `sdo.predict` | `pxtDataCell`, `getPredictionMatrices` (H1–H7), `calcPredictionError`, `testSig2` |
| `sdo.plot.*` | `plotHeader` figure set, STIRPD, `plotErrorStruct` (prediction figures), SDO colormap |

### Data format

The loaders take the toolkit's `.mat` cell arrays (SOP pp. 23–26):
- **xtData** `{2 × nTrials}`: row 1 holds a struct array per trial, one element per channel, with `sensor`,
  `envelope`, `fs` and `times`.
- **ppData** `{2 × nTrials}`: row 1 holds one element per unit, with `sensor`, `times` (spike times in
  seconds) and `nEvents`.

The output `SdoChannel` (one per xt channel) mirrors MATLAB's `sdo` struct:
- `sdos[u]` and `sdos_joint[u]`, with rows = post-spike state and columns = pre-spike state;
- `bkgrnd_sdo`;
- `shuffles[u]`;
- `stirpd[u]`;
- `stats[u]`.

## Fidelity and verification

- **Matched exactly against MATLAB:** the deterministic parts (state levels, state signal, px, observed SDOs,
  STIRPD, full-sample background, statistics on MATLAB's own shuffles, and every H1–H7 prediction intermediate).
  Tolerances are 1e-10 or tighter.
- **Matched statistically:** the random parts (ISI shuffles, background subsample, bootstraps) use numpy's RNG,
  so they agree in distribution rather than bit for bit.
- **Figures:** checked visually against the MATLAB figures in `reference/matlab_figs*/`.
- **Tests:** `uv run pytest`. The golden tests skip when the MATLAB exports (`reference/*.mat`, not committed)
  are missing. Regenerate those with `scripts/export_matlab_reference.m` and `scripts/export_matlab_prediction.m`
  in MATLAB.

MATLAB quirks are reproduced, not fixed. The notable ones are listed below; everything is documented in
[`PORTING_NOTES.md`](PORTING_NOTES.md).
- **Shuffle grouping:** the shuffled SDOs group spikes across shuffles, which makes the shuffle std about 2.7×
  wider.
- **Per-state test:** the state-wise up/down test can never be significant.
- **Prediction distributions:** they are computed without smoothing.

Two **opt-in corrected modes** are available. Both are off by default.
- `fix_shuffle_grouping=True` / `--fix-shuffle-grouping` corrects the shuffle grouping.
- `fix_state_wise=True` / `--fix-state-wise` corrects the per-state test.

### Not ported

- The `asymmetric`/`optimized` SDO methods and `sdoMultiMat.optimize`.
- `condenseShuffles`.
- The CIF shuffle method.
- The interactive apps (`sdoParameterExplorer`).
- The block-commented (`%{ … %}`) final section of `sdoAnalysis_demo.m` (`sdo.makeTransitionMatrices …`).
  MATLAB does not run it either.

## Repository layout

```
src/sdo/            the package (functional API + classes.py wrappers)
scripts/            demos, MATLAB export scripts (*.m), per-milestone runners, doc figures
docs/               SDO_EXPLAINED.md (step-by-step explainer) + its figures
tests/              unit tests + golden comparisons against MATLAB exports
reference/          MATLAB reference figures (.mat exports are git-ignored)
PORTING_NOTES.md    every deviation, quirk and decision
PROGRESS.md         dated development log
```

## Credits and license

The original toolkit is by Trevor S. Smith and the Giszter Lab (Drexel University College of Medicine), released
under the GNU General Public License v3 or later. This repository is a port of that code and is intended to be
distributed under the same license. Please cite the original toolkit when using this port.
