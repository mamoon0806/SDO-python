# CLAUDE.md — SDO Analysis Toolkit: MATLAB → Python port

## 1. Goal and the fidelity rule

Port the MATLAB **SDO Analysis Toolkit** (`matlab_source/sat-master`) to Python so that SDOs
(stochastic dynamic operators) can be computed and plotted in Python.

The first target is to reproduce `matlab_source/sat-master/sdoAnalysis_demo.m` on the bundled example
data:

- `matlab_source/sat-master/demoData/example_xtData.mat` (time series, EMG/IN; trials 14–16 of the paper data)
- `matlab_source/sat-master/demoData/example_ppData.mat` (spike times)
- Demo pair: `XT_CH_NO = 6`, `PP_CH_NO = 4` (MATLAB 1-based indices)

**Fidelity rule.** This is a faithful port, not a redesign.
- Reproduce what the MATLAB code *does*, including quirks. Do not "fix" or "improve" algorithms.
- Every ported Python function names its source in the docstring, e.g.
  `Port of +pxTools/getPxtFromXt.m`.
- Any deliberate deviation gets a code comment plus an entry in `PORTING_NOTES.md`, giving the reason and its
  expected effect on results.
- If the SDO matrices or plots differ from MATLAB, assume a pipeline bug first and investigate it.
- When MATLAB behaviour is ambiguous, ask the user instead of guessing.
- `matlab_source/` is read-only. Never edit it.

Primary references:
- `matlab_source/sat-master/documentation/SDOAnalysisToolkitSOP.pdf`, which covers the data structure definitions
  (pp. 23–26), the parameters (pp. 29–36), the `sdo` output struct (pp. 32–35) and the expected figures (pp. 9, 41–49, 61).
- The `.m` source itself. Where the SOP and the code disagree, **the code wins**, because the SOP is from May 2023
  and the code is newer. Note each such case in `PORTING_NOTES.md`.

## 2. Data structures

### xtData (time series), SOP p. 25
MATLAB `{2 x nTrials}` cell (the demo uses row 1).
- `xtData{1,tr}` is a `1 x nChannels` struct array with these fields:
  - `sensor` (or `electrode`): channel name. `xtDataCell.import` tries `sensor` first.
  - `envelope`: 1×N signal amplitude. This is the field the demo uses (`dataField = 'envelope'`).
  - `fs`: sample rate, constant across channels and trials.
  - `times`: 1×N time vector. `trTimeLen(tr) = times(end)` of channel 1.
  - Possibly `raw` and other fields, which are unused by the demo.
- `xtData{2,tr}`: per-trial metadata.

### ppData (point process), SOP p. 23–24
MATLAB `{2 x nTrials}` cell.
- `ppData{1,tr}` is a `1 x nUnits` struct array with these fields:
  - `sensor` (or `electrode`): unit name.
  - `times` (or `time`): spike times in **seconds**, in the same time base as `xtData.times`.
  - `nEvents` (or `counts`): number of spikes.
  - `envelope` (or `waves`): spike waveforms, unused here.
- `ppData{2,tr}`: per-trial metadata.
- `ppDataCell.trTimeLen(tr)` is the maximum spike time over units in that trial.

### Python representation
- Load with `scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)`, using the first variable in the file
  (as the demo does with `fields(...)`). If the file is v7.3/HDF5, fall back to `h5py`.
- Normalize into plain dataclasses (`XtData`, `PpData`): `trials[tr][ch]` → arrays and attributes.
  Keep MATLAB channel and trial order exactly.
- Internally use **0-based** indices. Convert 1-based MATLAB channel numbers only at the
  script/API boundary (`XT_CH_NO=6` → index 5, `PP_CH_NO=4` → index 3).
- Watch `squeeze_me` pitfalls. A trial with a single spike gives a scalar rather than an array, and an empty field
  gives an empty array. Wrap these with `np.atleast_1d`.

### Output `sdo` structure (one per xt channel), from populateSDOArray3.m / SOP p. 32
`signalType`, `neuronNames`, `levels` (21 edges, with ±inf at the ends after clipping), `unit`,
`sdos[u]` (differential SDO, 20×20), `sdosJoint[u]` (joint SDO, 20×20),
`bkgrndSDO`, `bkgrndJointSDO`, `shuffles[u]` (`SDOShuff` 20×20×nShuff, `SDOJointShuff`,
`SDOShuff_mean`, `SDOShuff_std`, `SDOJointShuff_mean`, `SDOJointShuff_std`),
`stirpd[u]` (20 × 40), `stats[u]` (`nEvents`, plus fields from performStats), `params`.
Matrix convention: **rows = post-spike state x1, columns = pre-spike state x0**.

## 3. The demo pipeline to port (exact call graph)

Demo parameters: `dataField='envelope'`, `mapMethod='log'`, `nBins=20`, `maxMode='xTrialxSeg'`,
`nShuffles=1000` (ppDataCell default), `shuffMethod='isi'`, `px0DuraMs=-10`, `px1DuraMs=10`,
`nShift=1`, `zDelay=0`, `method='original'`, `sigPVal=0.05`.

```
sdoAnalysis_demo.m
├─ xtDataCell.import(xtData)                       xtDataCell.m
│    └─ setChannelRange: channelAmpMax/Min = max/min(envelope) per [ch x tr]
├─ xtdc.discretize()                               xtDataCell.m (discretize)
│    ├─ pxTools.getXtSignalLevels(max over trials, min over trials, 20, 'log')
│    │     log: exp(linspace(log(max(min,1e-6)), log(max), 21))
│    ├─ allowClipping=1 → edges(1) = -inf, edges(end) = +inf
│    └─ stateSignal = discretize(envelope, edges); signalLevels = edges
├─ ppDataCell.import(ppData); ppdc.shuffle         ppDataCell.m
│    └─ utils/shuffleSpikesInsideRange.m (ISI shuffle, 1000 draws; units with ≤1 spike: repmat)
├─ (px0/px1 pxtDataCell objects are built by the demo but not used by smm.compute)
├─ smm = sdoMultiMat(); smm.compute(xtdc, ppdc)    sdoMultiMat.m
│    └─ SAT.compute.populateSDOArray3(xtdc, ppdc,
│          px0nPoints = px1DuraMs*fs/1000,          ← NOTE: BOTH use px1DuraMs (=20 pts at 2 kHz)
│          px1nPoints = px1DuraMs*fs/1000,
│          pxShift = 1, pxDelay = 0, method='original')
│          pxFilter is NOT passed → default [1,1] → Gaussian smoothing over states is ON
│       ├─ STIRPD: ppdc.getPerieventIndices → pxTools.getPerieventIndices
│       │          xtdc.getValuesAtIndices(stateSignal) → pxTools.getStirpd (histcounts per time bin)
│       ├─ obs px:  pxTools.getTrialwisePxt(xtData, ppData, ...)          (per trial, per xt×pp)
│       │     └─ pxTools.getPxtFromXt(envelope, round(fs*spikeTimes), signalLevels, [20 20], 1, 1, 1, 0)
│       │           indices = st + nShift + (-N0+1 : N1), clamped to [1, len]
│       │           xLevels = discretize(xt, signalLevels)
│       │           └─ pxTools.get_pxt_core: count states per column / N points
│       │                 → getgausskernel(1,1) → ffxt (zero-pad + filtfilt along states)
│       │                 → normpdfcol2unity
│       ├─ "all points" px: getTrialwisePxt(xtData, [], ...) with st = 'all' (every sample)
│       ├─ background: per trial, SAT.compute.sdo3(px0_all(:,idx), px1_all(:,idx), 0, rescale=false)
│       │     idx = randi subsample to maxBackgroundDraws=10000 if trial longer, else all
│       │     sum over trials, divide by total draws
│       ├─ per unit u, per trial: sdo3 on observed px (spike-triggered)
│       │     and sdo3 on shuffled-spike columns of the "all points" px (reshape F-order to 20×nSpk×nShuff)
│       │     sum over trials, divide by total spikes
│       └─ shuffle mean / std(…,1,3)  (population std, ddof=0)
│    ├─ SAT.compute.performStats(sdoStruct)
│    └─ SAT.compute.testStatSig(sdoStruct, 0.05, false)
├─ smm.plot(6,4) → SAT.plot.plotHeader
│    ├─ plotJointDiffSDO(normalization='px0') and ('unity')   (filter=1 → SAT.sdoUtils.ffdiag)
│    ├─ plotSplitSymmetrySDO, risingFallingState, arraySig, px0Sig
│    └─ quiverSDO, shearSDO
├─ smm.plotStirpd(6,4) → pxTools.plot.stirpd (colormap bone)
└─ smm.getPredictionError(...) → SAT.predict.* (H1–H7)          [last milestone]
```

**sdo3 ('original')**, from `+SAT/+compute/sdo3.m`, non-obswise, one block:
`M = px1 * px0'` (sum of outer products over spikes) and `L = M - diag(sum(M, 1))`.
With `rescale=false` there is no division by N here; the division by total spikes happens in populateSDOArray3.
For 3-D input (shuffles), apply this per page.

## 4. MATLAB → Python pitfalls (check each one when porting)

- **Reading MATLAB source: watch for `%{ ... %}` block comments.** Never strip comments with `grep -v '^\s*%'`, because it deletes the `%{`/`%}` markers and leaves the commented-out body looking live. Read files raw, or check `grep -n '^\s*%[{}]\s*$' file.m` first. Stray unmatched `%}` lines are ordinary comments. (Found in getSdoColormap.m, conformsdo.m, ffxt.m and islinearsdo.m.)
- **Indexing.** Spike sample index = `round(fs * t)` is **1-based**. Indices are clamped to `[1, len]` and then
  used as MATLAB indices. In Python, compute exactly as MATLAB does, then subtract 1 at the moment of array access.
- **`round`.** MATLAB rounds half away from zero; `np.round` rounds half to even. Use
  `np.sign(x)*np.floor(np.abs(x)+0.5)`.
- **`discretize(x, edges)`.** Bin `i` is `[e_i, e_{i+1})` and the **last bin includes its right edge**. Values outside
  the edges and NaN give NaN. Implement with `np.searchsorted` and a last-edge fix, and unit-test against hand cases.
  With the ±inf clip edges, every finite value gets a bin.
- **Column-major.** `reshape`, `(:)` and linear indexing are Fortran-order, so use `order='F'`. Example:
  `reshape(shuffRaster, 1, nSpk*nShuff)` and `reshape(px, N_BINS, nSpk, nShuff)`.
- **`sum(M)`** sums down columns, so `diag(sum(M))` becomes `np.diag(M.sum(axis=0))`.
- **`std(x,1,3)`** is `np.std(x, axis=2, ddof=0)`. Plain `std(x)` is `ddof=1`.
- **`filtfilt`.** MATLAB's padding differs from scipy's defaults. MATLAB uses `3*(nfilt-1)` reflected padding with
  matched initial conditions. Use `scipy.signal.filtfilt(b, a, x, axis=0, padtype='odd', padlen=3*(max(len(a),len(b))-1))`
  and verify against reference numbers. `ffxt.m` first zero-pads `N_PTS = length(b)` rows on each side.
- **`normpdfcol2unity`.** If any column has negatives, it shifts that column by `abs(min)`. NaN → 0 after division.
- **`histcounts(..., 'Normalization','probability')`** with edges `(1:max_x+1)-0.5` maps to
  `np.histogram(..., bins=np.arange(1, n+2)-0.5)` divided by the count of elements. MATLAB's last bin is closed.
- **Shuffle indices of 0** are set to 1 (`flatTrShuffSpikes(flatTrShuffSpikes==0)=1`).
- **`populateSDOArray3` trial skip.** `if ~ismember(vars.useTrials, tr)` has its arguments swapped. With all trials
  in use it never skips, so reproduce it as a no-op.
- **Empty spike trains** (`nTrialEvents == 0`) skip the trial. If total spikes is 0, the divisor is set to 1.
- **Randomness.** `ppdc.shuffle` (`rand`) and the background subsample (`randi`) cannot match MATLAB bit-for-bit.
  Use `numpy.random.default_rng(seed)` with a fixed, configurable seed (see §7).
- **Plots.** `imagesc` with `axis xy` maps to `imshow(..., origin='lower', aspect='equal')` with
  extent on 1-based state coordinates. Port the custom SDO colormap (`SAT.sdoUtils.getSdoColormap`, which centres
  white at 0) exactly. Use `bone` for STIRPD.

## 5. Python project layout

Managed with `uv` (Python ≥ 3.10). Run everything with `uv run ...`.

```
pyproject.toml                 numpy, scipy, matplotlib (h5py if needed); dev: pytest
src/sdo/
  io.py                        load_xt_data / load_pp_data → XtData / PpData
  state.py                     get_xt_signal_levels, matlab_discretize, discretize_xt (xtDataCell.discretize)
  px.py                        get_pxt_from_xt, get_pxt_core, get_trialwise_pxt,
                               getgausskernel, ffxt, normpdfcol2unity
  shuffle.py                   shuffle_spikes_inside_range
  stirpd.py                    get_perievent_indices, get_stirpd
  compute.py                   sdo3, populate_sdo_array3 → list[SdoChannel]
  stats.py                     perform_stats, test_stat_sig            (later)
  sdo_utils.py                 normsdo, reparameterize_sdo, ffdiag, split_symmetry
  plot/
    colormap.py                get_sdo_colormap
    joint_diff.py              plot_joint_diff_sdo
    stirpd.py                  plot_stirpd
    ...                        quiver, shear, rising_falling_state, array_sig, px0_sig (later)
scripts/
  run_demo.py                  Python equivalent of sdoAnalysis_demo.m
  inspect_data.py              milestone-1 data summary
  export_matlab_reference.m    run in MATLAB; saves intermediates for comparison
reference/                     MATLAB-exported .mat files (git-ignored if large)
tests/                         pytest: unit tests + golden comparisons vs reference/
plots/                         output figures (git-ignored)
PROGRESS.md                    milestone log
PORTING_NOTES.md               deviations, quirks and decisions
```

## 6. Milestones (start simple; finish and verify each before the next)

1. **Load and inspect the example data.** Write `io.py` and `scripts/inspect_data.py`. Report the number of trials
   and channels, sensor names, `fs`, envelope lengths per trial, and spike counts per unit and trial. Confirm xt
   channel 6 and pp unit 4 exist and give their names.
   *Check:* matches MATLAB `size`, `{xtData{1,1}.sensor}` and `[ppData{1,1}.nEvents]`.
2. **State mapping.** Port `getXtSignalLevels` and `discretize`, and run them on all channels.
   *Check:* `signalLevels` match the MATLAB values to 1e-12, and `stateSignal` for channel 6 matches exactly.
3. **First SDO, a single pair (6,4), deterministic parts only.**
   Port `getPxtFromXt`, `get_pxt_core` (with smoothing), `getTrialwisePxt` and `sdo3`, then the STIRPD path.
   Compute `sdos{4}`, `sdosJoint{4}` and `stirpd{4}` for xt channel 6.
   *Check:* match the MATLAB reference to atol 1e-10. Column sums of `sdos` are ≈ 0, and each STIRPD column sums to 1.
   Plot the STIRPD and the unit joint/diff heatmaps, then compare them visually to the MATLAB figures.
4. **Background SDO.** First use all samples (deterministic) and compare to a MATLAB run with
   `maxBackgroundDraws = inf`. Then enable the 10000-draw random subsample and compare statistically.
5. **Shuffles and statistics.** Port the ISI shuffle, the shuffled SDOs, their mean and std, `performStats` and
   `testStatSig`.
   *Check:* the shuffle-mean SDO is close to MATLAB's (relative error ≪ the shuffle std), and significance masks
   mostly agree.
6. **Full demo.** *(done 2026-12-01)* Cover all xt×pp pairs and the full `plotHeader` figure set. `scripts/run_demo.py` reproduces `sdoAnalysis_demo.m` up to `smm.plot`, and saves figures to `plots/demo/`.
7. **Prediction error (H1–H7).** *(part 1 ported 2026-12-02; awaiting `reference/demo_pred_ref.mat`; plots pending)* Port `smm.getPredictionError` (`pxtDataCell`, `sdoMat.makeTransitionMatrices` / `getPredictionPxt`, `+SAT/+predict/+matrices/getH1–H7`, `SAT.predict.predictionError`, `testSig`) and its plots. This first needs an extended MATLAB export with the transition matrices, the predicted px1 per hypothesis, and the error structure.

At the end of every milestone, add or extend a test in `tests/`, add a dated entry to `PROGRESS.md`, and stop for
the user to review before starting the next one.

## 7. Verification strategy

The user can run MATLAB on another machine; MATLAB is not installed here.

- `scripts/export_matlab_reference.m` (written by us, run by the user in MATLAB with `sat-master` on the path)
  loads the example data, runs the demo steps with the demo parameters, and saves the intermediates to
  `reference/demo_ref.mat`. These are signalLevels, stateSignal (ch 6), per-trial px0/px1 for (6,4), the observed
  `sdos`/`sdosJoint`, `stirpd`, the background SDO computed with all samples, the shuffle mean/std, and the stats.
  Save with `-v7` so scipy can read it.
- **Deterministic quantities must match exactly** (tight tolerance): levels, states, px, observed SDOs, STIRPD and the
  full-sample background.
- **Random quantities** (shuffles, subsampled background) are compared **statistically**: numpy RNG with a fixed
  seed and tolerances based on the shuffle spread. Bit-for-bit matching is not a goal (user decision).
- Sanity invariants are always checked: diff-SDO columns sum to 0, joint SDO entries are ≥ 0, joint SDO / nSpikes
  sums to 1 when unsmoothed, px columns sum to 1, and STIRPD columns sum to 1.
- Visual check: the Python figures should look like the MATLAB figures and the SOP examples (pp. 41–42, 61).

## 8. Conventions

- Code style: small pure functions on numpy arrays that mirror the MATLAB functions one to one. Thin class
  wrappers (XtDataCell, PpDataCell, SdoMultiMat) come only after the functions are verified.
- Name parameters as in MATLAB (`n_bins`, `map_method`, `px_shift`, `z_delay`, ...) so they can be cross-referenced.
- Don't commit large generated files: plots, `reference/*.mat` over 10 MB, or the `.mat` demo data copies.
- Don't commit or push unless the user asks.
