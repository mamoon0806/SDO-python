# Progress log

## 2026-12-01 — Milestone 1: load and inspect (done)
- uv project set up (`pyproject.toml`, Python 3.12, numpy/scipy/matplotlib/h5py, pytest).
- `src/sdo/io.py`: `load_xt_data` / `load_pp_data` → `XtData` / `PpData` (port of the
  import methods of xtDataCell/ppDataCell, plus `setChannelRange`, `trTimeLen`, `nTrialEvents`).
- `scripts/inspect_data.py` prints the structural summary.
- `scripts/export_matlab_reference.m`: for the user to run in MATLAB; writes `reference/demo_ref.mat`
  (milestones 1–5 for the demo pair), `reference/demo_ref_allpairs.mat` and the MATLAB figure PNGs.
- Tests: `tests/test_m1_io.py`. 4 pass; the MATLAB comparison is skipped until `reference/demo_ref.mat` exists.

Findings:
- xtData: 3 trials × 11 channels (AD VI RI SA GL VE RA BI SM G TA), fs = 2000 Hz,
  ~120 k samples per trial (60.0 s). So px0/px1 windows = 10 ms × 2 = **20 samples**.
- ppData: 3 trials × 13 units, fs = 30000 Hz (not used for indexing; the xt fs is used).
- Demo pair: xt ch 6 = **VE**, pp unit 4 = **channel17_unit3**, spikes per trial = [308, 97, 39] (444 total).

## 2026-12-01 — MATLAB reference received
- `reference/demo_ref.mat`, `demo_ref_allpairs.mat` and `matlab_figs/fig01–09.png` (R2026b).
- Milestone 1 comparison against MATLAB: **exact match** (sizes, sensors, fs, trTimeLen,
  channelAmpMax/Min, nTrialEvents).

## 2026-12-01 — Milestone 2: state mapping (done)
- `src/sdo/state.py`: `get_xt_signal_levels` (all 4 map modes), `matlab_discretize`,
  `matlab_linspace`, `matlab_colon`, `discretize_xt` (port of xtDataCell.discretize, with
  xTrialxSeg/pTrial and ±inf clipping).
- `XtChannel` gained `state_signal` / `signal_levels`; `XtData` gained `map_method`, `max_mode`, `n_bins`.
- Tests: `tests/test_m2_state.py` (10 tests; 14 in total pass).
  - signalLevels (clipped and unclipped) vs MATLAB, all 11 channels: max relative diff 2.1e-16 (≤ 1 ulp).
  - stateSignal for VE, all 3 trials: **exact match (0 samples differ)**.
  - All 11 channels × 3 trials: discretizing with MATLAB's edges gives identical states to ours.
- Visual check: `scripts/plot_states.py` → `plots/m2_states_VE.png`.

## 2026-12-01 — Milestone 3: first SDO + STIRPD (done)
- New modules: `sdo/matlab.py` (MATLAB builtins: round, linspace, colon, discretize),
  `sdo/px.py` (getgausskernel, ffxt, normpdfcol2unity, get_pxt_core, getPxtFromXt, getTrialwisePxt),
  `sdo/stirpd.py` (getPerieventIndices, getStirpd), `sdo/compute.py` (sdo3, `observed_sdo_pair`),
  `sdo/sdo_utils.py` (normsdo, reparameterizeSdo, ffdiag, conformsdo, islinearsdo, normpdfcol2zero),
  `sdo/plot/` (getSdoColormap, plotJointDiffSDO, stirpd).
- Results vs MATLAB for VE × channel17_unit3 (444 spikes):
  - window indices ix0/ix1: identical; px0/px1 (smoothed and unsmoothed): ≤ 2.2e-16;
    per-trial sdo3: ≤ 7e-15; **sdos / sdosJoint: ≤ 2.1e-17; STIRPD: exact**.
  - **All 143 xt×pp pairs** (demo_ref_allpairs.mat): sdos ≤ 1.1e-16, sdosJoint ≤ 4.5e-17, STIRPD exact.
- Figures (`scripts/run_m3_pair.py` → `plots/m3_*.png`): STIRPD matches MATLAB fig09; the unit column of the
  joint/diff SDO figure matches the unit column of MATLAB fig01 (the background/shuffle columns come in milestones 4–5).
- Tests: `tests/test_m3_sdo.py` (11 tests; 25 in total pass).
- Process fix: found that `grep -v '^%'` hides `%{ … %}` block comments. Three ported files had dead code
  inside block comments (getSdoColormap, conformsdo, ffxt), which is now fixed. See CLAUDE.md §4.

## 2026-12-01 — Milestone 4: background SDO (done)
- `sdo/compute.py`: `all_points_px` (getTrialwisePxt 'all' mode: px0/px1 at every sample, smoothed) and
  `background_sdo` (per-trial sdo3; `randi` subsample of 10000 draws with replacement when a trial is longer;
  `max_draws=np.inf` gives the deterministic version; seeded `np.random.Generator`).
- Results vs MATLAB:
  - **All-samples background (VE): bkgrndSDO ≤ 2.8e-17, bkgrndJointSDO ≤ 5.2e-18.**
  - Subsampled background (random): MATLAB's draw is consistent with Python's seeded draws for **all 11
    channels**. Its Frobenius distance from the all-samples value sits at the 5th–90th percentile of Python's
    draw distribution, and ≤ 2% of cells are beyond 3σ.
- Figures: `scripts/run_m4_background.py` → `plots/m4_jointdiff_{px0,unity}_*.png`. Unit and Background columns
  match MATLAB fig01/fig02 (structure and colour ranges).
- Tests: `tests/test_m4_background.py` (6 tests, one marked `slow` for all channels, ~40 s). 31 in total pass.
  `uv run pytest -m "not slow"` gives a fast run.

## 2026-12-01 — Milestone 5: shuffles + statistics (done)
- `sdo/shuffle.py`: `shuffle_spikes_inside_range`, `shuffle_pp` (ppDataCell.shuffle, 'isi').
- `sdo/compute.py`: `shuffle_sdo_pair` (shuffled SDO stack), `SdoChannel` (the MATLAB `sdo` struct) and
  **`populate_sdo_array3`** (the full port: STIRPD, observed, background, shuffles, mean/std).
- `sdo/stats.py`: `perform_stats`, `test_stat_sig`, `kld_measures`, `kl_div`, `get_unit_bkgd_shuff_matrices`,
  `mat_triangle_up_down_difference`, `ecdf_threshold`.
- Verification:
  - (a) MATLAB's shuffle times fed into Python: **SDOShuff / SDOJointShuff stacks (20×20×1000) ≤ 5.6e-17**, mean/std ≤ 1e-16.
  - (b) MATLAB's unit, background and shuffle stack fed into Python stats: **all 192 comparison arrays ≤ 3.9e-15;
    every isSig_Unit / isSig_Bkgd flag identical** (including 22/400 significant cells).
  - (c) Fully Python pipeline (own shuffles, 8 seeds): shuffle std ratio MATLAB/Python median 1.001; shuffle mean
    within the seed spread (max |z| 3.8 / 400 cells); scalar significance tests identical for every seed;
    cell-map agreement 99.2–100% (21–23 cells vs MATLAB 22).
- Figures: `scripts/run_m5_pair.py` → `plots/m5_jointdiff_{px0,unity}_*.png`. All three columns match MATLAB fig01/fig02.
- Plot-only deviation (user decision): `PLOT_NONNEG_RTOL = 1e-12` in plot/joint_diff.py (see PORTING_NOTES).
- Tests: `tests/test_m5_shuffle_stats.py` (13 tests). **43 in total pass** (~77 s; `-m "not slow"` ~15 s).

## 2026-12-01 — Milestone 6 (core demo): all pairs + full plotHeader figure set (done)
- `scripts/run_demo.py`: the Python `sdoAnalysis_demo.m` (load → discretize → shuffle → populateSDOArray3 for
  all 11×13 pairs → performStats → testStatSig → plotHeader + STIRPD for (6,4)). **112 s**, peak 2.8 GB
  (`--lean` drops raw shuffle stacks after stats). Figures go to `plots/demo/01…09_*.png`.
- New ports: `sdo_utils.split_symmetry`; `stats.matlab_ecdf`, `data_at_percentile`, `sig_ssquared_calculator`;
  `plot/common.py` (getCommonCdfPlot), `plot/significance.py` (risingFallingState, arraySig, px0Sig),
  `plot/quiver_shear.py` (quiverSDO, shearSDO), `plot/split_symmetry.py` (plotSplitSymmetrySDO),
  `plot/header.py` (plotHeader).
- Full demo vs MATLAB `demo_ref_allpairs.mat`, **all 143 pairs**: sdos ≤ 1.1e-16, sdosJoint ≤ 4.5e-17,
  STIRPD exact; shuffle-std ratio median 1.001 (range 0.985–1.028); shuffle mean within 0.2 MATLAB-std for
  every pair.
- Figures 01–09 visually match MATLAB fig01–fig09 (same structures, significance patterns, colour ranges and
  observed statistics, e.g. rising/falling CDF observed ≈ 0.088, arraySig ≈ 0.105, px0Sig KL ≈ 2.4).
- Tests: `tests/test_m6_demo.py` (6 tests, 1 slow). **49 in total pass** (~3 min; fast subset 46 in ~17 s).
- **Not yet done:** `getPredictionError` (H1–H7). It is ~3,750 MATLAB lines with no MATLAB reference values yet,
  so it is proposed as milestone 7 with its own export.

## 2026-12-02 — Optional corrected modes
- Added `fix_shuffle_grouping` and `fix_state_wise` (off by default). Tests in `tests/test_m5_shuffle_stats.py`;
  48 fast tests pass. Details in PORTING_NOTES.md.

## 2026-12-02 — Milestone 7, part 1 (prediction error numbers)
- `src/sdo/predict.py`: pxtDataCell.import, getPredictionMatrices (H1–H7), predictPxtfromPx0/sdo_pxt,
  calcPredictionError, testSig2 (KW, Bonferroni multcompare, bootstrap, Cohen's d), getPredictionError.
- `scripts/run_demo.py` prints the H1–H7 error summary.
- `scripts/export_matlab_prediction.m` written; waiting for the user's MATLAB run → `reference/demo_pred_ref.mat`.
- `tests/test_m7_predict.py`: 7 unit tests pass; 7 golden tests skip until the reference exists.
- Next (part 2): plotErrorStruct and its 7 plotters, after checking the numbers against MATLAB.

## 2026-12-02 — Milestone 7, part 1 verified against MATLAB
- User ran `scripts/export_matlab_prediction.m`: `reference/demo_pred_ref.mat` + 16 figures in
  `reference/matlab_figs_pred/`. MATLAB's inline steps equal `smm.getPredictionError` (flag = 1).
- All 7 golden tests pass: px0/px1 import, at0/at1, the 7 transition matrices, predicted px1, the full error
  struct (≤1e-10), Kruskal–Wallis mean ranks (exact), multcompare tables, HxH decisions, bootstrap (statistical).
- One ULP-level difference: KLD tie counts (see PORTING_NOTES) → KLD multcompare/KW p within 1e-6 relative.
- Full suite: 65 passed. Repo pushed to github.com/mamoon0806/SDO-python.
- Next (part 2): port the plot(predictionError) figure set (16 figures).

## 2026-12-02 — Milestone 7, part 2 (prediction-error figures) — milestone 7 complete
- `src/sdo/plot/prediction.py`: plotErrorStruct + error_v_state, px_v_x, error_rates, relative_error_rates,
  pxDistance (violin/ksdensity port), testSig EDF/BS-distribution, assignPlotterProperties, helpers.
- `scripts/run_demo.py` now saves the 17 prediction-error figures to `plots/demo/` (pred01–pred17).
- Visual check against MATLAB `reference/matlab_figs_pred/pred01–17` (MATLAB saved 17 figures, not the 16 an
  earlier entry said): same bars, heatmaps, cumulative curves, violins and EDFs. Only the random CI whiskers differ.
- Tests: 5 new (axis-length quirk, paired resample, ksdensity defaults, 17-figure set, bar heights).
  **70 pass.**
- The full `sdoAnalysis_demo.m` is now reproduced end to end.

## 2026-12-02 — README and MATLAB-style class wrappers
- `src/sdo/classes.py`: `XtDataCell`, `PpDataCell`, `SdoMultiMat`, `SdoMat`, which mirror xtDataCell / ppDataCell /
  sdoMultiMat / sdoMat. They use 1-based channel numbers and delegate to the verified functions.
  `PredictionError.plot()` was added.
- `subsample` keeps the parent's trTimeLen, as MATLAB does (new `tr_time_len_fixed` on XtData/PpData).
- `scripts/sdo_analysis_demo.py`: sdoAnalysis_demo.m line by line with the classes (27 figures).
- `tests/test_classes.py` (4 tests): wrapper compute is bit-identical to the functional pipeline for the same
  seed, and the prediction error through the wrapper matches the MATLAB errorStruct.
- `README.md`.

## 2026-12-05: SDO explainer document
- `docs/SDO_EXPLAINED.md`: a step-by-step walkthrough for first-time readers. It covers the data flow,
  the maths, and why the analysis conditions on x0 (joint vs. conditional, background, shuffles,
  reparameterisation), plus statistics and H1–H7, using numbers from the demo pair.
- `scripts/make_doc_figures.py` regenerates the 6 figures in `docs/img/` (demo pair only, about 8 s).
