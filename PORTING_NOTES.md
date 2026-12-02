# Porting notes — deviations, quirks, decisions

## Data
- **`times` only on channel 1 (xtData).** In the example xtData, only channel 1 (`AD`) has a populated
  `times` field; the other channels have `times = []`. MATLAB only reads `xtData{1,tr}(1).times(end)`
  (xtDataCell.import → trTimeLen), so this is harmless. The Python loader keeps the data as-is.
- **Stale fields in xtData.** The example file already contains `signalLevels`, `max`, `min` and an empty
  `stateSignal` from an older pipeline. The demo's `xtdc.discretize()` recomputes and overwrites them, so the port
  ignores the stored values (they are kept in `XtChannel.extra` only).
- **ppData fs = 30000** vs xtData fs = 2000. Spike sample indices use the **xt** fs
  (`round(xtData{1,tr}(m).fs * st)` in getTrialwisePxt.m; `xtdc.fs` in getPerieventIndices).

## Decisions
- Random parts (ISI shuffles, background subsample) use a seeded numpy RNG and are compared statistically,
  not bit-for-bit (user decision, 2026-12-01). The MATLAB export also saves MATLAB's shuffled spike times,
  so an exact comparison remains possible if needed.

## State mapping (milestone 2)
- **linspace.** Uses MATLAB's formula `d1 + (k*(d2-d1))/n1` with exact end points (`matlab_linspace`),
  not `np.linspace`.
- **1-ulp edge differences.** 17 of 209 interior edges differ from MATLAB by 1 ulp (relative 2e-16). This comes
  from `exp`/`log` in Apple libm vs MATLAB's math library. It cannot be removed in pure numpy. It changes **no**
  state assignment in the demo data (verified for all 11 channels × 3 trials). If a future dataset has a sample
  lying exactly on an edge, a difference of 1 state at that sample is possible.
- **`matlab_colon`** (used only by the 'linearsigned'/'logsigned' map modes, not by the demo) mimics MATLAB's
  symmetric colon arithmetic. It is not yet verified against MATLAB output.
- `discretize_xt` takes min/max from `channelAmpMax/Min`, which are computed on `data_field`. This is the same as
  MATLAB, where setChannelRange uses `obj.dataField`.

## Milestone 3
- **Block comments.** `getSdoColormap.m`: the numeric `sMap` table is inside `%{ %}`, and the live colormap is the
  25-entry `hList` (line 69). `conformsdo.m`: the `allMagSum > 2` rescaling is commented out (and line 70 has a stray `%}`).
  `ffxt.m`: the `if sz_y > 1 / else` branch is commented out, so the column-wise branch always runs.
- **STIRPD clamp (faithful quirk).** In the STIRPD path, peri-event indices are clamped at
  `round(ppdc.trTimeLen(tr)*fs)`. ppdc.trTimeLen is the time of the *last spike of any unit* in the trial,
  not the signal length. The px path (getPxtFromXt) clamps at the signal length. Both are reproduced.
- **Window alignment.** Event sample = `round(fs*t)`, with `nShift = 1`. The pre window is samples `st-18…st+1`
  and the post window is `st+2…st+21` (1-based), which match MATLAB's ix0/ix1 exactly.
- **filtfilt.** scipy's `filtfilt` with `padtype='odd', padlen=3*(nfilt-1)` reproduces MATLAB to ~1e-16.
- **plotJointDiffSDO.** The plotted matrices go through `ffdiag(..., CONFORM=1)`, so `conformsdo` is applied
  to diff *and* joint matrices. Non-negative joint matrices with sum > 1/sqrt(N) are returned unchanged.
  'px0' normalisation scales every column by the *unit's* pre-spike distribution.
- **Cosmetic.** Joint panels use matplotlib `viridis` (MATLAB `parula` is not available). Titles reproduce MATLAB's
  `strcat` whitespace trimming ("channel17_unit3 onVE"). MATLAB renders `_u` as a TeX subscript, but Python shows
  the underscore literally.

## Milestone 4 (background)
- **Subsample RNG.** MATLAB `randi(bkgndLen, [1, 10000])` → `rng.integers(0, n, 10000)`: uniform and **with
  replacement**, drawn per trial in trial order. Not bit-identical to MATLAB (by decision). Verified statistically.
- **Statistical test design.** MATLAB's subsampled matrix is treated as one more random draw. It is compared to
  the distribution of Python draws (seeded) around the deterministic all-samples background. Matrix cells for
  rarely visited states can be exactly 0 in every draw, so they are compared to the draws, not to the
  all-samples value.
- The all-points px are computed once per xt channel (about 3.6 s for 3 trials × 120 k samples) and will be reused
  for the shuffles (milestone 5), as in populateSDOArray3.

## Milestone 5 (shuffles + statistics)
- **ISI shuffle keeps the first spike fixed.** ppDataCell.shuffle passes T_START = ts(1) and T_STOP = ts(end), so
  `Interval = T_STOP - T_START - sum(ISI) ≈ 0`. Every shuffled train starts at the real first spike and ends at the
  real last spike; only the ISI order is permuted. Confirmed in MATLAB's exported shuffles.
- **Shuffle-page reshape mismatch (faithful; probable MATLAB bug).** populateSDOArray3 flattens the
  [nShuff x nSpk] shuffle raster column-major (shuffle index fastest), then reshapes the gathered px column-major to
  [nBins x nSpk x nShuff] (spike index fastest). So "shuffle page" p is a block of consecutive flat entries: the
  same spike index across ~nSpk consecutive shuffles, not one shuffled train. Page 1 contains only the fixed first
  spike. Effect, measured on VE × channel17_unit3: the **mean is unchanged (1e-16)**, but the shuffle **std is
  ~2.7× larger** (a "natural" per-shuffle grouping gives 0.37× MATLAB's std). The null distribution is therefore
  wider, so significance tests are conservative. Reproduced exactly (verified bit-level against MATLAB's stack).
- **performStats.** Only lines 60–145 and 270 are live (nested `%{ %}` blocks from 174 to 269). The output is
  `stats{u}.comparisons.<X1>_v_<X2>.<stat>`. MATLAB's names are kept even though `kld_px0_*` holds KL2D and
  `kld2_px1px0_*` holds KLpx0 (KLDMeasures output order).
- **testStatSig quirks (faithful).** `critVal`/`H_x` are re-initialised inside the per-state loop, so the 20-state
  test `se_upDown_xWise_raw` can never be significant: MATLAB's vector `if` needs all elements true, and the other
  thresholds are +inf. The element-wise test reuses the leftover `x`/`critVal` (a scalar here) with Bonferroni
  p = 0.05/400, so a cell is significant only if it exceeds the maximum of the 1000 shuffled values.
- **Not ported:** the `generateShuffleMatrices` fallback (used only when raw shuffle stacks were discarded),
  `condenseShuffles`/bootstrapz, the CIF shuffle method, and fit_dist = 1.
- **Plot-only deviation (user decision 2026-12-01).** In plotJointDiffSDO the matrices go through
  `ffdiag(..., CONFORM=1)`. Diagonal filtering of a joint SDO can leave round-off negatives around 1e-26 (true
  value 0). This happens for 9/11 of MATLAB's own exported background joints. Then conformsdo's
  "all non-negative" early return fails, and the joint is turned into an operator with zero column sums, so
  normalisation blows up (~1e15). MATLAB itself is subject to this, depending on the sign of round-off. The Python
  plots treat negatives smaller than `1e-12 × max|M|` as zero in that check (`PLOT_NONNEG_RTOL` in
  `sdo/plot/joint_diff.py`, or pass `nonneg_rtol=0.0` for strict MATLAB). `conformsdo` itself defaults to strict.
  Statistics are not affected (they do not use conformsdo).

## Milestone 6 (plotHeader figures)
- **plotSplitSymmetrySDO images the full SDO.** Each panel calls `imagesc(sdomatrix)` (the full px0-normalised
  SDO). The drift/diffusion split (`sdomat`) only sets that panel's colormap and colour limits, so the
  Drift and Diffusion rows show the same matrix with different saturation. Reproduced, and consistent with MATLAB fig03.
- **risingFallingState / arraySig.** Shuffle std uses `std(x,0,3)` (ddof = 1). The threshold is
  `norminv(1 - (p/N)/2)` (two-sided, Bonferroni over N states). The arraySig significance map uses
  reparameterised shuffles, but its CDF panel feeds the raw shuffle stack to sigSSquaredCalculator.
- **px0Sig** plots the eCDF of `comparisons.*.kld_px0_raw`, which holds the 2-D joint KL (see the performStats
  name swap), although the panel is labelled as a 1-D pre-spike KL.
- **sigSSquaredCalculator z-transform (not used by the demo).** MATLAB does not recompute `meanShuff` after
  z-scoring, so the original mean is subtracted from z-scored data. Reproduced.
- **Titles.** `strcat` trims trailing spaces of char literals: arraySig shows "P(x0)-Normedchannel17 unit3 …",
  and the joint/diff figures show "… onVE". Reproduced. Matplotlib shows `_` literally where MATLAB uses TeX
  subscripts.
- **quiverSDO / shearSDO** get the raw unit SDO, diagonal-filtered with CONFORM=1. shearSDO uses
  N_BANDS = round(20/8) = 3.

## Optional corrected modes (user decision 2026-12-02: available, OFF by default)
Both are deliberate deviations from MATLAB. Defaults remain faithful; enable explicitly.
- **`fix_shuffle_grouping`** (`shuffle_sdo_pair`, `populate_sdo_array3`, `run_demo.py --fix-shuffle-grouping`):
  flattens the shuffle raster row-major so page p = all spikes of shuffled train p. Mean unchanged (1e-14);
  on VE × channel17_unit3 the median shuffle std drops from 3.8e-4 to 2.1e-4.
- **`fix_state_wise`** (`test_stat_sig`, `run_demo.py --fix-state-wise`): each state tested against its own
  threshold, so `se_upDown_xWise_raw` can be significant. Scalar tests and `se_pxx_px0Norm` logic unchanged.
- Demo pair with both on (seed 0): `se_upDown_xWise_raw` 0 → 13/20 states, `se_pxx_px0Norm` 23 → 156 cells
  (largely from the narrower null). Scalar test decisions identical.

## Milestone 7 (prediction error H1–H7), part 1: numbers
- **Prediction px are unsmoothed (faithful).** getPredictionError takes its parameters from
  `smm.pxProperties`, i.e. sdoMultiMat's `filterWid = filterStd = 0`. The px0/px1 compared in the error are therefore
  unsmoothed, while the SDO (H7) came from populateSDOArray3 with its default `pxFilter = [1,1]`.
- **pxtDataCell.import pads and concatenates trials.** States are zero-padded to the longest trial (getTensor 'pad'),
  flattened, and spikes offset by the padded length. Windows are only clamped at the ends of the whole vector, so a
  window can run into padding (state 0, not counted) or the next trial.
- **get_pxt_core divides by `size(x,2)`** (the number of events), not the number of points. Normalisation hides this,
  but it keeps the `navg = [0, 20]` case finite. The Python core was changed to match (results unchanged within 1e-16).
- **H3 / H5 use the envelope at `ppdc.getPerieventIndices`**, clamped at the full ppDataCell's `trTimeLen`
  (subsample keeps it). H3 is the 'px' STA. H6 uses getH3 'dpx' (only its `M_arr`). H5 is `Markov^20`.
- **x0 states for the per-state errors are argmax of the H1 prediction** (= px0), not the state at spike.
- **testSig2 quirk:** `SKIP_MULTICOMP = nchoosek(nStates,2) < 5000`, so the per-state multiple comparison is skipped
  exactly when it would be cheap (always, for 20 states). `HxH_multicomp` stays empty.
- **multcompare** (Kruskal–Wallis stats, Bonferroni) is reimplemented: mean-rank differences, tie-corrected
  variance `N(N+1)/12 − Σ(t³−t)/(12(N−1))`, normal critical values, `p = min(1, 2·k·Φ(−|z|))`. To be checked
  against the MATLAB export.
- **Random:** `bootstrp` → numpy rng; compared statistically.
- **Not ported:** `pxtDataCell.backgroundPx` (histcounts with automatic bin edges; not used downstream).

### Kruskal–Wallis tie count for KLD (verified 2026-12-02, no code change)
`kruskalwallis` corrects for ties using `sumt = Σ(t³ − t)` over groups of *exactly equal* values. Python's
KLD values agree with MATLAB to ≤ 7e-15, but ~37% of them differ in the last bit, so the two programs find
different exact ties (sumt 33264 vs MATLAB 32082). Mean ranks are still identical. The effect is a ~1e-7
relative change in the KW variance, which shows up in the KW p-value and the multcompare CIs/p-values for the
KLD metric only. No significance decision changes. Rounding before tie detection does not reproduce MATLAB's
grouping either, so the faithful implementation is kept and the golden test uses rtol 1e-6 for KLD.

## Milestone 7, part 2: plot(predictionError) (2026-12-02)
`src/sdo/plot/prediction.py` ports `predictionError.plot` → `plotErrorStruct.m` and its plotters
(`error_v_state`, `px_v_x`, `error_rates`, `relative_error_rates`, `pxDistance` ×3, `testSig` ×5 → 17 figures,
the same count and order as `reference/matlab_figs_pred/pred01–17`). Notes:
- **Quirks kept:**
  - `pxDistance` bootstraps with `randi(N_SPIKES, N_DRAWS)`, an N_DRAWS×N_DRAWS index matrix, so each bootstrap
    median uses 1000 samples rather than N_SPIKES (444).
  - The `getidealaxislength 'min'` branch divides by `denom` twice (`round(ceil(Y/denom)/denom*1.5)`), so single-digit
    minima can be raised (5 → 8). This only matters for testSig x-ranges with 1 < eMin < 10.
  - The violin legend includes the errorbar as "data1", as MATLAB's auto-updating legend does.
- **Not computed:** `testSig`'s `anova1`/`multcompare` tables. plotErrorStruct calls testSig with `nargout = 0`, so
  MATLAB throws them away; nothing visible depends on them.
- **ksdensity:** reimplemented with MATLAB's defaults (normal kernel, bandwidth from median absolute deviation /
  0.6745 × (4/3n)^(1/5), 100 points on [min − 3bw, max + 3bw]). It is used only to shape the violins, so it is
  checked visually.
- **Random parts** (pairedresample, pxDistance bootstrap) use numpy RNG, so the CI whiskers and EDF curves match
  MATLAB statistically, not pixel for pixel.
- **Axis styling:** the yyaxis overlays become `twinx`. MATLAB's EDF plotting against row index with
  `xticklabels(xticks+eMin)` becomes plotting against value directly (the same mapping), so tick positions follow
  matplotlib's auto-ticks.

## Class wrappers (2026-12-02)
- `sdo.classes` uses **1-based** channel and trial numbers so that MATLAB scripts translate directly. The
  functional API stays 0-based.
- `getNormSdos(..., background=1)` indexes `sdoStruct(m_i)` (the loop position) instead of `sdoStruct(m)`.
  Kept.
- `plotMatrix('sdosJoint')` sets no colormap in MATLAB, so it uses the figure default (parula). Python uses
  viridis.
- Not ported: `optimize`, `getPx0Px1`, compute methods other than 'original', `backgroundSubtraction`
  (populateSDOArray4).
