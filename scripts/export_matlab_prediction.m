%% export_matlab_prediction.m
% Milestone 7 reference export: smm.getPredictionError (H1-H7) for the demo pair.
%
% USAGE (in MATLAB, same setup as export_matlab_reference.m):
%   1) addpath(genpath('<repo>/matlab_source/sat-master'))
%   2) cd('<repo>/scripts')
%   3) export_matlab_prediction
%   -> writes <repo>/reference/demo_pred_ref.mat
%   -> writes the plot(predictionError) figures to <repo>/reference/matlab_figs_pred/
%
% Runs the demo up to smm.compute (several minutes, as the demo does), then repeats the
% steps of sdoMultiMat.getPredictionError inline so that every intermediate is saved,
% and finally calls smm.getPredictionError itself as a cross-check.
% Nothing in sat-master is modified.

clear; close all;

XT_CH_NO = 6;   % VE
PP_CH_NO = 4;   % channel17_unit3
rng(0);

here    = fileparts(mfilename('fullpath'));
repo    = fileparts(here);
demoDir = fullfile(repo, 'matlab_source', 'sat-master', 'demoData');
outDir  = fullfile(repo, 'reference');
figDir  = fullfile(outDir, 'matlab_figs_pred');
if ~exist(outDir, 'dir'); mkdir(outDir); end
if ~exist(figDir, 'dir'); mkdir(figDir); end

% ---------------- demo up to smm.compute ----------------
xtData0 = load(fullfile(demoDir, 'example_xtData.mat'));
ppData0 = load(fullfile(demoDir, 'example_ppData.mat'));
xtf = fields(xtData0); ppf = fields(ppData0);
xtData = xtData0.(xtf{1});
ppData = ppData0.(ppf{1});

xtdc = xtDataCell();
xtdc.import(xtData);
xtdc.dataField = 'envelope';
xtdc.mapMethod = 'log';
xtdc.nBins     = 20;
xtdc = xtdc.discretize();

ppdc = ppDataCell();
ppdc.import(ppData);
ppdc.shuffle;

smm = sdoMultiMat();
smm.compute(xtdc, ppdc);

ref = struct();
ref.info.XT_CH_NO = XT_CH_NO;
ref.info.PP_CH_NO = PP_CH_NO;
ref.info.matlab_version = version;
ref.info.created = datestr(now);
ref.pxProperties = smm.pxProperties;

% ---------------- getPredictionError, step by step ----------------
px0 = dataCell.adaptors.getConformedPxtDataCell(smm, 'px0');
px0.import(xtdc, ppdc, XT_CH_NO, PP_CH_NO, 'includeShuffles', 0, 'calculateStirpd', 0);
px1 = dataCell.adaptors.getConformedPxtDataCell(smm, 'px1');
px1.import(xtdc, ppdc, XT_CH_NO, PP_CH_NO, 'includeShuffles', 0, 'calculateStirpd', 0);

ref.px0 = pxtExport(px0);
ref.px1 = pxtExport(px1);

sdo = smm.extract(XT_CH_NO, PP_CH_NO);
% SDO inputs of this run (the background subsample and shuffles are random)
ref.sdo_in.sdo            = sdo.sdo;
ref.sdo_in.sdoJoint       = sdo.sdoJoint;
ref.sdo_in.sdoBkgrnd      = sdo.sdoBkgrnd;
ref.sdo_in.sdoBkgrndJoint = sdo.sdoBkgrndJoint;
ref.sdo_in.levels         = sdo.stateMapping;
xtdc_mini = xtdc.subsample(1:xtdc.nTrials, XT_CH_NO);
ppdc_mini = ppdc.subsample(1:ppdc.nTrials, PP_CH_NO);

% peri-event envelope values used by H3 / H6 (same calls as getPredictionMatrices)
sStruct = sdo.bungleSdoStruct;
SIG_HZ = xtdc_mini.fs;
N_PX0_PTS = abs(round(sStruct(1).params.px.px0DurationMs * SIG_HZ/1000));
N_PX1_PTS = round(sStruct(1).params.px.px1DurationMs * SIG_HZ/1000);
[obs_idx0, obs_idx1] = ppdc_mini.getPerieventIndices(1:xtdc_mini.nTrials, 1, ...
    'fs', xtdc_mini.fs, 'n_shift', sStruct(1).params.px.nShift, ...
    't0_nPoints', N_PX0_PTS, 't1_nPoints', N_PX1_PTS, 'z_delay', sStruct(1).params.px.zDelay);
at0 = xtdc_mini.getValuesAtIndices(obs_idx0, 'useChannels', 1);
at1 = xtdc_mini.getValuesAtIndices(obs_idx1, 'useChannels', 1);
if size(at0,2) > 1; at0 = cellhcat(at0); end
if size(at1,2) > 1; at1 = cellhcat(at1); end
if iscell(at0); at0 = at0{1}; end
if iscell(at1); at1 = at1{1}; end
ref.at0 = at0;
ref.at1 = at1;

sdo.makeTransitionMatrices(xtdc_mini, ppdc_mini);
ref.pxtNames = sdo.pxtNames;
ref.transitionMat = cat(3, sdo.transitionMat{:});    % [20 x 20 x 7], order H1..H7

pd_px1 = sdo.getPredictionPxt(px0);
ref.pd_px1 = cat(3, pd_px1.data{:});                  % [20 x nEvents x 7]
ref.pd_nEvents = pd_px1.nEvents;
ref.pd_nStates = pd_px1.nStates;

errorStruct = SAT.predict.predictionError();
errorStruct.computeError(pd_px1, px1, 'testSignificance', 0);
ref.errorStruct = errorStruct.errorStruct;            % 1 x 7 struct array
ref.testName = errorStruct.testName;
ref.refName = errorStruct.refName;
ref.groundTruth = errorStruct.groundTruth;

rng(1);
errorStruct.testSignificance();
ref.errorSig_HH = sigExport(errorStruct.errorSig_HH);
ref.errorSig_xWise = sigExport(errorStruct.errorSig_xWise);

% ---------------- cross-check: the method the demo calls ----------------
rng(1);
pe = smm.getPredictionError(xtdc, ppdc, XT_CH_NO, PP_CH_NO);
same = true;
for h = 1:numel(pe.errorStruct)
    same = same && isequal(pe.errorStruct(h).KLD, ref.errorStruct(h).KLD) ...
                && isequal(pe.errorStruct(h).L1_running, ref.errorStruct(h).L1_running);
end
ref.info.inline_matches_getPredictionError = same;
fprintf('inline steps match smm.getPredictionError: %d\n', same);

save(fullfile(outDir, 'demo_pred_ref.mat'), '-struct', 'ref', '-v7');
fprintf('Saved %s\n', fullfile(outDir, 'demo_pred_ref.mat'));

% ---------------- figures: plot(predictionError), as in the demo ----------------
close all;
plot(pe);
figs = findobj('Type', 'figure');
for k = 1:numel(figs)
    f = figs(k);
    saveas(f, fullfile(figDir, sprintf('pred%02d.png', f.Number)));
    try
        fprintf('pred%02d.png : %s\n', f.Number, f.Name);
    end
end
fprintf('Saved %d figures to %s\n', numel(figs), figDir);


% ======================================================================
function s = pxtExport(p)
    s.data          = p.data;
    s.data_x        = p.data_x;
    s.xs            = p.xs;
    s.nEvents       = p.nEvents;
    s.duraMs        = p.duraMs;
    s.nShift        = p.nShift;
    s.zDelay        = p.zDelay;
    s.filterWid     = p.filterWid;
    s.filterStd     = p.filterStd;
    s.stateMapping  = p.stateMapping;
    s.markovMatrix  = p.markovMatrix;
    s.backgroundMkv = p.backgroundMkv;
    s.backgroundPx  = p.backgroundPx;
    s.pxtNames      = p.pxtNames;
end

function out = sigExport(c)
    % testSig2 output: cell of structs. Drop the KW table (cell with text) and keep numbers.
    out = cell(size(c));
    for k = 1:numel(c)
        S = c{k};
        t.errorMetric        = S.errorMetric;
        t.alpha              = S.alpha;
        t.kruskalWallis_pval = S.kruskalWallis_pval;
        t.HxH_multicomp      = S.HxH_multicomp;
        t.bootstrap_mean     = S.bootstrap_mean;
        t.bootstrap_std      = S.bootstrap_std;
        t.confidenceInterval = S.confidenceInterval;
        t.cohensD            = S.cohensD;
        mc = S.multicompare_tbl;
        if istable(mc); mc = table2array(mc); end
        t.multicompare_tbl   = mc;
        st = S.kruskalWallis_stats;
        if isstruct(st)
            t.kw_meanranks = st.meanranks;
            t.kw_sumt      = st.sumt;
            t.kw_n         = st.n;
        end
        out{k} = t;
    end
end
