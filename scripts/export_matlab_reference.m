%% export_matlab_reference.m
% Run this in MATLAB to export intermediate values of sdoAnalysis_demo.m for
% verifying the Python port, number for number.
%
% USAGE (in MATLAB):
%   1) addpath(genpath('<repo>/matlab_source/sat-master'))
%   2) cd('<repo>/scripts')
%   3) export_matlab_reference
%   -> writes <repo>/reference/demo_ref.mat  (and demo_ref_allpairs.mat if enabled)
%   -> writes MATLAB figures as PNGs to <repo>/reference/matlab_figs/
%
% Copy the 'reference' folder back into the Python repo.
% Nothing in sat-master is modified. Uses the same parameters as sdoAnalysis_demo.m.

clear; close all;

% ---------------- settings ----------------
XT_CH_NO = 6;   % VE        (as in sdoAnalysis_demo.m)
PP_CH_NO = 4;   % channel17_unit3
EXPORT_ALL_PAIRS = true;   % full 11 x 13 compute (several minutes); set false to skip
EXPORT_FIGS      = true;
rng(0);                    % reproducible MATLAB-side shuffles

here    = fileparts(mfilename('fullpath'));
repo    = fileparts(here);
demoDir = fullfile(repo, 'matlab_source', 'sat-master', 'demoData');
outDir  = fullfile(repo, 'reference');
figDir  = fullfile(outDir, 'matlab_figs');
if ~exist(outDir, 'dir'); mkdir(outDir); end
if ~exist(figDir, 'dir'); mkdir(figDir); end

% ---------------- load (as the demo) ----------------
xtData0 = load(fullfile(demoDir, 'example_xtData.mat'));
ppData0 = load(fullfile(demoDir, 'example_ppData.mat'));
xtf = fields(xtData0); ppf = fields(ppData0);
xtData = xtData0.(xtf{1});
ppData = ppData0.(ppf{1});

ref = struct();
ref.info.XT_CH_NO = XT_CH_NO;
ref.info.PP_CH_NO = PP_CH_NO;
ref.info.matlab_version = version;
ref.info.created = datestr(now);

%% ===== Milestone 1: import =====
xtdc = xtDataCell();
xtdc.import(xtData);
ref.m1.xt_nTrials       = xtdc.nTrials;
ref.m1.xt_nChannels     = xtdc.nChannels;
ref.m1.xt_sensor        = xtdc.sensor;
ref.m1.xt_fs            = xtdc.fs;
ref.m1.xt_trTimeLen     = xtdc.trTimeLen;
ref.m1.channelAmpMax    = xtdc.channelAmpMax;
ref.m1.channelAmpMin    = xtdc.channelAmpMin;

ppdc = ppDataCell();
ppdc.import(ppData);
ref.m1.pp_nTrials       = ppdc.nTrials;
ref.m1.pp_nChannels     = ppdc.nChannels;
ref.m1.pp_sensor        = ppdc.sensor;
ref.m1.pp_fs            = ppdc.fs;
ref.m1.pp_trTimeLen     = ppdc.trTimeLen;
ref.m1.nTrialEvents     = ppdc.nTrialEvents;

%% ===== Milestone 2: state mapping =====
xtdc.dataField = 'envelope';
xtdc.mapMethod = 'log';
xtdc.nBins     = 20;
xtdc = xtdc.discretize();

nCh = xtdc.nChannels; nTr = xtdc.nTrials;
ref.m2.signalLevels = zeros(nCh, xtdc.nBins + 1);     % after clipping (+-inf ends)
ref.m2.signalLevels_unclipped = zeros(nCh, xtdc.nBins + 1);
for ch = 1:nCh
    ref.m2.signalLevels(ch,:) = xtdc.data{1,1}(ch).signalLevels;
    ref.m2.signalLevels_unclipped(ch,:) = pxTools.getXtSignalLevels( ...
        max(xtdc.channelAmpMax(ch,:)), min(xtdc.channelAmpMin(ch,:)), xtdc.nBins, xtdc.mapMethod);
end
ref.m2.stateSignal_ch = cell(1, nTr);                 % demo channel, every trial
for tr = 1:nTr
    ref.m2.stateSignal_ch{tr} = xtdc.data{1,tr}(XT_CH_NO).stateSignal;
end

%% ===== Milestone 3: observed px, sdo3, STIRPD for the demo pair =====
fs = xtdc.fs;
N_PTS = 10 * fs / 1000;   % px1DuraMs*SIG_FACTOR (used for BOTH px0 and px1 in sdoMultiMat.compute)
ref.m3.N_PTS = N_PTS;

% observed (spike-triggered) distributions, smoothing [1,1] as populateSDOArray3 default
[px0c, px1c, ix0c, ix1c] = pxTools.getTrialwisePxt(xtdc.data, ppdc.data, ...
    1:nTr, XT_CH_NO, PP_CH_NO, ...
    'xtDataField', 'envelope', 'ppDataField', 'times', ...
    'pxNPoints', [N_PTS, N_PTS], 'pxFilter', [1, 1], 'pxShift', 1, 'pxDelay', 0);
% same, but without smoothing (isolates the smoothing step)
[px0n, px1n] = pxTools.getTrialwisePxt(xtdc.data, ppdc.data, ...
    1:nTr, XT_CH_NO, PP_CH_NO, ...
    'xtDataField', 'envelope', 'ppDataField', 'times', ...
    'pxNPoints', [N_PTS, N_PTS], 'pxFilter', [0, 0], 'pxShift', 1, 'pxDelay', 0);

ref.m3.px0 = cell(1,nTr);  ref.m3.px1 = cell(1,nTr);
ref.m3.px0_nofilt = cell(1,nTr); ref.m3.px1_nofilt = cell(1,nTr);
ref.m3.ix0 = cell(1,nTr);  ref.m3.ix1 = cell(1,nTr);
ref.m3.trL = cell(1,nTr);  ref.m3.trJ = cell(1,nTr);
for tr = 1:nTr
    ref.m3.px0{tr} = px0c{1,tr}{XT_CH_NO, PP_CH_NO};
    ref.m3.px1{tr} = px1c{1,tr}{XT_CH_NO, PP_CH_NO};
    ref.m3.px0_nofilt{tr} = px0n{1,tr}{XT_CH_NO, PP_CH_NO};
    ref.m3.px1_nofilt{tr} = px1n{1,tr}{XT_CH_NO, PP_CH_NO};
    ref.m3.ix0{tr} = ix0c{1,tr}{XT_CH_NO, PP_CH_NO};
    ref.m3.ix1{tr} = ix1c{1,tr}{XT_CH_NO, PP_CH_NO};
    if ~isempty(ref.m3.px0{tr})
        [ref.m3.trL{tr}, ref.m3.trJ{tr}] = SAT.compute.sdo3(ref.m3.px0{tr}, ref.m3.px1{tr}, 0, rescale=false);
    end
end

% Full populateSDOArray3 run on the single pair (includes STIRPD, background, shuffles)
ppdc.shuffle;                                          % as in the demo (1000 ISI shuffles)
xt1 = xtdc.subsample(1:nTr, XT_CH_NO);
pp1 = ppdc.subsample(1:nTr, PP_CH_NO);
sdoPair = SAT.compute.populateSDOArray3(xt1, pp1, ...
    'px0nPoints', N_PTS, 'px1nPoints', N_PTS, 'pxShift', 1, 'pxDelay', 0, 'method', 'original');
ref.m3.sdos      = sdoPair(1).sdos{1};
ref.m3.sdosJoint = sdoPair(1).sdosJoint{1};
ref.m3.stirpd    = sdoPair(1).stirpd{1};
ref.m3.nEvents   = sdoPair(1).stats{1}.nEvents;
ref.m3.levels    = sdoPair(1).levels;

%% ===== Milestone 4: background =====
ref.m4.bkgrndSDO_sub        = sdoPair(1).bkgrndSDO;       % default: randi subsample to 10000/trial
ref.m4.bkgrndJointSDO_sub   = sdoPair(1).bkgrndJointSDO;
sdoAll = SAT.compute.populateSDOArray3(xt1, pp1, ...
    'px0nPoints', N_PTS, 'px1nPoints', N_PTS, 'pxShift', 1, 'pxDelay', 0, 'method', 'original', ...
    'maxBackgroundDraws', inf);                           % deterministic: all samples
ref.m4.bkgrndSDO_all        = sdoAll(1).bkgrndSDO;
ref.m4.bkgrndJointSDO_all   = sdoAll(1).bkgrndJointSDO;

%% ===== Milestone 5: shuffles and stats =====
ref.m5.shuffle_times = cell(1, nTr);                      % MATLAB's shuffled spike times (optional exact test)
for tr = 1:nTr
    ref.m5.shuffle_times{tr} = ppdc.data{1,tr}(PP_CH_NO).shuffle;
end
sh = sdoPair(1).shuffles{1};
ref.m5.SDOShuff             = sh.SDOShuff;
ref.m5.SDOJointShuff        = sh.SDOJointShuff;
ref.m5.SDOShuff_mean        = sh.SDOShuff_mean;
ref.m5.SDOShuff_std         = sh.SDOShuff_std;
ref.m5.SDOJointShuff_mean   = sh.SDOJointShuff_mean;
ref.m5.SDOJointShuff_std    = sh.SDOJointShuff_std;
try
    sdoStat = SAT.compute.performStats(sdoPair);
    sdoStat = SAT.compute.testStatSig(sdoStat, 0.05, false);
    ref.m5.stats = sdoStat(1).stats{1};
catch err
    warning('stats export failed: %s', err.message);
end

save(fullfile(outDir, 'demo_ref.mat'), '-struct', 'ref', '-v7');
fprintf('Saved %s\n', fullfile(outDir, 'demo_ref.mat'));

%% ===== Milestone 6: all pairs (as smm.compute in the demo) =====
if EXPORT_ALL_PAIRS
    smm = sdoMultiMat();
    smm.compute(xtdc, ppdc);
    allp = struct();
    allp.signalType  = {smm.sdoStruct.signalType};
    allp.neuronNames = smm.sdoStruct(1).neuronNames;
    nX = smm.nXtChannels; nP = smm.nPpChannels; nB = xtdc.nBins;
    allp.sdos           = zeros(nB, nB, nX, nP);
    allp.sdosJoint      = zeros(nB, nB, nX, nP);
    allp.shuffMean      = zeros(nB, nB, nX, nP);
    allp.shuffStd       = zeros(nB, nB, nX, nP);
    allp.stirpd         = zeros(nB, 2*N_PTS, nX, nP);
    allp.bkgrndSDO      = zeros(nB, nB, nX);
    allp.bkgrndJointSDO = zeros(nB, nB, nX);
    for m = 1:nX
        allp.bkgrndSDO(:,:,m)      = smm.sdoStruct(m).bkgrndSDO;
        allp.bkgrndJointSDO(:,:,m) = smm.sdoStruct(m).bkgrndJointSDO;
        for u = 1:nP
            allp.sdos(:,:,m,u)      = smm.sdoStruct(m).sdos{u};
            allp.sdosJoint(:,:,m,u) = smm.sdoStruct(m).sdosJoint{u};
            allp.shuffMean(:,:,m,u) = smm.sdoStruct(m).shuffles{u}.SDOShuff_mean;
            allp.shuffStd(:,:,m,u)  = smm.sdoStruct(m).shuffles{u}.SDOShuff_std;
            allp.stirpd(:,:,m,u)    = smm.sdoStruct(m).stirpd{u};
        end
    end
    save(fullfile(outDir, 'demo_ref_allpairs.mat'), '-struct', 'allp', '-v7');
    fprintf('Saved %s\n', fullfile(outDir, 'demo_ref_allpairs.mat'));

    if EXPORT_FIGS
        close all;
        try
            smm.plot(XT_CH_NO, PP_CH_NO);
        catch err
            warning('smm.plot failed: %s', err.message);
        end
        figs = findall(groot, 'Type', 'figure');
        for k = 1:numel(figs)
            f = figs(k);
            saveas(f, fullfile(figDir, sprintf('fig%02d.png', f.Number)));
        end
        fprintf('Saved %d figures to %s\n', numel(figs), figDir);
    end
end
