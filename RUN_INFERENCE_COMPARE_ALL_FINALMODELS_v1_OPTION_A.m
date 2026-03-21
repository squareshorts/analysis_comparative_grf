%% ========================================================================
% RUN_INFERENCE_COMPARE_ALL_FINALMODELS_v1_OPTION_A.m
%
% Objective (single script):
%   (1) Select a folder containing ALL files:
%         FINALMODEL_<MODEL>_ALLDATA.mat
%   (2) Select 1 .csv file for inference (with optional ground-truth vGRF)
%   (3) Run inference for ALL detected models
%   (4) Generate:
%       - Comparative table (metrics + latency) across models
%       - Figure (Option A): ONLY 4 subplots (RF, GRU, best deep rep, RIDGE)
%       - Wide CSV with predictions for all models
%
% CSV Requirements:
%   - P6_RS_acc_x, P6_RS_acc_y, P6_RS_acc_z (as in CFG)
%   - rightTotalForce_N_ (optional; recommended for metrics)
%
% Outputs (in CSV folder):
%   ./INFERENCE_COMPARE_ALLMODELS/
%       - TABLE_compare_models.csv
%       - FIG_optionA_true_vs_pred_STEP_<STEP>.png (600 dpi)
%       - PRED_ALLMODELS_WIDE.csv
%
% Notes:
%   - Pre-processing and windowing use each model's own CFG.
%   - denseInterp is visualization only (metrics computed on sampled t_end points).
% ========================================================================

clear; clc; close all;
rng(42,'twister');

%% -------------------- Style (IEEE/TNSRE-friendly) --------------------
PLOT = struct();
PLOT.SAVE_DPI  = 600;
PLOT.LINE_W    = 1.35;
PLOT.FONT_NAME = 'Times New Roman';
PLOT.FONT_SIZE = 11;
PLOT.DENSE_INTERP_FOR_VIEW = true;   % visualization only
PLOT.DENSE_DT_S = 0.005;             % 5 ms for smooth curves (visualization)
PLOT.SHOW_STEP_MARKERS = false;      % optional
PLOT.MARKER_SIZE = 10;

%% ========================================================================
% STEP A — Select folder with FINALMODEL_*_ALLDATA.mat
% ========================================================================
modelsDir = uigetdir('', 'Select folder containing FINALMODEL_<MODEL>_ALLDATA.mat');
if isequal(modelsDir,0), error('No folder selected.'); end

L = dir(fullfile(modelsDir, 'FINALMODEL_*_ALLDATA.mat'));
if isempty(L)
    error('No FINALMODEL_*_ALLDATA.mat found in: %s', modelsDir);
end

modelFiles = fullfile({L.folder},{L.name});
fprintf('Found %d final models.\n', numel(modelFiles));

% Load all bundles
Bundles = struct('modelName',{},'model',{},'muY',{},'sdY',{},'CFG',{},'file',{});
for i = 1:numel(modelFiles)
    S = load(modelFiles{i});
    if isfield(S,'finalBundle')
        B = S.finalBundle;
    elseif isfield(S,'bundle')
        B = S.bundle;
    else
        warning('File without finalBundle/bundle: %s (skipping)', modelFiles{i});
        continue;
    end

    req = {'modelName','model','muY','sdY','CFG'};
    ok = all(cellfun(@(f) isfield(B,f), req));
    if ~ok
        warning('Incomplete bundle in: %s (skipping)', modelFiles{i});
        continue;
    end

    Bundles(end+1).modelName = string(B.modelName); %#ok<SAGROW>
    Bundles(end).model = B.model;
    Bundles(end).muY   = B.muY;
    Bundles(end).sdY   = B.sdY;
    Bundles(end).CFG   = B.CFG;
    Bundles(end).file  = string(modelFiles{i});
end

if isempty(Bundles), error('No valid bundles loaded.'); end

% Sort by model name
[~,ord] = sort([Bundles.modelName]);
Bundles = Bundles(ord);

fprintf('Loaded models:\n');
for i = 1:numel(Bundles)
    fprintf('  - %s\n', Bundles(i).modelName);
end

%% ========================================================================
% STEP B — Select CSV for inference
% ========================================================================
[csvName, csvPath] = uigetfile('*.csv', 'Select CSV for inference (model comparison)');
if isequal(csvName,0), error('No CSV selected.'); end
csvFile = fullfile(csvPath, csvName);

T = readtable(csvFile);
varNames = T.Properties.VariableNames;

% Use the FIRST bundle CFG as nominal reference for column names
CFG0 = Bundles(1).CFG;

assert(ismember(CFG0.colAccX,varNames) && ismember(CFG0.colAccY,varNames) && ismember(CFG0.colAccZ,varNames), ...
    'CSV missing required accelerometer columns.');

ax = T.(CFG0.colAccX); ay = T.(CFG0.colAccY); az = T.(CFG0.colAccZ);
ax = ax(:); ay = ay(:); az = az(:);

hasGRF = ismember(CFG0.colGRF, varNames);
if hasGRF
    yTrueFull = T.(CFG0.colGRF); yTrueFull = yTrueFull(:);
else
    yTrueFull = [];
end

N = min([numel(ax), numel(ay), numel(az), max(1,numel(yTrueFull))]);
ax = ax(1:N); ay = ay(1:N); az = az(1:N);
if hasGRF, yTrueFull = yTrueFull(1:N); end

% Time/fs (heuristic based on CFG0)
[t, fs] = get_time_and_fs(T, varNames, CFG0.timeCandidates, CFG0.fsFallbackHz, N);
fprintf('CSV: %s | estimated fs = %.3f Hz | N=%d\n', csvName, fs, N);

%% ========================================================================
% STEP C — Choose STEP and check CFG consistency
% ========================================================================
allSteps = [];
for i = 1:numel(Bundles)
    if isfield(Bundles(i).CFG,'stepSizes')
        allSteps = [allSteps, Bundles(i).CFG.stepSizes(:).']; %#ok<AGROW>
    end
end
allSteps = unique(allSteps);
STEP = choose_step_interactive(allSteps);
fprintf('Inference with STEP = %d\n', STEP);

warn_cfg_inconsistency(Bundles);

%% ========================================================================
% STEP D — Infer for all models
% ========================================================================
nM = numel(Bundles);

Ypred_all = cell(nM,1);
tEnd_all  = cell(nM,1);
yTrue_all = cell(nM,1);
met_all   = cell(nM,1);
lat_ms    = NaN(nM,1);
nW_all    = NaN(nM,1);

for iM = 1:nM
    B = Bundles(iM);
    CFG = B.CFG;

    % Preprocess (per-model CFG)
    [axf, ayf, azf] = preprocess_acc(ax, ay, az, fs, CFG);
    accMat = [axf ayf azf];

    % Windows
    [Xwin, tEnd, idxEnd] = make_windows_for_inference(accMat, t, CFG.winLenSamples, STEP);
    if isempty(Xwin)
        warning('Model %s: no windows generated (file too short?).', B.modelName);
        Ypred_all{iM} = [];
        tEnd_all{iM}  = [];
        yTrue_all{iM} = [];
        met_all{iM}   = [];
        continue;
    end
    nW_all(iM) = numel(Xwin);

    % Prediction + latency per window
    try, predict_model(char(B.modelName), B.model, Xwin(1)); catch, end % warm-up
    tic;
    yPredN = predict_model(char(B.modelName), B.model, Xwin);
    tInf = toc;
    lat_ms(iM) = (tInf/numel(Xwin))*1000;

    yPred = yPredN * B.sdY + B.muY;

    if hasGRF
        yTrue = yTrueFull(idxEnd);
        met = compute_metrics(yTrue, yPred);
    else
        yTrue = NaN(size(yPred));
        met = [];
    end

    Ypred_all{iM} = yPred(:);
    tEnd_all{iM}  = tEnd(:);
    yTrue_all{iM} = yTrue(:);
    met_all{iM}   = met;

    fprintf('Model %-14s | windows=%d | lat=%.3f ms/win', B.modelName, numel(Xwin), lat_ms(iM));
    if hasGRF
        fprintf(' | RMSE=%.2f | R2=%.3f\n', met.RMSE, met.R2);
    else
        fprintf('\n');
    end
end

%% ========================================================================
% STEP E — Comparative table
% ========================================================================
rows = table();
for iM = 1:nM
    met = met_all{iM};

    if isempty(Ypred_all{iM})
        rows = [rows; table( ...
            Bundles(iM).modelName, nW_all(iM), lat_ms(iM), ...
            NaN, NaN, NaN, NaN, NaN, NaN, ...
            'VariableNames', {'model','nWindows','infer_ms_per_win','RMSE','MAE','p95','R2','MAPE','peakError'})]; %#ok<AGROW>
        continue;
    end

    if hasGRF && ~isempty(met)
        rows = [rows; table( ...
            Bundles(iM).modelName, nW_all(iM), lat_ms(iM), ...
            met.RMSE, met.MAE, met.p95, met.R2, met.MAPE, met.peakError, ...
            'VariableNames', {'model','nWindows','infer_ms_per_win','RMSE','MAE','p95','R2','MAPE','peakError'})]; %#ok<AGROW>
    else
        rows = [rows; table( ...
            Bundles(iM).modelName, nW_all(iM), lat_ms(iM), ...
            NaN, NaN, NaN, NaN, NaN, NaN, ...
            'VariableNames', {'model','nWindows','infer_ms_per_win','RMSE','MAE','p95','R2','MAPE','peakError'})]; %#ok<AGROW>
    end
end

if hasGRF
    rows = sortrows(rows, 'RMSE','ascend');
end

outDir = fullfile(csvPath, 'INFERENCE_COMPARE_ALLMODELS');
if ~exist(outDir,'dir'), mkdir(outDir); end

outTable = fullfile(outDir, 'TABLE_compare_models.csv');
writetable(rows, outTable);
fprintf('\nComparative table saved: %s\n', outTable);

%% ========================================================================
% STEP F — Wide CSV with predictions (aligned to first valid model t_end)
% ========================================================================
refIdx = find(~cellfun(@isempty, tEnd_all), 1, 'first');
if isempty(refIdx)
    warning('No model produced output. Exiting.');
    return;
end

tRef = tEnd_all{refIdx};
yTrueRef = yTrue_all{refIdx};

Wide = table(tRef, yTrueRef, 'VariableNames', {'t_end_s','y_true_N'});

for iM = 1:nM
    if isempty(Ypred_all{iM}), continue; end

    tM = tEnd_all{iM};
    yM = Ypred_all{iM};

    if numel(tM) ~= numel(tRef) || any(abs(tM - tRef) > 1e-9)
        yMr = interp1(tM, yM, tRef, 'pchip', 'extrap');
    else
        yMr = yM;
    end

    colName = matlab.lang.makeValidName("y_pred_" + Bundles(iM).modelName);
    Wide.(colName) = yMr(:);
end

outWide = fullfile(outDir, 'PRED_ALLMODELS_WIDE.csv');
writetable(Wide, outWide);
fprintf('Wide CSV saved: %s\n', outWide);

%% ========================================================================
% STEP G — FIGURE (Option A): 4 subplots VERTICAIS (4 x 1)
% ========================================================================

validIdx = find(~cellfun(@isempty, Ypred_all));
if isempty(validIdx)
    warning('No model produced output. Exiting.');
    return;
end

nameAll = string({Bundles.modelName}).';
fallbackOrderedNames = string(rows.model);

% Preferences (Option A)
prefRF    = "RANDOM_FOREST";
prefGRU   = "GRU";
prefRIDGE = "RIDGE";
deepSet   = ["LSTM","TCN","CNN1D"];

idxRF    = get_idx_by_name(nameAll, validIdx, prefRF);
idxGRU   = get_idx_by_name(nameAll, validIdx, prefGRU);
idxRIDGE = get_idx_by_name(nameAll, validIdx, prefRIDGE);

if isempty(idxRF)
    idxRF = kth_best_valid(1, fallbackOrderedNames, nameAll, validIdx);
end
if isempty(idxGRU)
    idxGRU = kth_best_valid(2, fallbackOrderedNames, nameAll, validIdx);
end

if isempty(idxRIDGE)
    idxRIDGE = kth_best_valid(numel(validIdx), fallbackOrderedNames, nameAll, validIdx);
end

% Select best deep representative
idxDeepCandidates = [];
for d = 1:numel(deepSet)
    j = get_idx_by_name(nameAll, validIdx, deepSet(d));
    if ~isempty(j), idxDeepCandidates(end+1,1) = j; end
end

idxDeep = [];
if ~isempty(idxDeepCandidates) && hasGRF
    rmseDeep = inf(numel(idxDeepCandidates),1);
    for k = 1:numel(idxDeepCandidates)
        nm = Bundles(idxDeepCandidates(k)).modelName;
        r = rows(rows.model==nm,:);
        if ~isempty(r) && isfinite(r.RMSE(1))
            rmseDeep(k) = r.RMSE(1);
        end
    end
    [~,kbest] = min(rmseDeep);
    idxDeep = idxDeepCandidates(kbest);
else
    idxDeep = idxDeepCandidates(1);
end

selIdx = unique([idxRF idxGRU idxDeep idxRIDGE],'stable');
selIdx = selIdx(1:min(4,numel(selIdx)));

fprintf('\n[Option A] Plotting models (vertical layout):\n');
for k = 1:numel(selIdx)
    fprintf('  - %s\n', Bundles(selIdx(k)).modelName);
end

% -------- Vertical figure (4x1) --------
figHeight = 350 * numel(selIdx);   % dynamic height
fig = figure('Color','w','Position',[100 50 1000 figHeight]);

for k = 1:numel(selIdx)

    iM = selIdx(k);
    subplot(numel(selIdx),1,k); hold on; grid on;

    tE = tEnd_all{iM};
    yP = Ypred_all{iM};
    if hasGRF, yT = yTrue_all{iM}; else, yT = []; end

    if PLOT.DENSE_INTERP_FOR_VIEW && numel(tE) >= 4
        tDense = (tE(1):PLOT.DENSE_DT_S:tE(end)).';
        yPd = interp1(tE,yP,tDense,'pchip','extrap');
        plot(tDense,yPd,'-','LineWidth',PLOT.LINE_W);

        if hasGRF && ~isempty(yT)
            yTd = interp1(tE,yT,tDense,'pchip','extrap');
            plot(tDense,yTd,'--','LineWidth',PLOT.LINE_W);
        end
    else
        plot(tE,yP,'-','LineWidth',PLOT.LINE_W);
        if hasGRF && ~isempty(yT)
            plot(tE,yT,'--','LineWidth',PLOT.LINE_W);
        end
    end

    title(display_name(Bundles(iM).modelName), ...
        'FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE);

    set(gca,'FontName',PLOT.FONT_NAME, ...
            'FontSize',PLOT.FONT_SIZE, ...
            'LineWidth',1);

    ylabel('vGRF (N)','FontName',PLOT.FONT_NAME);

    if k == numel(selIdx)
        xlabel('Time (s)','FontName',PLOT.FONT_NAME);
    end

    if hasGRF
        met = met_all{iM};
        if ~isempty(met)
            txt = sprintf('RMSE=%.1f | R^2=%.2f', met.RMSE, met.R2);
            text(0.01,0.03,txt,'Units','normalized', ...
                'FontName',PLOT.FONT_NAME, ...
                'FontSize',PLOT.FONT_SIZE, ...
                'VerticalAlignment','bottom');
        end
    end

    if k==1
        if hasGRF
            legend({'Pred','True'},'Location','best','Box','off');
        else
            legend({'Pred'},'Location','best','Box','off');
        end
    end
end

outFig = fullfile(outDir, sprintf('FIG_optionA_true_vs_pred_STEP_%d_VERTICAL.png', STEP));
exportgraphics(fig,outFig,'Resolution',PLOT.SAVE_DPI);
close(fig);

fprintf('Vertical subplot figure saved: %s\n', outFig);

%% ========================================================================
% LOCAL FUNCTIONS
% ========================================================================

function STEP = choose_step_interactive(stepSizes)
stepSizes = unique(stepSizes(:).');
if isempty(stepSizes)
    STEP = 3; return;
end
if numel(stepSizes)==1
    STEP = stepSizes(1); return;
end
[idx, ok] = listdlg('PromptString','Select STEP for inference:', ...
    'SelectionMode','single', 'ListString', cellstr(string(stepSizes)));
if ok, STEP = stepSizes(idx); else, STEP = stepSizes(1); end
end

function warn_cfg_inconsistency(Bundles)
win = arrayfun(@(b) b.CFG.winLenSamples, Bundles);
cut = arrayfun(@(b) b.CFG.cutoffHz, Bundles);
cau = arrayfun(@(b) b.CFG.useCausalFilter, Bundles);
zsc = arrayfun(@(b) b.CFG.zscoreAccPerFile, Bundles);

if numel(unique(win))>1
    warning('CFG inconsistency: winLenSamples differs across models.');
end
if numel(unique(cut))>1
    warning('CFG inconsistency: cutoffHz differs across models.');
end
if numel(unique(cau))>1
    warning('CFG inconsistency: useCausalFilter differs across models.');
end
if numel(unique(zsc))>1
    warning('CFG inconsistency: zscoreAccPerFile differs across models.');
end
end

function [t, fs] = get_time_and_fs(T, varNames, candidates, fsFallback, N)
[colTime, okTime] = resolve_any_time(varNames, candidates);
if okTime
    t = T.(colTime); t = t(:); t = t(1:N);
    dt = diff(t);
    dt = dt(isfinite(dt) & dt>0);
    if numel(dt) >= 10
        fs = 1/median(dt);
    else
        fs = fsFallback;
    end
else
    fs = fsFallback;
    t = (0:N-1).'/fs;
end
end

function [axf, ayf, azf] = preprocess_acc(ax, ay, az, fs, CFG)
if fs <= 2*CFG.cutoffHz
    error('fs=%.2f Hz too low for cutoff=%.2f Hz. Adjust cutoff/fs.', fs, CFG.cutoffHz);
end
[b,a] = butter(CFG.filterOrder, CFG.cutoffHz/(fs/2), 'low');

if CFG.useCausalFilter
    axf = filter(b,a,ax);
    ayf = filter(b,a,ay);
    azf = filter(b,a,az);
else
    axf = filtfilt(b,a,ax);
    ayf = filtfilt(b,a,ay);
    azf = filtfilt(b,a,az);
end

if CFG.zscoreAccPerFile
    axf = safe_zscore(axf);
    ayf = safe_zscore(ayf);
    azf = safe_zscore(azf);
end
end

function [Xwin, tEnd, idxEnd] = make_windows_for_inference(accMat, t, winLen, STEP)
N = size(accMat,1);
lastStart = N - winLen;
if lastStart < 1
    Xwin = {}; tEnd = []; idxEnd = []; return;
end
nW = numel(1:STEP:lastStart);
Xwin = cell(nW,1);
tEnd = zeros(nW,1);
idxEnd = zeros(nW,1);

c = 0;
for st = 1:STEP:lastStart
    c = c+1;
    winAcc = accMat(st:st+winLen-1, :);
    Xwin{c} = winAcc.';     % (3 x winLen)
    idxEnd(c) = st+winLen-1;
    tEnd(c) = t(idxEnd(c));
end
end

function [colName, ok] = resolve_any_time(varNames, candidates)
colName = ''; ok = false;
for k = 1:numel(candidates)
    if any(strcmp(varNames, candidates{k}))
        colName = candidates{k};
        ok = true;
        return;
    end
end
end

function z = safe_zscore(x)
mu = mean(x,'omitnan');
sd = std(x,0,'omitnan');
if ~isfinite(sd) || sd < 1e-12
    z = x - mu;
else
    z = (x - mu)/sd;
end
end

function Ypred = predict_model(modelName, model, Xtest)
switch upper(modelName)

    case 'NAIVE'
        Ypred = repmat(model.meanValue, numel(Xtest), 1);

    case {'RIDGE','BOOSTING'}
        Xmat = cell2mat(cellfun(@(x) x(:)', Xtest, 'UniformOutput', false));
        Ypred = predict(model, Xmat);

    case 'RANDOM_FOREST'
        Xmat = cell2mat(cellfun(@(x) x(:)', Xtest, 'UniformOutput', false));
        Ypred = predict(model, Xmat);
        Ypred = Ypred(:);

    case 'ARIMAX'
        XfeatTest = cellfun(@(x) mean(x,2)', Xtest, 'UniformOutput', false);
        XfeatTest = cell2mat(XfeatTest);
        nTest = size(XfeatTest,1);
        Ypred = forecast(model.estMdl, nTest, ...
            'Y0', model.Y0, ...
            'X0', model.X0, ...
            'XF', XfeatTest);

    otherwise
        Ypred = predict(model, Xtest);
        Ypred = Ypred(:);
end
end

function M = compute_metrics(yTrue, yPred)
yTrue = yTrue(:); yPred = yPred(:);
finiteMask = isfinite(yTrue) & isfinite(yPred);
yTrue = yTrue(finiteMask);
yPred = yPred(finiteMask);

if isempty(yTrue)
    M.RMSE = NaN;
    M.MAE  = NaN;
    M.R2   = NaN;
    M.MAPE = NaN;
    M.p95 = NaN;
    M.peakError = NaN;
    return;
end

e = yPred - yTrue;

M.RMSE = sqrt(mean(e.^2,'omitnan'));
M.MAE  = mean(abs(e),'omitnan');

den = sum((yTrue-mean(yTrue,'omitnan')).^2,'omitnan');
num = sum(e.^2,'omitnan');
if den < 1e-12
    M.R2 = NaN;
else
    M.R2 = 1 - num/den;
end

% MAPE é instável próximo de zero (regiões sem contato no vGRF).
% Calcula apenas em região "ativa" para evitar inflação numérica.
thr = max(1e-3, 0.05*prctile(abs(yTrue),95));
maskActive = abs(yTrue) >= thr;
if any(maskActive)
    M.MAPE = mean(abs(e(maskActive))./abs(yTrue(maskActive)),'omitnan')*100;
else
    M.MAPE = NaN;
end

M.p95 = prctile(abs(e),95);

[~,iT] = max(yTrue);
[~,iP] = max(yPred);
M.peakError = abs(yPred(iP) - yTrue(iT));
end

function idx = get_idx_by_name(nameAll, validIdx, nm)
idx = find(nameAll==nm & ismember((1:numel(nameAll))', validIdx), 1, 'first');
end

function idx = kth_best_valid(k, orderedNames, nameAll, validIdx)
idx = [];
if isempty(orderedNames)
    if k <= numel(validIdx), idx = validIdx(k); else, idx = validIdx(1); end
    return;
end
c = 0;
for ii = 1:numel(orderedNames)
    nm = orderedNames(ii);
    j = find(nameAll==nm,1,'first');
    if ~isempty(j) && ismember(j, validIdx)
        c = c+1;
        if c==k
            idx = j;
            return;
        end
    end
end
idx = validIdx(1);
end

function s = display_name(nm)
if nm == "RANDOM_FOREST"
    s = "RF";
else
    s = char(nm);
end
end
