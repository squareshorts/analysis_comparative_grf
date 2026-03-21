%% ========================================================================
% RUN_TRANSFER_LUMBAR_PARKINSON_BATCH_v1.m
%
% Objetivo:
%   Executar inferência em lote (sem ground-truth) para TODOS os modelos
%   finais (FINALMODEL_*_ALLDATA.mat) em TODOS os CSVs de uma pasta
%   (ex.: coorte de Parkinson com IMU lombar preparada).
%
% Entradas:
%   - Pasta com FINALMODEL_*_ALLDATA.mat
%   - Pasta com CSVs de inferência (ex.: data_prepared_lumbar)
%
% Saídas:
%   - TRANSFER_BATCH_RESULTS/TABLE_transfer_file_model_summary.csv
%   - TRANSFER_BATCH_RESULTS/TABLE_transfer_model_summary.csv
%   - TRANSFER_BATCH_RESULTS/TRANSFER_report.md
%   - TRANSFER_BATCH_RESULTS/PREDICTIONS_WIDE/<arquivo>_predictions_wide.csv
%
% Observação importante:
%   Este script NÃO calcula acurácia (RMSE/R2), pois o dataset-alvo não
%   contém vGRF de referência. As saídas são descritivas e de latência.
% ========================================================================

clear; clc; close all;
rng(42,'twister');

%% -------------------- Configuração --------------------
CFG = struct();
CFG.modelsDir = fullfile(pwd,'RESULTS_UNIFIED_COMPARE_v1_LUMBAR'); % preferir modelos lombares
CFG.dataDir   = fullfile(pwd,'data_prepared_lumbar');
CFG.step      = 3;
CFG.saveWidePerFile = true;
CFG.writeMarkdownReport = true;

if ~exist(CFG.modelsDir,'dir') || isempty(dir(fullfile(CFG.modelsDir,'FINALMODEL_*_ALLDATA.mat')))
    CFG.modelsDir = uigetdir('', 'Selecione a pasta com FINALMODEL_*_ALLDATA.mat');
end
if isequal(CFG.modelsDir,0) || ~exist(CFG.modelsDir,'dir')
    error('Pasta de modelos inválida.');
end

if ~exist(CFG.dataDir,'dir')
    CFG.dataDir = uigetdir('', 'Selecione a pasta com CSVs para transferência');
end
if isequal(CFG.dataDir,0) || ~exist(CFG.dataDir,'dir')
    error('Pasta de dados inválida.');
end

CFG.outDir = fullfile(CFG.dataDir, 'TRANSFER_BATCH_RESULTS');
if ~exist(CFG.outDir,'dir'), mkdir(CFG.outDir); end
predDir = fullfile(CFG.outDir, 'PREDICTIONS_WIDE');
if ~exist(predDir,'dir'), mkdir(predDir); end

%% -------------------- Carrega modelos --------------------
L = dir(fullfile(CFG.modelsDir, 'FINALMODEL_*_ALLDATA.mat'));
if isempty(L)
    error('Nenhum FINALMODEL_*_ALLDATA.mat encontrado em: %s', CFG.modelsDir);
end
modelFiles = fullfile({L.folder},{L.name});

Bundles = struct('modelName',{},'model',{},'muY',{},'sdY',{},'CFG',{},'file',{});
for i = 1:numel(modelFiles)
    S = load(modelFiles{i});
    if isfield(S,'finalBundle')
        B = S.finalBundle;
    elseif isfield(S,'bundle')
        B = S.bundle;
    else
        warning('Arquivo sem finalBundle/bundle: %s (pulando)', modelFiles{i});
        continue;
    end

    req = {'modelName','model','muY','sdY','CFG'};
    ok = all(cellfun(@(f) isfield(B,f), req));
    if ~ok
        warning('Bundle incompleto em: %s (pulando)', modelFiles{i});
        continue;
    end

    Bundles(end+1).modelName = string(B.modelName); %#ok<SAGROW>
    Bundles(end).model = B.model;
    Bundles(end).muY   = B.muY;
    Bundles(end).sdY   = B.sdY;
    Bundles(end).CFG   = B.CFG;
    Bundles(end).file  = string(modelFiles{i});
end

if isempty(Bundles)
    error('Nenhum bundle válido carregado.');
end

[~,ord] = sort([Bundles.modelName]);
Bundles = Bundles(ord);

fprintf('Modelos carregados (%d):\n', numel(Bundles));
for i = 1:numel(Bundles)
    fprintf('  - %s\n', Bundles(i).modelName);
end

%% -------------------- Lista CSVs --------------------
C = dir(fullfile(CFG.dataDir, '*.csv'));
if isempty(C)
    error('Nenhum CSV encontrado em: %s', CFG.dataDir);
end
csvFiles = fullfile({C.folder},{C.name});
fprintf('Arquivos alvo encontrados: %d\n', numel(csvFiles));

%% -------------------- Inferência em lote --------------------
Rows = table();

for iF = 1:numel(csvFiles)
    csvFile = csvFiles{iF};
    [~,baseName,~] = fileparts(csvFile);
    fprintf('\n[Arquivo %d/%d] %s\n', iF, numel(csvFiles), baseName);

    try
        T = readtable(csvFile);
    catch ME
        warning('Falha ao ler %s (%s). Pulando arquivo.', csvFile, ME.message);
        continue;
    end

    varNames = T.Properties.VariableNames;
    perFilePred = struct('model',{},'tEnd',{},'yPred',{});

    for iM = 1:numel(Bundles)
        B = Bundles(iM);
        mName = string(B.modelName);
        mCFG  = B.CFG;

        [colX, colY, colZ, okCols] = resolve_acc_columns(varNames, mCFG);
        if ~okCols
            warning('Arquivo %s | modelo %s: colunas de acc não encontradas. Pulando.', ...
                baseName, mName);
            continue;
        end

        ax = T.(colX); ay = T.(colY); az = T.(colZ);
        ax = ax(:); ay = ay(:); az = az(:);

        N = min([numel(ax), numel(ay), numel(az), height(T)]);
        if N < max(5, mCFG.winLenSamples)
            warning('Arquivo %s | modelo %s: muito curto para janelamento. Pulando.', ...
                baseName, mName);
            continue;
        end

        ax = ax(1:N); ay = ay(1:N); az = az(1:N);
        [t, fs] = get_time_and_fs(T, varNames, get_time_candidates(mCFG), get_fs_fallback(mCFG), N);

        try
            [axf, ayf, azf] = preprocess_acc(ax, ay, az, fs, mCFG);
        catch ME
            warning('Arquivo %s | modelo %s: preprocess falhou (%s).', baseName, mName, ME.message);
            continue;
        end

        accMat = [axf ayf azf];
        [Xwin, tEnd, ~] = make_windows_for_inference(accMat, t, mCFG.winLenSamples, CFG.step);

        if isempty(Xwin)
            warning('Arquivo %s | modelo %s: nenhuma janela gerada.', baseName, mName);
            continue;
        end

        try
            predict_model(char(mName), B.model, Xwin(1)); % warm-up
        catch
        end

        tic;
        yPredN = predict_model(char(mName), B.model, Xwin);
        tInf = toc;

        yPred = yPredN * B.sdY + B.muY;
        yPred = yPred(:);

        S = summarize_pred(yPred);
        inferMsPerWin = (tInf/numel(Xwin))*1000;

        Rows = [Rows; table( ...
            string(baseName), mName, CFG.step, N, fs, numel(Xwin), inferMsPerWin, ...
            S.mean, S.std, S.p05, S.p50, S.p95, S.minv, S.maxv, S.nInvalid, ...
            string(colX), string(colY), string(colZ), ...
            'VariableNames', { ...
                'file','model','STEP','nSamples','fs_est_hz','nWindows','infer_ms_per_win', ...
                'pred_mean_N','pred_std_N','pred_p05_N','pred_p50_N','pred_p95_N','pred_min_N','pred_max_N', ...
                'nInvalidPred','colAccX_used','colAccY_used','colAccZ_used'})]; %#ok<AGROW>

        perFilePred(end+1).model = mName; %#ok<SAGROW>
        perFilePred(end).tEnd = tEnd(:);
        perFilePred(end).yPred = yPred(:);

        fprintf('  %-14s windows=%5d | lat=%.4f ms/win | p95=%.2f N\n', ...
            char(mName), numel(Xwin), inferMsPerWin, S.p95);
    end

    % salva predições wide por arquivo
    if CFG.saveWidePerFile && ~isempty(perFilePred)
        ref = 1;
        tRef = perFilePred(ref).tEnd;
        W = table(tRef, 'VariableNames', {'t_end_s'});

        for k = 1:numel(perFilePred)
            tM = perFilePred(k).tEnd;
            yM = perFilePred(k).yPred;
            if numel(tM) ~= numel(tRef) || any(abs(tM - tRef) > 1e-9)
                yMr = interp1(tM, yM, tRef, 'pchip', 'extrap');
            else
                yMr = yM;
            end
            colName = matlab.lang.makeValidName("y_pred_" + perFilePred(k).model);
            W.(colName) = yMr;
        end

        outWide = fullfile(predDir, sprintf('%s_predictions_wide.csv', baseName));
        writetable(W, outWide);
    end
end

if isempty(Rows)
    error('Nenhuma saída de inferência foi gerada. Verifique modelos/colunas/dados.');
end

Rows = sortrows(Rows, {'file','model'});
outFileModel = fullfile(CFG.outDir, 'TABLE_transfer_file_model_summary.csv');
writetable(Rows, outFileModel);

%% -------------------- Resumo por modelo --------------------
modelsU = unique(Rows.model, 'stable');
ModelSummary = table();

for i = 1:numel(modelsU)
    m = modelsU(i);
    idx = Rows.model == m;

    nFiles = sum(idx);
    latMean = mean(Rows.infer_ms_per_win(idx), 'omitnan');
    latStd  = std(Rows.infer_ms_per_win(idx), 0, 'omitnan');

    nWmean  = mean(Rows.nWindows(idx), 'omitnan');

    p95mean = mean(Rows.pred_p95_N(idx), 'omitnan');
    p05mean = mean(Rows.pred_p05_N(idx), 'omitnan');
    dynSpan = mean(Rows.pred_p95_N(idx) - Rows.pred_p05_N(idx), 'omitnan');

    predStdMean = mean(Rows.pred_std_N(idx), 'omitnan');
    invalidPct = 100 * sum(Rows.nInvalidPred(idx), 'omitnan') / max(sum(Rows.nWindows(idx), 'omitnan'), 1);

    ModelSummary = [ModelSummary; table( ...
        m, nFiles, nWmean, latMean, latStd, predStdMean, p05mean, p95mean, dynSpan, invalidPct, ...
        'VariableNames', {'model','nFiles','mean_nWindows','infer_ms_per_win_mean','infer_ms_per_win_std', ...
                          'pred_std_mean_N','pred_p05_mean_N','pred_p95_mean_N','pred_dynamic_span_mean_N', ...
                          'invalid_pred_pct'})]; %#ok<AGROW>
end

ModelSummary = sortrows(ModelSummary, 'infer_ms_per_win_mean', 'ascend');
outModel = fullfile(CFG.outDir, 'TABLE_transfer_model_summary.csv');
writetable(ModelSummary, outModel);

%% -------------------- Report MD --------------------
if CFG.writeMarkdownReport
    outMd = fullfile(CFG.outDir, 'TRANSFER_report.md');
    write_transfer_report_md(outMd, CFG, Rows, ModelSummary, Bundles);
end

fprintf('\n[OK] Resumo por arquivo/modelo: %s\n', outFileModel);
fprintf('[OK] Resumo agregado por modelo: %s\n', outModel);
if CFG.writeMarkdownReport
    fprintf('[OK] Relatório: %s\n', outMd);
end
fprintf('[OK] Predições wide por arquivo em: %s\n', predDir);

%% ========================================================================
% FUNÇÕES LOCAIS
% ========================================================================

function [colX, colY, colZ, ok] = resolve_acc_columns(varNames, mCFG)
colX = ''; colY = ''; colZ = ''; ok = false;

expX = get_field_or_default(mCFG, 'colAccX', 'P6_RS_acc_x');
expY = get_field_or_default(mCFG, 'colAccY', 'P6_RS_acc_y');
expZ = get_field_or_default(mCFG, 'colAccZ', 'P6_RS_acc_z');

candX = unique([string(expX), "P6_RS_acc_x", "P6_LS_acc_x", "accX_g", "accX", "accX_counts"], 'stable');
candY = unique([string(expY), "P6_RS_acc_y", "P6_LS_acc_y", "accY_g", "accY", "accY_counts"], 'stable');
candZ = unique([string(expZ), "P6_RS_acc_z", "P6_LS_acc_z", "accZ_g", "accZ", "accZ_counts"], 'stable');

[colX, okX] = resolve_first_available(varNames, cellstr(candX));
[colY, okY] = resolve_first_available(varNames, cellstr(candY));
[colZ, okZ] = resolve_first_available(varNames, cellstr(candZ));

ok = okX && okY && okZ;
end

function v = get_field_or_default(S, fieldName, defaultVal)
if isfield(S, fieldName)
    v = S.(fieldName);
else
    v = defaultVal;
end
end

function tc = get_time_candidates(mCFG)
if isfield(mCFG,'timeCandidates') && ~isempty(mCFG.timeCandidates)
    tc = mCFG.timeCandidates;
else
    tc = {'t','time','Time','timestamp','Timestamp','t_s','time_s'};
end
end

function fs = get_fs_fallback(mCFG)
if isfield(mCFG,'fsFallbackHz') && ~isempty(mCFG.fsFallbackHz)
    fs = mCFG.fsFallbackHz;
else
    fs = 100;
end
end

function [colName, ok] = resolve_first_available(varNames, candidates)
colName = ''; ok = false;
for k = 1:numel(candidates)
    if any(strcmp(varNames, candidates{k}))
        colName = candidates{k};
        ok = true;
        return;
    end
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

function [axf, ayf, azf] = preprocess_acc(ax, ay, az, fs, CFG)
if fs <= 2*CFG.cutoffHz
    error('fs=%.2f Hz muito baixo para cutoff=%.2f Hz', fs, CFG.cutoffHz);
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

function z = safe_zscore(x)
mu = mean(x,'omitnan');
sd = std(x,0,'omitnan');
if ~isfinite(sd) || sd < 1e-12
    z = x - mu;
else
    z = (x - mu)/sd;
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
    Xwin{c} = winAcc.';
    idxEnd(c) = st+winLen-1;
    tEnd(c) = t(idxEnd(c));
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

function S = summarize_pred(y)
y = y(:);
finiteMask = isfinite(y);
yf = y(finiteMask);

if isempty(yf)
    S.mean = NaN;
    S.std  = NaN;
    S.p05  = NaN;
    S.p50  = NaN;
    S.p95  = NaN;
    S.minv = NaN;
    S.maxv = NaN;
    S.nInvalid = numel(y);
    return;
end

S.mean = mean(yf,'omitnan');
S.std  = std(yf,0,'omitnan');
S.p05  = prctile(yf,5);
S.p50  = prctile(yf,50);
S.p95  = prctile(yf,95);
S.minv = min(yf);
S.maxv = max(yf);
S.nInvalid = sum(~finiteMask);
end

function write_transfer_report_md(outMd, CFG, Rows, ModelSummary, Bundles)
fid = fopen(outMd,'w');
if fid < 0
    warning('Não foi possível escrever %s', outMd);
    return;
end

fprintf(fid, '# Transfer Report (Lumbar/Parkinson Batch)\n\n');
fprintf(fid, 'Generated by: RUN_TRANSFER_LUMBAR_PARKINSON_BATCH_v1.m\n\n');
fprintf(fid, '- Data folder: `%s`\n', CFG.dataDir);
fprintf(fid, '- Models folder: `%s`\n', CFG.modelsDir);
fprintf(fid, '- Step: `%d`\n', CFG.step);
fprintf(fid, '- Files processed: `%d`\n', numel(unique(Rows.file)));
fprintf(fid, '- Models with output: `%d`\n\n', numel(unique(Rows.model)));

fprintf(fid, '## Important\n\n');
fprintf(fid, 'This report is descriptive only (no RMSE/R2), because target vGRF is not available in the transfer dataset.\n\n');

fprintf(fid, '## Model Summary\n\n');
fprintf(fid, '| Model | nFiles | Latency mean (ms/win) | Latency std | Pred std mean (N) | P05 mean (N) | P95 mean (N) | Dynamic span mean (N) |\n');
fprintf(fid, '|---|---:|---:|---:|---:|---:|---:|---:|\n');

for i = 1:height(ModelSummary)
    fprintf(fid, '| %s | %d | %.4f | %.4f | %.2f | %.2f | %.2f | %.2f |\n', ...
        char(ModelSummary.model(i)), ...
        ModelSummary.nFiles(i), ...
        ModelSummary.infer_ms_per_win_mean(i), ...
        ModelSummary.infer_ms_per_win_std(i), ...
        ModelSummary.pred_std_mean_N(i), ...
        ModelSummary.pred_p05_mean_N(i), ...
        ModelSummary.pred_p95_mean_N(i), ...
        ModelSummary.pred_dynamic_span_mean_N(i));
end

fprintf(fid, '\n## Loaded Models\n\n');
for i = 1:numel(Bundles)
    fprintf(fid, '- %s\n', char(Bundles(i).modelName));
end

fclose(fid);
end
