%% ========================================================================
% RUN_INFERENCE_COMPARE_ALL_FINALMODELS_v1.m
%
% Objetivo (script ÚNICO):
%   (1) Selecionar uma pasta contendo TODOS os arquivos:
%         FINALMODEL_<MODEL>_ALLDATA.mat
%   (2) Selecionar 1 arquivo .csv para inferência (com vGRF real opcional)
%   (3) Rodar inferência para TODOS os modelos encontrados
%   (4) Gerar:
%       - Tabela comparativa (métricas + latência) entre modelos
%       - Figura com subplots (1 subplot por modelo): True vs Pred
%       - CSV(s) com predições por modelo (wide e/ou long)
%
% Requisitos (colunas no CSV):
%   - P6_RS_acc_x, P6_RS_acc_y, P6_RS_acc_z
%   - rightTotalForce_N_  (opcional, mas recomendado para comparação)
%
% Saídas (na pasta do CSV):
%   ./INFERENCE_COMPARE_ALLMODELS/
%       - TABLE_compare_models.csv
%       - FIG_subplots_true_vs_pred.png (600 dpi)
%       - PRED_ALLMODELS_WIDE.csv
%
% Observações:
%   - Pré-processamento e janelamento usam CFG do bundle de CADA modelo.
%     (Recomendação científica: garanta CFG consistente entre modelos no treino.)
%   - STEP escolhido interativamente (se múltiplos existirem).
%   - "denseInterp" é APENAS visualização; métricas usam pontos amostrados (t_end).
% ========================================================================

clear; clc; close all;
rng(42,'twister');

%% -------------------- Estilo (IEEE/TNSRE-friendly) --------------------
PLOT = struct();
PLOT.SAVE_DPI  = 600;
PLOT.LINE_W    = 1.35;
PLOT.FONT_NAME = 'Times New Roman';
PLOT.FONT_SIZE = 11;
PLOT.DENSE_INTERP_FOR_VIEW = true;   % apenas visualização
PLOT.DENSE_DT_S = 0.005;             % 5 ms (apenas para curva suave)
PLOT.SHOW_STEP_MARKERS = false;      % opcional
PLOT.MARKER_SIZE = 10;

% Layout subplots
PLOT.MAX_COLS = 3;                   % até 3 colunas de subplots
PLOT.FIG_W = 1400;                   % px
PLOT.FIG_H_PER_ROW = 380;            % px por linha

%% ========================================================================
% PASSO A — Selecionar pasta com FINALMODEL_*_ALLDATA.mat
% ========================================================================
modelsDir = uigetdir('', 'Selecione a pasta contendo FINALMODEL_<MODEL>_ALLDATA.mat');
if isequal(modelsDir,0), error('Nenhuma pasta selecionada.'); end

L = dir(fullfile(modelsDir, 'FINALMODEL_*_ALLDATA.mat'));
if isempty(L)
    error('Nenhum FINALMODEL_*_ALLDATA.mat encontrado em: %s', modelsDir);
end

modelFiles = fullfile({L.folder},{L.name});
fprintf('Encontrados %d modelos finais.\n', numel(modelFiles));

% Carrega todos os bundles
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

if isempty(Bundles), error('Nenhum bundle válido carregado.'); end

% Ordena por nome do modelo
[~,ord] = sort([Bundles.modelName]);
Bundles = Bundles(ord);

fprintf('Modelos carregados:\n');
for i = 1:numel(Bundles)
    fprintf('  - %s\n', Bundles(i).modelName);
end

%% ========================================================================
% PASSO B — Selecionar CSV para inferência
% ========================================================================
[csvName, csvPath] = uigetfile('*.csv', 'Selecione o CSV para inferência (comparação entre modelos)');
if isequal(csvName,0), error('Nenhum CSV selecionado.'); end
csvFile = fullfile(csvPath, csvName);

T = readtable(csvFile);
varNames = T.Properties.VariableNames;

% Usaremos as colunas do PRIMEIRO bundle como referência nominal
CFG0 = Bundles(1).CFG;

assert(ismember(CFG0.colAccX,varNames) && ismember(CFG0.colAccY,varNames) && ismember(CFG0.colAccZ,varNames), ...
    'CSV não contém colunas de acelerômetro exigidas.');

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

% Tempo/fs (usando heurística do CFG0)
[t, fs] = get_time_and_fs(T, varNames, CFG0.timeCandidates, CFG0.fsFallbackHz, N);
fprintf('CSV: %s | fs estimada = %.3f Hz | N=%d\n', csvName, fs, N);

%% ========================================================================
% PASSO C — Definir STEP e checar consistência de CFG
% ========================================================================
% STEP: interativo usando união dos stepSizes disponíveis nos bundles
allSteps = [];
for i = 1:numel(Bundles)
    if isfield(Bundles(i).CFG,'stepSizes')
        allSteps = [allSteps, Bundles(i).CFG.stepSizes(:).']; %#ok<AGROW>
    end
end
allSteps = unique(allSteps);
STEP = choose_step_interactive(allSteps);
fprintf('Inferência com STEP = %d\n', STEP);

% Checagens (fortemente recomendado p/ comparabilidade)
% (não bloqueia execução, mas alerta)
warn_cfg_inconsistency(Bundles);

%% ========================================================================
% PASSO D — Inferir para todos os modelos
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

    % Pré-processamento (usa o CFG do próprio modelo)
    [axf, ayf, azf] = preprocess_acc(ax, ay, az, fs, CFG);
    accMat = [axf ayf azf];

    % Janelas
    [Xwin, tEnd, idxEnd] = make_windows_for_inference(accMat, t, CFG.winLenSamples, STEP);
    if isempty(Xwin)
        warning('Modelo %s: nenhuma janela gerada (arquivo curto?).', B.modelName);
        Ypred_all{iM} = [];
        tEnd_all{iM}  = [];
        yTrue_all{iM} = [];
        met_all{iM}   = [];
        continue;
    end
    nW_all(iM) = numel(Xwin);

    % Predição (latência por janela)
    % warm-up
    try, predict_model(char(B.modelName), B.model, Xwin(1)); catch, end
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

    fprintf('Modelo %-12s | janelas=%d | lat=%.3f ms/win', B.modelName, numel(Xwin), lat_ms(iM));
    if hasGRF
        fprintf(' | RMSE=%.2f | R2=%.3f\n', met.RMSE, met.R2);
    else
        fprintf('\n');
    end
end

%% ========================================================================
% PASSO E — Tabela comparativa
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

% Ordena por RMSE quando possível
if hasGRF
    rows = sortrows(rows, 'RMSE','ascend');
end

% Saída
outDir = fullfile(csvPath, 'INFERENCE_COMPARE_ALLMODELS');
if ~exist(outDir,'dir'), mkdir(outDir); end

outTable = fullfile(outDir, 'TABLE_compare_models.csv');
writetable(rows, outTable);
fprintf('\nTabela comparativa salva em: %s\n', outTable);

%% ========================================================================
% PASSO F — CSV "wide" com predições (alinha pelo t_end do primeiro modelo válido)
% ========================================================================
% Para comparação, tentamos alinhar por tEnd do primeiro modelo com saída.
refIdx = find(~cellfun(@isempty, tEnd_all), 1, 'first');
if isempty(refIdx)
    warning('Nenhum modelo gerou saída. Encerrando.');
    return;
end

tRef = tEnd_all{refIdx};
yTrueRef = yTrue_all{refIdx};

Wide = table(tRef, yTrueRef, 'VariableNames', {'t_end_s','y_true_N'});
for iM = 1:nM
    if isempty(Ypred_all{iM}), continue; end

    % Se tEnd divergir, reamostra a predição do modelo para tRef (pchip)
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
fprintf('CSV wide salvo em: %s\n', outWide);

%% ========================================================================
% PASSO G — Figura: subplots (1 por modelo) True vs Pred
% ========================================================================
validModels = find(~cellfun(@isempty, Ypred_all));
nV = numel(validModels);

nCols = min(PLOT.MAX_COLS, max(1,nV));
nRows = ceil(nV/nCols);

figH = max(420, nRows * PLOT.FIG_H_PER_ROW);
fig = figure('Color','w','Position',[80 80 PLOT.FIG_W figH]);

for k = 1:nV
    iM = validModels(k);
    subplot(nRows, nCols, k); hold on; grid on;

    tE = tEnd_all{iM};
    yP = Ypred_all{iM};

    if hasGRF
        yT = yTrue_all{iM};
    else
        yT = [];
    end

    if PLOT.DENSE_INTERP_FOR_VIEW && numel(tE) >= 4
        tDense = (tE(1):PLOT.DENSE_DT_S:tE(end)).';
        yPd = interp1(tE, yP, tDense, 'pchip','extrap');
        plot(tDense, yPd, '-', 'LineWidth', PLOT.LINE_W);

        if hasGRF && ~isempty(yT)
            yTd = interp1(tE, yT, tDense, 'pchip','extrap');
            plot(tDense, yTd, '--', 'LineWidth', PLOT.LINE_W);
        end
    else
        plot(tE, yP, '-', 'LineWidth', PLOT.LINE_W);
        if hasGRF && ~isempty(yT)
            plot(tE, yT, '--', 'LineWidth', PLOT.LINE_W);
        end
    end

    if PLOT.SHOW_STEP_MARKERS
        scatter(tE, yP, PLOT.MARKER_SIZE, 'filled');
        if hasGRF && ~isempty(yT)
            scatter(tE, yT, PLOT.MARKER_SIZE, 'filled');
        end
    end

    title(sprintf('%s', Bundles(iM).modelName), 'Interpreter','none', ...
        'FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE);
    set(gca,'FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE,'LineWidth',1);

    if k > (nRows-1)*nCols
        xlabel('Time (s)','FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE);
    end
    ylabel('vGRF (N)','FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE);

    if hasGRF
        met = met_all{iM};
        if ~isempty(met)
            txt = sprintf('RMSE=%.1f | R^2=%.2f', met.RMSE, met.R2);
            text(0.01,0.02,txt,'Units','normalized', ...
                'FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE, ...
                'VerticalAlignment','bottom');
        end
    end
end

% legenda global simples (coloca na última subplot se houver GRF)
if hasGRF
    subplot(nRows, nCols, min(nV, nRows*nCols));
    legend({'Pred','True'}, 'Location','best','Box','off');
else
    subplot(nRows, nCols, min(nV, nRows*nCols));
    legend({'Pred'}, 'Location','best','Box','off');
end

sgtitle(sprintf('True vs Pred per Model | STEP=%d | %s', STEP, csvName), ...
    'Interpreter','none','FontName',PLOT.FONT_NAME,'FontSize',PLOT.FONT_SIZE);

outFig = fullfile(outDir, sprintf('FIG_subplots_true_vs_pred_STEP_%d.png', STEP));
exportgraphics(fig, outFig, 'Resolution', PLOT.SAVE_DPI);
close(fig);

fprintf('Figura (subplots) salva em: %s\n', outFig);
fprintf('\nFINAL: Comparação entre modelos concluída. Saídas em: %s\n', outDir);

%% ========================================================================
% FUNÇÕES LOCAIS
% ========================================================================

function STEP = choose_step_interactive(stepSizes)
stepSizes = unique(stepSizes(:).');
if isempty(stepSizes)
    STEP = 3; return;
end
if numel(stepSizes)==1
    STEP = stepSizes(1); return;
end
[idx, ok] = listdlg('PromptString','Selecione STEP para inferência:', ...
    'SelectionMode','single', 'ListString', cellstr(string(stepSizes)));
if ok, STEP = stepSizes(idx); else, STEP = stepSizes(1); end
end

function warn_cfg_inconsistency(Bundles)
% Alerta se winLen/cutoff/causal/zscore divergem entre modelos (comparação fica enviesada)
win = arrayfun(@(b) b.CFG.winLenSamples, Bundles);
cut = arrayfun(@(b) b.CFG.cutoffHz, Bundles);
cau = arrayfun(@(b) b.CFG.useCausalFilter, Bundles);
zsc = arrayfun(@(b) b.CFG.zscoreAccPerFile, Bundles);

if numel(unique(win))>1
    warning('CFG inconsistente: winLenSamples difere entre modelos.');
end
if numel(unique(cut))>1
    warning('CFG inconsistente: cutoffHz difere entre modelos.');
end
if numel(unique(cau))>1
    warning('CFG inconsistente: useCausalFilter difere entre modelos.');
end
if numel(unique(zsc))>1
    warning('CFG inconsistente: zscoreAccPerFile difere entre modelos.');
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
    error('fs=%.2f Hz baixo para cutoff=%.2f Hz. Ajuste cutoff/fs.', fs, CFG.cutoffHz);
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
