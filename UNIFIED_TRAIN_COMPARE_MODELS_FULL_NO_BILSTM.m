%% ========================================================================
% UNIFIED_TRAIN_COMPARE_GRf_FROM_ACC_STEP_PIPELINE_v1_NO_BILSTM.m
%
% Estudo IEEE: Qualidade, custo-benefício, acurácia e robustez na predição de GRF
% a partir de acelerômetros (perna direita) usando múltiplos modelos.
%
% DADOS (colunas obrigatórias no CSV):
%   - P6_RS_acc_x, P6_RS_acc_y, P6_RS_acc_z   (acc perna direita)
%   - rightTotalForce_N_                      (GRF / vGRF)
%
% MODELOS INCLUÍDOS (sem BiLSTM):
%   - NAIVE
%   - RIDGE (regressão linear com regularização ridge)
%   - ARIMAX (regARIMA) com regressoras exógenas simples extraídas da janela
%   - RANDOM_FOREST (TreeBagger)
%   - BOOSTING (LSBoost)
%   - LSTM
%   - GRU
%   - TCN (convolução 1D causal)
%   - CNN1D (convolução 1D simples)
%
% SAÍDAS:
%   - DATA_STEP1_dataset.mat        (dataset janelado + metadados)
%   - SPLIT_STEP1.mat               (partições LOSO ou GroupKFold)
%   - TABLE_all_models_fold_metrics.csv
%   - TABLE_all_models_trial_metrics.csv
%   - TABLE_robustness.csv
%   - RMSE_matrix_friedman.csv      (matriz para Friedman)
%   - STATS_friedman_kendallW.txt   (p-valor + Kendall W)
%   - INFERENCE_BUNDLE_<MODEL>_FOLD_<k>.mat (bundles por fold)
%   - FINALMODEL_<MODEL>_ALLDATA.mat (modelo final treinado com todos os dados)
%
% Observações:
%   - Particionamento por sujeito (LOSO) evita vazamento por janelas correlacionadas.
%   - Normalização do alvo (GRF) é feita usando APENAS treino por fold.
%   - Robustez: ruído (SNR), rotação, ablação de eixo, oclusão temporal (teste apenas).
%
% ========================================================================

clear; clc; close all;
rng(42,'twister');

%% ========================================================================
% PASSO 0 — CONFIGURAÇÕES
% ========================================================================
CFG = struct();

% Seleciona pasta com CSVs
CFG.dataFolder = uigetdir('', 'PASSO 0: Selecione a pasta com arquivos CSV');
if isequal(CFG.dataFolder,0), error('Nenhuma pasta selecionada.'); end

% Preset de sensor de entrada
%   - 'TIBIAL_RIGHT': colunas tibiais do dataset original (default)
%   - 'LUMBAR': colunas lombares (útil para transfer/domain adaptation)
CFG.sensorPreset = 'TIBIAL_RIGHT';
presetOptions = {'TIBIAL_RIGHT','LUMBAR'};
[idxPreset, okPreset] = listdlg( ...
    'PromptString','Selecione o preset de sensor de entrada:', ...
    'SelectionMode','single', ...
    'ListString', presetOptions, ...
    'InitialValue', 1);
if okPreset && ~isempty(idxPreset)
    CFG.sensorPreset = presetOptions{idxPreset};
end

switch upper(CFG.sensorPreset)
    case 'LUMBAR'
        CFG.colAccX = 'P6_LS_acc_x';
        CFG.colAccY = 'P6_LS_acc_y';
        CFG.colAccZ = 'P6_LS_acc_z';
        CFG.colAccXCandidates = {'P6_LS_acc_x','P6_RS_acc_x','accX_g','accX','accX_counts'};
        CFG.colAccYCandidates = {'P6_LS_acc_y','P6_RS_acc_y','accY_g','accY','accY_counts'};
        CFG.colAccZCandidates = {'P6_LS_acc_z','P6_RS_acc_z','accZ_g','accZ','accZ_counts'};

    otherwise
        CFG.sensorPreset = 'TIBIAL_RIGHT';
        CFG.colAccX = 'P6_RS_acc_x';
        CFG.colAccY = 'P6_RS_acc_y';
        CFG.colAccZ = 'P6_RS_acc_z';
        CFG.colAccXCandidates = {'P6_RS_acc_x','P6_LS_acc_x','accX_g','accX','accX_counts'};
        CFG.colAccYCandidates = {'P6_RS_acc_y','P6_LS_acc_y','accY_g','accY','accY_counts'};
        CFG.colAccZCandidates = {'P6_RS_acc_z','P6_LS_acc_z','accZ_g','accZ','accZ_counts'};
end

% Coluna alvo (vGRF)
CFG.colGRF  = 'rightTotalForce_N_';
CFG.colGRFCandidates = {'rightTotalForce_N_','vGRF','vgrf','GRFz','Fz'};

% Saída
CFG.outFolder = fullfile(CFG.dataFolder, ...
    sprintf('RESULTS_UNIFIED_COMPARE_v1_%s', upper(CFG.sensorPreset)));
if ~exist(CFG.outFolder,'dir'), mkdir(CFG.outFolder); end

% Coluna tempo (opcional)
CFG.timeCandidates = {'t','time','Time','timestamp','Timestamp','t_s','time_s'};

% Pré-processamento
CFG.cutoffHz        = 10;
CFG.filterOrder     = 4;
CFG.useCausalFilter = true;   % true: filter (causal) | false: filtfilt (zero-phase)
CFG.zscoreAccPerFile = true;

% Amostragem
CFG.fsFallbackHz    = 100;    % se não houver coluna tempo

% Janelamento
CFG.winLenSamples   = 30;     % compatível com seus scripts
CFG.stepSizes       = [1 3 5];% ajuste conforme estudo (ex.: só [3])

% Split
CFG.splitMode       = 'LOSO'; % 'LOSO' ou 'GroupKFold'
CFG.K               = 5;

% Modelos (SEM BiLSTM)
CFG.models = { ...
    'NAIVE', ...
    'RIDGE', ...
    'ARIMAX', ...
    'RANDOM_FOREST', ...
    'BOOSTING', ...
    'LSTM', ...
    'GRU', ...
    'TCN', ...
    'CNN1D'};

% Robustez
CFG.robustTests = {'SNR20','SNR10','ROT15','ABL_Z','OCC_FINAL'};

save(fullfile(CFG.outFolder,'CFG.mat'), 'CFG');

%% ========================================================================
% PASSO 1 — CARREGAR CSVs, PRÉ-PROCESSAR, JANELAR, GERAR META
% ========================================================================
L = dir(fullfile(CFG.dataFolder,'*.csv'));
if isempty(L), error('Nenhum .csv encontrado na pasta selecionada.'); end
files = fullfile({L.folder},{L.name});
fprintf('PASSO 1: Encontrados %d CSVs.\n', numel(files));

allX = {};
allY = [];
metaRows = {};

for iFile = 1:numel(files)
    f = files{iFile};

    try
        T = readtable(f);
    catch ME
        warning('Falha ao ler %s (%s). Pulando.', f, ME.message);
        continue;
    end

    varNames = T.Properties.VariableNames;

    [colAccX, okX] = resolve_first_available(varNames, CFG.colAccXCandidates);
    [colAccY, okY] = resolve_first_available(varNames, CFG.colAccYCandidates);
    [colAccZ, okZ] = resolve_first_available(varNames, CFG.colAccZCandidates);
    [colGRF,  okG] = resolve_first_available(varNames, CFG.colGRFCandidates);

    if ~(okX && okY && okZ && okG)
        warning('Arquivo %s sem colunas requeridas (acc/grf) para preset %s. Pulando.', ...
            f, CFG.sensorPreset);
        continue;
    end

    ax = T.(colAccX); ay = T.(colAccY); az = T.(colAccZ);
    grf = T.(colGRF);

    ax = ax(:); ay = ay(:); az = az(:); grf = grf(:);

    N = min([numel(ax), numel(ay), numel(az), numel(grf)]);
    ax = ax(1:N); ay = ay(1:N); az = az(1:N); grf = grf(1:N);

    % fs por arquivo (se houver tempo)
    [colTime, okTime] = resolve_any_time(varNames, CFG.timeCandidates);
    if okTime
        t = T.(colTime); t = t(:); t = t(1:N);
        dt = diff(t);
        dt = dt(isfinite(dt) & dt>0);
        if numel(dt) >= 10
            fs = 1/median(dt);
        else
            fs = CFG.fsFallbackHz;
        end
    else
        fs = CFG.fsFallbackHz;
    end

    % Filtro passa-baixa
    if fs <= 2*CFG.cutoffHz
        warning('fs=%.2f baixo para cutoff=%.2f em %s. Ajuste cutoff/fs. Pulando.', fs, CFG.cutoffHz, f);
        continue;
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

    accMat = [axf ayf azf]; % (N x 3)

    % IDs por nome (Pxx)
    [subjId, trialId] = parse_ids_from_filename(f);

    % Janelar em todos os STEPs
    for s = 1:numel(CFG.stepSizes)
        STEP = CFG.stepSizes(s);

        lastStart = N - CFG.winLenSamples;
        for st = 1:STEP:lastStart
            winAcc = accMat(st:st+CFG.winLenSamples-1, :); % (winLen x 3)
            y      = grf(st+CFG.winLenSamples-1);          % target no fim

            allX{end+1,1} = winAcc.'; %#ok<SAGROW> % (3 x winLen)
            allY(end+1,1) = y; %#ok<SAGROW>

            metaRows(end+1,:) = { ...
                subjId, trialId, string(f), ...
                fs, CFG.cutoffHz, CFG.useCausalFilter, ...
                CFG.winLenSamples, STEP, st, (st+CFG.winLenSamples-1) ...
            }; %#ok<SAGROW>
        end
    end
end

if isempty(allX), error('Nenhuma janela gerada. Verifique dados/colunas.'); end

META = cell2table(metaRows, 'VariableNames', { ...
    'subject','trial','file','fs','cutoffHz','causalFilter', ...
    'winLen','STEP','startIdx','endIdx'});

DATA = struct();
DATA.X = allX;
DATA.Y = allY;
DATA.META = META;
DATA.CFG = CFG;

save(fullfile(CFG.outFolder,'DATA_STEP1_dataset.mat'), 'DATA', '-v7.3');
writetable(META, fullfile(CFG.outFolder,'META_STEP1_windows.csv'));

fprintf('PASSO 1: Janelas geradas = %d | sujeitos = %d\n', numel(allX), numel(unique(META.subject)));

%% ========================================================================
% PASSO 2 — SPLIT POR SUJEITO (LOSO ou GroupKFold)
% ========================================================================
split = make_group_split(DATA.META.subject, CFG.splitMode, CFG.K, 42);
save(fullfile(CFG.outFolder,'SPLIT_STEP1.mat'), 'split');
fprintf('PASSO 2: Split pronto (%s), folds = %d\n', split.mode, split.nFolds);

%% ========================================================================
% PASSO 3 — TREINAMENTO POR FOLD + MÉTRICAS + BUNDLES PARA INFERÊNCIA
% ========================================================================
RESULTS_fold = table();
RESULTS_trial = table();

for f = 1:split.nFolds

    idxTrain = split.trainIdx{f};
    idxTest  = split.testIdx{f};

    Xtrain = DATA.X(idxTrain);
    Ytrain = DATA.Y(idxTrain);
    Xtest  = DATA.X(idxTest);
    Ytest  = DATA.Y(idxTest);

    % Normaliza Y apenas com treino
    muY = mean(Ytrain,'omitnan');
    sdY = std(Ytrain,0,'omitnan');
    if ~isfinite(sdY) || sdY < 1e-12, sdY = 1; end

    YtrainN = (Ytrain - muY)/sdY;

    for m = 1:numel(CFG.models)
        modelName = CFG.models{m};
        fprintf('\nPASSO 3: Fold %d/%d | Modelo: %s\n', f, split.nFolds, modelName);

        % Treino
        tTrain = tic;
        model = train_model(modelName, Xtrain, YtrainN);
        trainTime_s = toc(tTrain);

        % Inferência (latência por janela)
        % warm-up
        try
            predict_model(modelName, model, Xtest(1));
        catch
        end
        tInf = tic;
        YpredN = predict_model(modelName, model, Xtest);
        inferTime_s = toc(tInf);
        inferTime_ms_per_win = (inferTime_s / numel(Xtest))*1000;

        % Desnormaliza
        Ypred = YpredN * sdY + muY;

        % Métricas fold
        metrics = compute_metrics(Ytest, Ypred);
        metrics.fold = f;
        metrics.model = string(modelName);
        metrics.trainTime_s = trainTime_s;
        metrics.inferTime_ms_per_win = inferTime_ms_per_win;

        % Complexidade (apenas para redes)
        [nParams, okParams] = try_count_params(modelName, model);
        if okParams
            metrics.nParams = nParams;
        else
            metrics.nParams = NaN;
        end

        RESULTS_fold = [RESULTS_fold; struct2table(metrics)]; %#ok<AGROW>

        % Métricas trial-level (por arquivo)
        Ttrial = compute_trial_level_table(DATA, idxTest, Ytest, Ypred, modelName, f);
        RESULTS_trial = [RESULTS_trial; Ttrial]; %#ok<AGROW>

        % Bundle para inferência futura (por fold)
        bundle = struct();
        bundle.modelName = modelName;
        bundle.model = model;
        bundle.muY = muY;
        bundle.sdY = sdY;
        bundle.CFG = CFG;

        save(fullfile(CFG.outFolder, ...
            sprintf('INFERENCE_BUNDLE_%s_FOLD_%d.mat', modelName, f)), ...
            'bundle','-v7.3');
    end
end

writetable(RESULTS_fold,  fullfile(CFG.outFolder,'TABLE_all_models_fold_metrics.csv'));
writetable(RESULTS_trial, fullfile(CFG.outFolder,'TABLE_all_models_trial_metrics.csv'));

fprintf('\nPASSO 3: Tabelas salvas em %s\n', CFG.outFolder);

%% ========================================================================
% PASSO 4 — ROBUSTEZ (teste no conjunto de TESTE de cada fold)
% ========================================================================
ROBUST = table();

for f = 1:split.nFolds

    idxTrain = split.trainIdx{f}; %#ok<NASGU>
    idxTest  = split.testIdx{f};

    Xtest = DATA.X(idxTest);
    Ytest = DATA.Y(idxTest);

    for m = 1:numel(CFG.models)
        modelName = CFG.models{m};

        % Carrega bundle do fold para garantir reprodutibilidade
        B = load(fullfile(CFG.outFolder, sprintf('INFERENCE_BUNDLE_%s_FOLD_%d.mat',modelName,f)));
        bundle = B.bundle;

        % Baseline
        YpredBaseN = predict_model(modelName, bundle.model, Xtest);
        YpredBase  = YpredBaseN * bundle.sdY + bundle.muY;
        metBase = compute_metrics(Ytest, YpredBase);

        for r = 1:numel(CFG.robustTests)
            stressName = CFG.robustTests{r};
            Xstress = apply_stress(Xtest, stressName);

            YpredStressN = predict_model(modelName, bundle.model, Xstress);
            YpredStress  = YpredStressN * bundle.sdY + bundle.muY;

            metS = compute_metrics(Ytest, YpredStress);

            deltaRMSE = metS.RMSE - metBase.RMSE;
            RI = deltaRMSE / max(metBase.RMSE, 1e-12);

            ROBUST = [ROBUST; table( ...
                f, string(modelName), string(stressName), ...
                metBase.RMSE, metS.RMSE, deltaRMSE, RI, ...
                metS.MAE, metS.p95, metS.R2)]; %#ok<AGROW>
        end
    end
end

ROBUST.Properties.VariableNames = { ...
    'fold','model','stress', ...
    'RMSE_base','RMSE_stress','DeltaRMSE','RI', ...
    'MAE_stress','p95_stress','R2_stress'};

writetable(ROBUST, fullfile(CFG.outFolder,'TABLE_robustness.csv'));
fprintf('PASSO 4: Robustez salva.\n');

%% ========================================================================
% PASSO 5 — FRIEDMAN + KENDALL W (sobre RMSE por fold)
% ========================================================================
modelsU = unique(RESULTS_fold.model);
foldsU  = unique(RESULTS_fold.fold);

RMSEmat = NaN(numel(foldsU), numel(modelsU));
for i = 1:numel(foldsU)
    for j = 1:numel(modelsU)
        idx = RESULTS_fold.fold==foldsU(i) & RESULTS_fold.model==modelsU(j);
        if any(idx)
            RMSEmat(i,j) = mean(RESULTS_fold.RMSE(idx));
        end
    end
end

% remove folds incompletos
keep = all(isfinite(RMSEmat),2);
RMSEmat2 = RMSEmat(keep,:);
if size(RMSEmat2,1) < 2
    warning('PASSO 5: poucos folds válidos para Friedman.');
else
    [p,tbl,~] = friedman(RMSEmat2,1,'off');

    chi2 = tbl{2,5};
    N = size(RMSEmat2,1);
    k = size(RMSEmat2,2);
    KendallsW = chi2 / (N*(k-1));

    writematrix(RMSEmat2, fullfile(CFG.outFolder,'RMSE_matrix_friedman.csv'));

    fid = fopen(fullfile(CFG.outFolder,'STATS_friedman_kendallW.txt'),'w');
    fprintf(fid,'Friedman p-value: %.10f\n', p);
    fprintf(fid,'Kendall''s W: %.6f\n', KendallsW);
    fprintf(fid,'N folds: %d | k models: %d\n', N, k);
    fclose(fid);

    fprintf('PASSO 5: Friedman p=%.6g | Kendall W=%.4f\n', p, KendallsW);
end

%% ========================================================================
% PASSO 6 — TREINO FINAL (ALL DATA) + SALVAR MODELO PARA DEPLOY
% ========================================================================
Xall = DATA.X;
Yall = DATA.Y;

muYall = mean(Yall,'omitnan');
sdYall = std(Yall,0,'omitnan');
if ~isfinite(sdYall) || sdYall < 1e-12, sdYall = 1; end
YallN = (Yall - muYall)/sdYall;

for m = 1:numel(CFG.models)
    modelName = CFG.models{m};
    fprintf('PASSO 6: Treinando modelo final (ALLDATA): %s\n', modelName);

    modelFinal = train_model(modelName, Xall, YallN);

    finalBundle = struct();
    finalBundle.modelName = modelName;
    finalBundle.model = modelFinal;
    finalBundle.muY = muYall;
    finalBundle.sdY = sdYall;
    finalBundle.CFG = CFG;

    save(fullfile(CFG.outFolder, sprintf('FINALMODEL_%s_ALLDATA.mat',modelName)), ...
        'finalBundle','-v7.3');
end

fprintf('\nFINAL: Tudo salvo em: %s\n', CFG.outFolder);

%% ========================================================================
% FUNÇÕES LOCAIS
% ========================================================================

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

function z = safe_zscore(x)
mu = mean(x,'omitnan');
sd = std(x,0,'omitnan');
if ~isfinite(sd) || sd < 1e-12
    z = x - mu;
else
    z = (x - mu)/sd;
end
end

function [subjId, trialId] = parse_ids_from_filename(fullpath)
[~,name,~] = fileparts(fullpath);
m1 = regexp(name,'(P\d{2})','match','once');
if isempty(m1)
    tok = regexp(name,'(\d+)','tokens','once');
    if ~isempty(tok)
        m1 = "S" + string(tok{1});
    else
        m1 = "SUBJ_" + string(name);
    end
end
% trial heurístico: tudo depois do sujeito
trialId = string(name);
subjId = string(m1);
end

function split = make_group_split(groupLabels, mode, K, seed)
rng(seed,'twister');
groups = unique(string(groupLabels));
nG = numel(groups);

split = struct();
split.mode = upper(mode);
split.groups = groups;

switch upper(mode)
    case 'LOSO'
        split.nFolds = nG;
        split.trainIdx = cell(nG,1);
        split.testIdx  = cell(nG,1);

        for f = 1:nG
            gTest = groups(f);
            testMask  = (string(groupLabels) == gTest);
            trainMask = ~testMask;
            split.trainIdx{f} = find(trainMask);
            split.testIdx{f}  = find(testMask);
        end

    case 'GROUPKFOLD'
        if nG < K
            error('GroupKFold: grupos (%d) < K (%d).', nG, K);
        end
        perm = randperm(nG);
        groupsShuf = groups(perm);
        foldOfGroup = zeros(nG,1);
        for i = 1:nG
            foldOfGroup(i) = mod(i-1,K)+1;
        end

        split.nFolds = K;
        split.trainIdx = cell(K,1);
        split.testIdx  = cell(K,1);

        for f = 1:K
            gTest = groupsShuf(foldOfGroup==f);
            testMask = ismember(string(groupLabels), gTest);
            trainMask = ~testMask;
            split.trainIdx{f} = find(trainMask);
            split.testIdx{f}  = find(testMask);
        end
    otherwise
        error('splitMode inválido: %s', mode);
end
end

function model = train_model(modelName, Xtrain, Ytrain)
switch upper(modelName)

    case 'NAIVE'
        model.meanValue = mean(Ytrain,'omitnan');

    case 'RIDGE'
        Xmat = cell2mat(cellfun(@(x) x(:)', Xtrain, 'UniformOutput', false));
        model = fitrlinear(Xmat, Ytrain, ...
            'Learner','leastsquares', ...
            'Regularization','ridge');

    case 'ARIMAX'
    % Regressoras exógenas simples: média por eixo (3 features por janela)
    XfeatTrain = cellfun(@(x) mean(x,2)', Xtrain, 'UniformOutput', false);
    XfeatTrain = cell2mat(XfeatTrain); % (Ntrain x 3)

    baseMdl = regARIMA('ARLags',1:2);  % você pode ajustar p,q conforme necessário
    estMdl  = estimate(baseMdl, Ytrain, 'X', XfeatTrain, 'Display','off');

    model = struct();
    model.estMdl = estMdl;
    model.Y0 = Ytrain;        % série passada (treino) como presample
    model.X0 = XfeatTrain;    % regressoras passadas (treino) como presample

    case 'RANDOM_FOREST'
        Xmat = cell2mat(cellfun(@(x) x(:)', Xtrain, 'UniformOutput', false));
        model = TreeBagger(200, Xmat, Ytrain, ...
            'Method','regression', 'OOBPrediction','off');

    case 'BOOSTING'
        Xmat = cell2mat(cellfun(@(x) x(:)', Xtrain, 'UniformOutput', false));
        model = fitrensemble(Xmat, Ytrain, ...
            'Method','LSBoost', ...
            'NumLearningCycles',200);

    otherwise
        model = train_deep_model(modelName, Xtrain, Ytrain);
end
end

function model = train_deep_model(modelName, Xtrain, Ytrain)

inputSize = size(Xtrain{1},1);   % número de features (3 eixos)
seqLen    = size(Xtrain{1},2);   % comprimento temporal (ex.: 30)

switch upper(modelName)

    case 'LSTM'
        layers = [
            sequenceInputLayer(inputSize,'MinLength',seqLen)
            lstmLayer(64,'OutputMode','last')
            fullyConnectedLayer(1)
            regressionLayer];

    case 'GRU'
        layers = [
            sequenceInputLayer(inputSize,'MinLength',seqLen)
            gruLayer(64,'OutputMode','last')
            fullyConnectedLayer(1)
            regressionLayer];

    case 'TCN'
        layers = [
            sequenceInputLayer(inputSize,'MinLength',seqLen)
            convolution1dLayer(3,64,'Padding','causal')
            reluLayer
            convolution1dLayer(3,64,'Padding','causal')
            reluLayer
            globalAveragePooling1dLayer
            fullyConnectedLayer(1)
            regressionLayer];

    case 'CNN1D'
        layers = [
            sequenceInputLayer(inputSize,'MinLength',seqLen)

            convolution1dLayer(5,32,'Padding','same')
            reluLayer
            maxPooling1dLayer(2,'Stride',2)    % agora a validação passa (MinLength >= 2)

            convolution1dLayer(3,64,'Padding','same')
            reluLayer

            globalAveragePooling1dLayer
            fullyConnectedLayer(1)
            regressionLayer];

    otherwise
        error('Modelo DL não suportado: %s', modelName);
end

% Defesa: garantir alvo como vetor coluna double
Ytrain = double(Ytrain(:));

opts = trainingOptions('adam', ...
    'MaxEpochs', 40, ...
    'MiniBatchSize', 128, ...
    'Shuffle','every-epoch', ...
    'Verbose', false);

model = trainNetwork(Xtrain, Ytrain, layers, opts);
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
    XfeatTest = cell2mat(XfeatTest); % (Ntest x 3)

    nTest = size(XfeatTest,1);

    % Previsão fora-da-amostra: precisa XF quando há exógenas
    Ypred = forecast(model.estMdl, nTest, ...
        'Y0', model.Y0, ...
        'X0', model.X0, ...
        'XF', XfeatTest);

    otherwise
        % DL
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
    M.peakTimingError_ms = NaN;
    M.activeRMSE = NaN;
    M.stanceRMSE = NaN;
    M.truePeak = NaN;
    M.predPeak = NaN;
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

% erro de pico (no domínio temporal)
[~,iT] = max(yTrue);
[~,iP] = max(yPred);
M.truePeak = yTrue(iT);
M.predPeak = yPred(iP);
M.peakError = abs(yPred(iP) - yTrue(iT));
M.peakTimingError_ms = abs(iP - iT) * 10; % assumindo 100 Hz (10 ms por amostra)

% active force e stance RMSE
if any(maskActive)
    M.activeRMSE = sqrt(mean(e(maskActive).^2, 'omitnan'));
else
    M.activeRMSE = NaN;
end

maskStance = yTrue >= 20; % 20 N limit
if any(maskStance)
    M.stanceRMSE = sqrt(mean(e(maskStance).^2, 'omitnan'));
else
    M.stanceRMSE = NaN;
end

end

function Ttrial = compute_trial_level_table(DATA, idxTest, yTrue, yPred, modelName, fold)
META = DATA.META(idxTest,:);
filesU = unique(META.file);

rows = [];
for i = 1:numel(filesU)
    mask = (META.file == filesU(i));
    yt = yTrue(mask);
    yp = yPred(mask);

    met = compute_metrics(yt, yp);

    rows = [rows; ...
        table(fold, string(modelName), filesU(i), ...
        met.RMSE, met.MAE, met.p95, met.R2, met.MAPE, met.peakError, ...
        met.peakTimingError_ms, met.activeRMSE, met.stanceRMSE, ...
        met.truePeak, met.predPeak)];
end

Ttrial = rows;
Ttrial.Properties.VariableNames = {'fold','model','file','RMSE','MAE','p95','R2','MAPE','peakError','peakTimingError_ms','activeRMSE','stanceRMSE','truePeak','predPeak'};
end

function Xout = apply_stress(Xin, stressType)
Xout = Xin;

switch upper(stressType)

    case 'SNR20'
        Xout = add_noise(Xin, 20);

    case 'SNR10'
        Xout = add_noise(Xin, 10);

    case 'ROT15'
        theta = deg2rad(15);
        R = [cos(theta) -sin(theta) 0;
             sin(theta)  cos(theta) 0;
             0           0          1];
        Xout = cellfun(@(x) R*x, Xin, 'UniformOutput', false);

    case 'ABL_Z'
        Xout = cellfun(@(x) [x(1:2,:); zeros(1,size(x,2))], Xin, 'UniformOutput', false);

    case 'OCC_FINAL'
        k = 5; % últimos k samples zerados
        Xout = cellfun(@(x) [x(:,1:end-k) zeros(size(x,1),k)], Xin, 'UniformOutput', false);

    otherwise
        error('Stress não reconhecido: %s', stressType);
end
end

function Xnoisy = add_noise(Xin, snr_dB)
% Aplica ruído a cada janela preservando formato cell
Xnoisy = Xin;

% estimativa de potência global (para SNR consistente)
Xmat = cell2mat(cellfun(@(x) x(:)', Xin, 'UniformOutput', false));
signalPower = mean(Xmat.^2,'all','omitnan');
noisePower = signalPower / (10^(snr_dB/10));
sigma = sqrt(noisePower);

for i = 1:numel(Xin)
    x = Xin{i};
    Xnoisy{i} = x + sigma*randn(size(x));
end
end

function [nParams, ok] = try_count_params(modelName, model)
ok = false; nParams = NaN;
if ismember(upper(modelName), {'LSTM','GRU','TCN','CNN1D'})
    try
        nParams = count_params_dlnet(model);
        ok = true;
    catch
        ok = false;
    end
end
end

function nParams = count_params_dlnet(net)
nParams = 0;
for i = 1:numel(net.Layers)
    L = net.Layers(i);
    if isprop(L,'Weights') && ~isempty(L.Weights)
        nParams = nParams + numel(L.Weights);
    end
    if isprop(L,'Bias') && ~isempty(L.Bias)
        nParams = nParams + numel(L.Bias);
    end
end
end
