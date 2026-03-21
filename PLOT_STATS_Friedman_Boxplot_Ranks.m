%% ========================================================================
% PLOT_STATS_Friedman_Boxplot_Ranks.m
%
% Purpose:
%   (1) Boxplot of RMSE per model (each dot = one fold, LOSO)
%   (2) Mean ranks from Friedman test (visual support for Kendall's W)
%
% Required input:
%   - TABLE_all_models_fold_metrics.csv
%       must contain columns: model, RMSE
%
% Optional (if present, helps identify folds):
%   - fold identifier column, e.g.: fold, subject, test_subject, heldout_subject
%
% Output:
%   ./figs/
%     - stats_rmse_boxplot.png (600 dpi)
%     - stats_rmse_boxplot.pdf (vector)
%     - stats_friedman_meanranks.png (600 dpi)
%     - stats_friedman_meanranks.pdf (vector)
%
% Notes:
%   - Uses MATLAB 'friedman' (Statistics and Machine Learning Toolbox)
%   - If folds cannot be inferred, the script still makes the boxplot,
%     but Friedman ranks require matching folds across models.
% ========================================================================

clear; clc; close all;
rng(42,'twister');

SAVE_DPI  = 600;
FONT_NAME = 'Times New Roman';
FONT_SIZE = 10;

%% -------------------- Select CSV --------------------
[file, path] = uigetfile({'*.csv','CSV files (*.csv)'}, ...
    'Select TABLE_all_models_fold_metrics.csv');
if isequal(file,0), error('No file selected.'); end
csvPath = fullfile(path, file);

T = readtable(csvPath);

% Required columns
reqCols = {'model','RMSE'};
for i = 1:numel(reqCols)
    if ~ismember(reqCols{i}, T.Properties.VariableNames)
        error('Missing required column: %s', reqCols{i});
    end
end

% Normalize model to string
if ~isstring(T.model)
    T.model = string(T.model);
end

% Optional: abbreviate labels only for plotting
model_display = T.model;
model_display(model_display=="RANDOM_FOREST") = "RF";

%% -------------------- Output directory --------------------
outDir = fullfile(path,'figs');
if ~exist(outDir,'dir'), mkdir(outDir); end

%% ========================================================================
% (1) BOX PLOT: RMSE per model (fold-level points)
% ========================================================================
fig1 = figure('Color','w');
set(fig1,'Units','pixels','Position',[100 100 900 380]);

% Grouping
[G, modelCats] = findgroups(model_display);
rmse = T.RMSE;

% Sort models by median RMSE (improves readability)
medRMSE = splitapply(@median, rmse, G);
[~, ord] = sort(medRMSE, 'ascend');
modelCats_sorted = modelCats(ord);

% Re-map groups to sorted order
[~, loc] = ismember(model_display, modelCats_sorted);
G2 = loc;

boxplot(rmse, G2, 'Labels', cellstr(modelCats_sorted), ...
    'Whisker', 1.5, 'Symbol', '');

hold on; grid on;

% Overlay fold points with jitter (black dots)
n = numel(rmse);
x = G2 + (rand(n,1)-0.5)*0.18;
plot(x, rmse, '.', 'MarkerSize', 10);

set(gca,'FontName',FONT_NAME,'FontSize',FONT_SIZE);
ylabel('RMSE (N)','FontName',FONT_NAME);
xlabel('Model','FontName',FONT_NAME);

% Improve layout for IEEE single-column figure
xtickangle(0);
set(gca,'TickDir','out','Box','off');

% Export
png1 = fullfile(outDir,'stats_rmse_boxplot.png');
pdf1 = fullfile(outDir,'stats_rmse_boxplot.pdf');
exportgraphics(fig1, png1, 'Resolution', SAVE_DPI);
exportgraphics(fig1, pdf1, 'ContentType','vector');

fprintf('Saved:\n- %s\n- %s\n', png1, pdf1);

%% ========================================================================
% (2) FRIEDMAN MEAN RANKS (requires fold alignment across models)
% ========================================================================

% Try to identify fold ID column automatically
foldColCandidates = {'fold','Fold','subject','Subject','test_subject', ...
                     'heldout_subject','heldout','testSubj','Pxx','subject_id'};

foldCol = "";
for k = 1:numel(foldColCandidates)
    if ismember(foldColCandidates{k}, T.Properties.VariableNames)
        foldCol = foldColCandidates{k};
        break;
    end
end

if foldCol == ""
    warning(['No fold identifier column was found. ' ...
             'Boxplot was generated, but Friedman ranks plot will be skipped. ' ...
             'Add a fold column (e.g., subject/test_subject) to enable ranks.']);
    return;
end

% Ensure fold IDs are strings (for stable matching)
foldID = T.(foldCol);
if ~isstring(foldID), foldID = string(foldID); end

% Build RMSE matrix: rows = folds, cols = models
modelsU = unique(model_display, 'stable');
foldsU  = unique(foldID, 'stable');

M = nan(numel(foldsU), numel(modelsU));

for i = 1:numel(foldsU)
    for j = 1:numel(modelsU)
        idx = (foldID==foldsU(i)) & (model_display==modelsU(j));
        vals = T.RMSE(idx);
        if ~isempty(vals)
            % if duplicates exist, average them
            M(i,j) = mean(vals, 'omitnan');
        end
    end
end

% Check completeness (Friedman needs a complete block design)
if any(isnan(M),'all')
    warning(['RMSE matrix has missing entries (NaNs). ' ...
             'Friedman ranks plot skipped. Ensure each fold has RMSE for all models.']);
    return;
end

% Friedman test (no repeated measures factor beyond blocks)
[p, tbl, stats] = friedman(M, 1, 'off'); %#ok<ASGLU>
meanRanks = mean(stats.meanranks, 1);

% Sort by mean rank (lower rank = better)
[meanRanks_sorted, ord2] = sort(meanRanks, 'ascend');
models_sorted = modelsU(ord2);

fig2 = figure('Color','w');
set(fig2,'Units','pixels','Position',[100 100 900 320]);

bar(meanRanks_sorted);
grid on;

set(gca,'XTick',1:numel(models_sorted),'XTickLabel',cellstr(models_sorted));
set(gca,'FontName',FONT_NAME,'FontSize',FONT_SIZE,'TickDir','out','Box','off');
ylabel('Mean rank (Friedman)','FontName',FONT_NAME);
xlabel('Model','FontName',FONT_NAME);

% Add p-value annotation (compact)
txt = sprintf('Friedman p = %.2e', p);
text(0.02, 0.95, txt, 'Units','normalized', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE, ...
    'VerticalAlignment','top');

% Export
png2 = fullfile(outDir,'stats_friedman_meanranks.png');
pdf2 = fullfile(outDir,'stats_friedman_meanranks.pdf');
exportgraphics(fig2, png2, 'Resolution', SAVE_DPI);
exportgraphics(fig2, pdf2, 'ContentType','vector');

fprintf('Saved:\n- %s\n- %s\n', png2, pdf2);