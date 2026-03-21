%% ========================================================================
% PLOT_RMSE_VS_LATENCY.m
%
% Generates: Mean RMSE vs Mean inference latency (ms/window) per model,
% aggregated across folds (LOSO).
%
% Input:  TABLE_all_models_fold_metrics.csv
% Output: figs/rmse_vs_latency.pdf
%         figs/rmse_vs_latency.png
% ========================================================================

clear; clc; close all;

%% 1) Select fold-level metrics file
[file, path] = uigetfile({'*.csv','CSV files (*.csv)'}, ...
    'Select TABLE_all_models_fold_metrics.csv');
if isequal(file,0)
    error('No file selected.');
end
csvPath = fullfile(path, file);

T = readtable(csvPath);

% Required columns check
reqCols = {'model','RMSE','inferTime_ms_per_win'};
for i = 1:numel(reqCols)
    if ~ismember(reqCols{i}, T.Properties.VariableNames)
        error('Missing required column in CSV: %s', reqCols{i});
    end
end

% Normalize model type
if ~isstring(T.model)
    try
        T.model = string(T.model);
    catch
        error('Could not convert column "model" to string.');
    end
end

%% 2) Aggregate per model (mean/std across folds)
models = unique(T.model, 'stable');

rmse_mean = nan(numel(models),1);
rmse_std  = nan(numel(models),1);
lat_mean  = nan(numel(models),1);
lat_std   = nan(numel(models),1);

for i = 1:numel(models)
    idx = (T.model == models(i));
    rmse_mean(i) = mean(T.RMSE(idx), 'omitnan');
    rmse_std(i)  = std(T.RMSE(idx), 0, 'omitnan');

    lat_mean(i)  = mean(T.inferTime_ms_per_win(idx), 'omitnan');
    lat_std(i)   = std(T.inferTime_ms_per_win(idx), 0, 'omitnan');
end

% Sort by RMSE (optional)
[rmse_mean, order] = sort(rmse_mean, 'ascend');
rmse_std = rmse_std(order);
lat_mean = lat_mean(order);
lat_std  = lat_std(order);
models   = models(order);

%% 3) Create display names (abbreviation for RANDOM_FOREST)
models_display = models;
models_display(models == "RANDOM_FOREST") = "RF";

%% 4) Plot (blue points only; no error bars; no title)
fig = figure('Color','w');
hold on; grid on;

scatter(lat_mean, rmse_mean, 70, 'filled', ...
        'MarkerFaceColor','b', 'MarkerEdgeColor','b');

% Point labels
for i = 1:numel(models_display)
    text(lat_mean(i), rmse_mean(i), "  " + models_display(i), ...
        'Interpreter','none', 'FontSize',10, ...
        'VerticalAlignment','middle');
end

xlabel('Inference latency (ms/window)');
ylabel('RMSE (N)');
set(gca,'FontSize',11);

% Auto limits with margin
xMin = min(lat_mean); xMax = max(lat_mean);
yMin = min(rmse_mean); yMax = max(rmse_mean);

xPad = 0.05 * max(eps, (xMax - xMin));
yPad = 0.05 * max(eps, (yMax - yMin));

xlim([xMin - xPad, xMax + xPad]);
ylim([yMin - yPad, yMax + yPad]);

%% 5) Export figure
outDir = fullfile(path, 'figs');
if ~exist(outDir,'dir'), mkdir(outDir); end

pdfPath = fullfile(outDir, 'rmse_vs_latency.pdf');
pngPath = fullfile(outDir, 'rmse_vs_latency.png');

exportgraphics(fig, pdfPath, 'ContentType','vector');
exportgraphics(fig, pngPath, 'Resolution',300);

fprintf('Figure saved to:\n- %s\n- %s\n', pdfPath, pngPath);