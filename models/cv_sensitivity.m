function [S, G] = cv_sensitivity()
%CV_SENSITIVITY Do our conclusions depend on the number of folds k?
%
%   Repeats random and spatial cross-validation for several k, each with
%   several different splits. k is a setting of the exam, not of the model:
%   all values are reported and none is selected as "best".
%
%   The fixed fold file is not used or changed here; random9 and spatial5
%   remain the main results. Model settings are the same as there.
%
%   Difference from fold_spatial5: k-means is started once per split instead
%   of keeping the best of 20 starts, so that every repeat draws a different
%   map of regions.
%
%   Writes to results/:
%     cv_sensitivity_runs.csv     one row per split and model
%     cv_sensitivity_summary.csv  mean and std over the splits (S)
%     cv_sensitivity_gain.csv     paired comparisons on the same splits (G)
%     cv_sensitivity.png          RMSE against k

here = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here), 'baselines', 'sub1_matlab'));
out_dir = fullfile(here, 'results');

% Fixed before seeing any result.
K_VALUES = [3 5 9 15 25];
N_REPEATS = 10;
SCHEMES = ["random", "spatial"];
MODELS = ["mean", "sub1_KNN", "rf_loc", "rf_loc_lte", "boost_loc", "boost_loc_lte"];

loc = load_model_data("random9", "loc");
lte = load_model_data("random9", "loc_lte");
y = loc.y;
T = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
assert(isequal(T.row_id, loc.row_id), 'Processed files have different rows.');
xy = [T.x_m, T.y_m];

[r, ki, si] = ndgrid(1:N_REPEATS, 1:numel(K_VALUES), 1:numel(SCHEMES));
jobs = table(SCHEMES(si(:))', K_VALUES(ki(:))', r(:), 'VariableNames', ["scheme", "k", "repeat"]);
n_jobs = height(jobs);
rmse_all = nan(n_jobs, numel(MODELS));
mae_all = nan(n_jobs, numel(MODELS));
dist_m = nan(n_jobs, 1);

parfor j = 1:n_jobs
    fold = make_folds(xy, jobs.scheme(j), jobs.k(j), jobs.repeat(j));
    [yhat, d] = predict_all(loc.X, lte.X, y, xy, fold, MODELS);
    rmse_all(j, :) = rmse(yhat, y);
    mae_all(j, :) = mean(abs(yhat - y));
    dist_m(j) = median(d);
end

runs = table();
for m = 1:numel(MODELS)
    runs = [runs; [jobs, table(dist_m, repmat(MODELS(m), n_jobs, 1), rmse_all(:, m), mae_all(:, m), ...
        'VariableNames', ["median_dist_m", "model", "rmse", "mae"])]]; %#ok<AGROW>
end
writetable(runs, fullfile(out_dir, 'cv_sensitivity_runs.csv'));

S = groupsummary(runs, ["scheme", "k", "model"], ["mean", "std"], ["rmse", "mae", "median_dist_m"]);
writetable(S, fullfile(out_dir, 'cv_sensitivity_summary.csv'));

% Paired gains: both models of a pair saw exactly the same splits.
% Positive gain = the second model has the lower error.
pairs = ["rf_loc", "rf_loc_lte"; "boost_loc", "boost_loc_lte"; "sub1_KNN", "rf_loc_lte"];
G = table();
for p = pairs'
    gain = rmse_all(:, MODELS == p(1)) - rmse_all(:, MODELS == p(2));
    g = groupsummary([jobs, table(gain, double(gain > 0), 'VariableNames', ["gain", "wins"])], ...
        ["scheme", "k"], {"mean", "min", "max", "sum"}, ["gain", "wins"]);
    G = [G; table(repmat(p(1), height(g), 1), repmat(p(2), height(g), 1), g.scheme, g.k, ...
        g.mean_gain, g.min_gain, g.max_gain, g.sum_wins, g.GroupCount, 'VariableNames', ...
        ["reference", "model", "scheme", "k", "gain_mean", "gain_min", "gain_max", "wins", "splits"])]; %#ok<AGROW>
end
writetable(G, fullfile(out_dir, 'cv_sensitivity_gain.csv'));

plot_summary(S, K_VALUES, SCHEMES, fullfile(out_dir, 'cv_sensitivity.png'));
end

function [yhat, d] = predict_all(Xloc, Xlte, y, xy, fold, models)
% Held-out predictions of every model, and each square's distance (m) to the
% nearest square its model was trained on.
yhat = nan(numel(y), numel(models));
d = nan(numel(y), 1);
for k = 1:max(fold)
    te = fold == k;
    [~, d(te)] = knnsearch(xy(~te, :), xy(te, :));
    for m = 1:numel(models)
        if endsWith(models(m), "_lte")
            X = Xlte;
        else
            X = Xloc;
        end
        if models(m) == "sub1_KNN"
            yhat(te, m) = sub1_fit_predict("KNN", X(~te, :), y(~te), X(te, :), k);
        else
            name = extractBefore(models(m) + "_", "_");
            yhat(te, m) = fit_predict(name, X(~te, :), y(~te), X(te, :), k);
        end
    end
end
end

function plot_summary(S, k_values, schemes, file)
shown = ["mean", "sub1_KNN", "rf_loc", "rf_loc_lte", "boost_loc_lte"];
labels = ["Training mean", "Sub1 KNN (location)", "RF (location)", "RF (location + 4G)", "Boosting (location + 4G)"];
fig = figure('Visible', 'off', 'Position', [100 100 1000 420]);
theme(fig, 'light');    % otherwise the figure follows the desktop's dark mode
t = tiledlayout(fig, 1, numel(schemes), 'TileSpacing', 'compact');
ax = gobjects(1, numel(schemes));
for s = 1:numel(schemes)
    ax(s) = nexttile(t);
    hold(ax(s), 'on');
    for m = 1:numel(shown)
        q = sortrows(S(S.scheme == schemes(s) & S.model == shown(m), :), "k");
        errorbar(ax(s), 1:numel(k_values), q.mean_rmse, q.std_rmse, '-o', 'LineWidth', 1.5);
    end
    xticks(ax(s), 1:numel(k_values));
    xticklabels(ax(s), string(k_values));
    xlabel(ax(s), 'Number of folds k');
    title(ax(s), schemes(s) + " CV");
    grid(ax(s), 'on');
end
linkaxes(ax, 'y');
ylabel(ax(1), 'Out-of-fold RMSE (dB)');
lgd = legend(ax(1), labels, 'Orientation', 'horizontal', 'NumColumns', 3);
lgd.Layout.Tile = 'south';
exportgraphics(fig, file, 'Resolution', 150);
close(fig);
end
