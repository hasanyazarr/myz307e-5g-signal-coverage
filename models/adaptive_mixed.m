function S = adaptive_mixed()
%ADAPTIVE_MIXED Adaptive system when some squares are near and others far.
%
%   random9 has almost only squares close to a measurement, spatial5 mostly
%   distant ones. Spatial CV with k = 15 and 25 lies in between; these two
%   were named as the settings of interest before running. All splits of
%   cv_sensitivity are run and reported, with the rule left unchanged.
%
%   Writes to results/:
%     adaptive_mixed_runs.csv     one row per split
%     adaptive_mixed_summary.csv  means over the splits (S). gain_* is the
%                                 other model's RMSE minus the adaptive RMSE
%                                 (positive = adaptive better), wins_* the
%                                 number of splits where it is positive.

here = fileparts(mfilename('fullpath'));
out_dir = fullfile(here, 'results');

loc = load_model_data("random9", "loc");
lte = load_model_data("random9", "loc_lte");
y = loc.y;
P = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
assert(isequal(P.row_id, loc.row_id), 'Processed files have different rows.');
xy = [P.x_m, P.y_m];

% The splits, and the errors both single models had on them.
known = readtable(fullfile(out_dir, 'cv_sensitivity_runs.csv'), 'TextType', 'string');
knn = known(known.model == "sub1_KNN", :);
rf = known(known.model == "rf_loc_lte", :);
assert(isequal(knn(:, ["scheme", "k", "repeat"]), rf(:, ["scheme", "k", "repeat"])));

runs = knn(:, ["scheme", "k", "repeat"]);
n = height(runs);
[runs.share_within_100m, runs.share_knn, runs.rmse_sub1_KNN, runs.rmse_rf_loc_lte, ...
    runs.rmse_adaptive, runs.mae_adaptive] = deal(nan(n, 1));

for j = 1:n
    fold = make_folds(xy, runs.scheme(j), runs.k(j), runs.repeat(j));
    R = adaptive_cv(loc.X, lte.X, y, xy, fold);
    runs.share_within_100m(j) = mean(R.dist_m <= 100);
    runs.share_knn(j) = mean(R.use_knn);
    runs.rmse_sub1_KNN(j) = rmse(R.knn, y);
    runs.rmse_rf_loc_lte(j) = rmse(R.rf, y);
    runs.rmse_adaptive(j) = rmse(R.yhat, y);
    runs.mae_adaptive(j) = mean(abs(R.yhat - y));
end
assert(max(abs(runs.rmse_sub1_KNN - knn.rmse)) < 1e-9, 'KNN differs from cv_sensitivity.');
assert(max(abs(runs.rmse_rf_loc_lte - rf.rmse)) < 1e-9, 'RF differs from cv_sensitivity.');
writetable(runs, fullfile(out_dir, 'adaptive_mixed_runs.csv'));

runs.gain_vs_knn = runs.rmse_sub1_KNN - runs.rmse_adaptive;
runs.gain_vs_rf = runs.rmse_rf_loc_lte - runs.rmse_adaptive;
S = groupsummary(runs, ["scheme", "k"], "mean", ["share_within_100m", "share_knn", "rmse_sub1_KNN", ...
    "rmse_rf_loc_lte", "rmse_adaptive", "mae_adaptive", "gain_vs_knn", "gain_vs_rf"]);
runs.wins_vs_knn = double(runs.gain_vs_knn > 0);
runs.wins_vs_rf = double(runs.gain_vs_rf > 0);
runs.wins_vs_both = runs.wins_vs_knn .* runs.wins_vs_rf;
W = groupsummary(runs, ["scheme", "k"], "sum", ["wins_vs_knn", "wins_vs_rf", "wins_vs_both"]);
S = [S, W(:, ["sum_wins_vs_knn", "sum_wins_vs_rf", "sum_wins_vs_both"])];
S.Properties.VariableNames = erase(S.Properties.VariableNames, ["mean_", "sum_"]);
S = renamevars(S, "GroupCount", "splits");
writetable(S, fullfile(out_dir, 'adaptive_mixed_summary.csv'));
disp(S);
end
