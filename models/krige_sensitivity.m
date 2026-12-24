function [S, G] = krige_sensitivity()
%KRIGE_SENSITIVITY Does the main model stay ahead on other splits of the map?
%
%   Runs rf_krige (4G forest + kriging, see krige_fit_predict) on the splits
%   of cv_sensitivity: random and spatial, k = 3, 5, 9, 15, 25, ten each.
%   Every model sees exactly the same training and test squares. Nothing is
%   tuned or selected here; all splits are reported.
%
%   Fixed before the first run
%     main question  on how many of the 50 spatial splits is rf_krige better
%                    than sub1_KNN, the best submission #1 model on spatial5?
%     also shown     sub1_GPR_exp (its best on random9), sub2_GPR (the best of
%                    submission #2 on random9 and spatial5) and rf_loc_lte
%                    (our main model before rf_krige)
%
%   All splits reuse the same 904 squares, so they are not independent
%   experiments, and k-means can return the same regions twice. distinct
%   counts the different maps among the splits of a row.
%
%   Writes to results/:
%     krige_sensitivity_runs.csv     one row per split and model
%     krige_sensitivity_summary.csv  mean and std over the splits (S)
%     krige_sensitivity_gain.csv     paired comparisons on the same splits (G);
%                                    gain = reference minus rf_krige RMSE,
%                                    positive = rf_krige better

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
out_dir = fullfile(here, 'results');
addpath(fullfile(root, 'baselines', 'sub1_matlab'), fullfile(root, 'baselines', 'sub2_matlab'));

MODELS = ["rf_krige", "sub1_KNN", "sub1_GPR_exp", "sub2_GPR", "rf_loc_lte"];

loc = load_model_data("random9", "loc");
lte = load_model_data("random9", "lte");
T = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
assert(isequal(T.row_id, loc.row_id, lte.row_id), 'Processed files have different rows.');
y = loc.y;
xy = [T.x_m, T.y_m];

% The splits, and the errors rf_loc_lte and sub1_KNN had on them.
known = readtable(fullfile(out_dir, 'cv_sensitivity_runs.csv'), 'TextType', 'string');
knn = known(known.model == "sub1_KNN", :);
rf = known(known.model == "rf_loc_lte", :);
assert(isequal(knn(:, ["scheme", "k", "repeat"]), rf(:, ["scheme", "k", "repeat"])));
jobs = knn(:, ["scheme", "k", "repeat"]);
n = height(jobs);

rmse_new = nan(n, 4);
mae_new = nan(n, 4);
folds = nan(n, numel(y));
parfor j = 1:n
    fold = make_folds(xy, jobs.scheme(j), jobs.k(j), jobs.repeat(j));
    p = predict_all(loc.X, lte.X, y, xy, T.cid, fold);
    rmse_new(j, :) = rmse(p, y);
    mae_new(j, :) = mean(abs(p - y));
    [~, ~, folds(j, :)] = unique(fold, 'stable');   % same map, same numbers
end
assert(max(abs(rmse_new(:, 2) - knn.rmse)) < 1e-9, 'KNN differs from cv_sensitivity.');
rmse_all = [rmse_new, rf.rmse];
mae_all = [mae_new, rf.mae];

runs = table();
for m = 1:numel(MODELS)
    runs = [runs; [jobs, table(repmat(MODELS(m), n, 1), rmse_all(:, m), mae_all(:, m), ...
        'VariableNames', ["model", "rmse", "mae"])]]; %#ok<AGROW>
end
S = groupsummary(runs, ["scheme", "k", "model"], ["mean", "std"], ["rmse", "mae"]);
S = renamevars(S, "GroupCount", "splits");

G = table();
[g, scheme, k] = findgroups(jobs.scheme, jobs.k);
for m = 2:numel(MODELS)
    for i = 1:max(g)
        q = g == i;
        gain = rmse_all(q, m) - rmse_all(q, 1);
        gain_mae = mae_all(q, m) - mae_all(q, 1);
        G = [G; table(MODELS(m), scheme(i), k(i), mean(gain), min(gain), max(gain), nnz(gain > 0), ...
            mean(gain_mae), nnz(gain_mae > 0), nnz(q), height(unique(folds(q, :), 'rows')), 'VariableNames', ...
            ["reference", "scheme", "k", "gain_mean", "gain_min", "gain_max", "wins", ...
             "gain_mae_mean", "wins_mae", "splits", "distinct"])]; %#ok<AGROW>
    end
end

writetable(runs, fullfile(out_dir, 'krige_sensitivity_runs.csv'));
writetable(S, fullfile(out_dir, 'krige_sensitivity_summary.csv'));
writetable(G, fullfile(out_dir, 'krige_sensitivity_gain.csv'));
disp(S);
disp(G);
end

function p = predict_all(Xloc, Xlte, y, xy, cid, fold)
% Held-out predictions in the order of MODELS, without rf_loc_lte.
p = nan(numel(y), 4);
for v = 1:max(fold)
    te = fold == v;
    tr = ~te;
    known = y;
    known(te) = NaN;
    p(te, 1) = krige_fit_predict(Xlte, known, xy, tr, te, v);
    p(te, 2) = sub1_fit_predict("KNN", Xloc(tr, :), y(tr), Xloc(te, :), v);
    p(te, 3) = sub1_fit_predict("GPR_exp", Xloc(tr, :), y(tr), Xloc(te, :), v);
    p(te, 4) = sub2_fit_predict("GPR", Xloc(tr, :), y(tr), cid(tr), Xloc(te, :));
end
end
