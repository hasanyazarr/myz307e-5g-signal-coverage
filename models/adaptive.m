function [S, C] = adaptive()
%ADAPTIVE One system that switches model by distance to the nearest measurement.
%
%   Submission #1's KNN near measurements, our random forest with 4G
%   elsewhere; the switching distance is learned (see adaptive_cv). Run on
%   the fixed random9 and spatial5 folds.
%
%   Writes to results/:
%     adaptive_summary.csv  one row per scheme (S)
%     adaptive_folds.csv    learned T and errors per held-out fold (C)
%     adaptive_oof.csv      held-out predictions, distances and model used

here = fileparts(mfilename('fullpath'));
sub1_dir = fullfile(fileparts(here), 'baselines', 'sub1_matlab');
out_dir = fullfile(here, 'results');

P = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
rf_stored = readtable(fullfile(out_dir, 'rf_oof.csv'));
S = table();
C = table();
oof = table();

for scheme = ["random9", "spatial5"]
    loc = load_model_data(scheme, "loc");
    lte = load_model_data(scheme, "loc_lte");
    assert(isequal(P.row_id, loc.row_id), 'Processed files have different rows.');
    xy = [P.x_m, P.y_m];
    y = loc.y;
    fold = loc.fold;
    K = max(fold);

    R = adaptive_cv(loc.X, lte.X, y, xy, fold);
    knn = R.knn;
    rf = R.rf;

    % Both building blocks must be the models already reported.
    knn_stored = readtable(fullfile(sub1_dir, 'results', "att_" + scheme + "_oof.csv"));
    assert(max(abs(knn - knn_stored.KNN)) < 1e-9, 'KNN differs from the stored baseline.');
    assert(max(abs(rf - rf_stored.(scheme + "_loc_lte"))) < 1e-9, 'RF differs from run_model("rf").');

    use_knn = R.use_knn;
    yhat = R.yhat;

    per_fold = @(p) arrayfun(@(k) rmse(p(fold == k), y(fold == k)), (1:K)');
    fold_rmse = per_fold(yhat);
    S = [S; table(scheme, rmse(knn, y), rmse(rf, y), rmse(yhat, y), mean(abs(yhat - y)), ...
        mean(fold_rmse), std(fold_rmse), mean(use_knn), 'VariableNames', ...
        ["scheme", "rmse_sub1_KNN", "rmse_rf_loc_lte", "rmse_adaptive", "mae_adaptive", ...
         "rmse_fold_mean", "rmse_fold_std", "share_knn"])]; %#ok<AGROW>
    C = [C; table(repmat(scheme, K, 1), (1:K)', R.T, R.inner_rmse, ...
        arrayfun(@(k) mean(use_knn(fold == k)), (1:K)'), per_fold(knn), per_fold(rf), fold_rmse, ...
        'VariableNames', ["scheme", "fold", "threshold_m", "inner_rmse", "share_knn", ...
                          "rmse_sub1_KNN", "rmse_rf_loc_lte", "rmse_adaptive"])]; %#ok<AGROW>
    oof.row_id = loc.row_id;
    oof.y = y;
    oof.(scheme) = yhat;
    oof.(scheme + "_dist_m") = R.dist_m;
    oof.(scheme + "_used_knn") = double(use_knn);
end

writetable(S, fullfile(out_dir, 'adaptive_summary.csv'));
writetable(C, fullfile(out_dir, 'adaptive_folds.csv'));
writetable(oof, fullfile(out_dir, 'adaptive_oof.csv'));
disp(S);
disp(C);
end
