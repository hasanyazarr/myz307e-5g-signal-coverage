function [S, C] = cell_model()
%CELL_MODEL Cross-validate the per-cell model on random9 and spatial5.
%
%   See cell_fit_predict for the method. rmse_cell is the main number;
%   rmse_strongest is step 1 alone and only shown for insight. Both, and all
%   settings, were fixed before the first run.
%
%   Writes to results/:
%     cell_summary.csv  one row per scheme (S)
%     cell_folds.csv    error per held-out fold next to earlier models (C)
%     cell_oof.csv      held-out predictions

here = fileparts(mfilename('fullpath'));
out_dir = fullfile(here, 'results');
cells = load_cell_rows();
P = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
xy = [P.x_m, P.y_m];
earlier = readtable(fullfile(out_dir, 'adaptive_folds.csv'), 'TextType', 'string');

S = table();
C = table();
oof = table();
for scheme = ["random9", "spatial5"]
    D = load_model_data(scheme, "loc_lte");
    assert(isequal(P.row_id, D.row_id), 'Processed files have different rows.');
    K = max(D.fold);
    parts = cell(K, 1);
    parfor k = 1:K
        te = D.fold == k;
        [a, b] = cell_fit_predict(D.X, D.y, xy, cells, ~te, te, D.fold, k);
        parts{k} = [a, b];
    end
    pred = nan(numel(D.y), 2);
    for k = 1:K
        pred(D.fold == k, :) = parts{k};
    end

    err = pred - D.y;
    fold_rmse = splitapply(@(e) sqrt(mean(e .^ 2, 1)), err, D.fold);
    total = sqrt(mean(err .^ 2, 1));
    S = [S; table(scheme, total(1), mean(abs(err(:, 1))), mean(fold_rmse(:, 1)), std(fold_rmse(:, 1)), total(2), ...
        'VariableNames', ["scheme", "rmse_cell", "mae_cell", "rmse_fold_mean", "rmse_fold_std", "rmse_strongest"])]; %#ok<AGROW>
    F = sortrows(earlier(earlier.scheme == scheme, ...
        ["scheme", "fold", "rmse_sub1_KNN", "rmse_rf_loc_lte", "rmse_adaptive"]), "fold");
    F.rmse_cell = fold_rmse(:, 1);
    C = [C; F]; %#ok<AGROW>
    oof.row_id = D.row_id;
    oof.y = D.y;
    oof.(scheme) = pred(:, 1);
    oof.(scheme + "_strongest") = pred(:, 2);
end

writetable(S, fullfile(out_dir, 'cell_summary.csv'));
writetable(C, fullfile(out_dir, 'cell_folds.csv'));
writetable(oof, fullfile(out_dir, 'cell_oof.csv'));
disp(S);
disp(C);
end
