function S = krige_model()
%KRIGE_MODEL Cross-validate 4G forest + kriging on random9 and spatial5.
%
%   See krige_fit_predict for the method. Decision rule, fixed before the
%   first run: it replaces the forest with location + 4G as the main model
%   only if its rmse_oof is lower on both random9 and spatial5.
%
%   Writes to results/:
%     rf_krige_summary.csv    one row per scheme (S)
%     rf_krige_fold_rmse.csv  error and learned range per held-out fold
%     rf_krige_oof.csv        held-out predictions and corrections

here = fileparts(mfilename('fullpath'));
out_dir = fullfile(here, 'results');
P = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
xy = [P.x_m, P.y_m];

S = table();
C = table();
oof = table();
for scheme = ["random9", "spatial5"]
    D = load_model_data(scheme, "lte");
    assert(isequal(P.row_id, D.row_id), 'Processed files have different rows.');
    K = max(D.fold);
    parts = cell(K, 1);
    range_m = nan(K, 1);
    parfor k = 1:K
        te = D.fold == k;
        y = D.y;
        y(te) = NaN;
        [a, b, range_m(k)] = krige_fit_predict(D.X, y, xy, ~te, te, k);
        parts{k} = [a, b];
    end
    pred = nan(numel(D.y), 2);
    for k = 1:K
        pred(D.fold == k, :) = parts{k};
    end

    err = pred(:, 1) - D.y;
    fold_rmse = splitapply(@(e) sqrt(mean(e .^ 2)), err, D.fold);
    S = [S; table(scheme, sqrt(mean(err .^ 2)), mean(abs(err)), mean(fold_rmse), std(fold_rmse), 'VariableNames', ...
        ["scheme", "rmse_oof", "mae_oof", "rmse_fold_mean", "rmse_fold_std"])]; %#ok<AGROW>
    C = [C; table(repmat(scheme, K, 1), (1:K)', fold_rmse, range_m, 'VariableNames', ...
        ["scheme", "fold", "rmse", "range_m"])]; %#ok<AGROW>
    oof.row_id = D.row_id;
    oof.y = D.y;
    oof.(scheme) = pred(:, 1);
    oof.(scheme + "_correction") = pred(:, 2);
end

writetable(S, fullfile(out_dir, 'rf_krige_summary.csv'));
writetable(C, fullfile(out_dir, 'rf_krige_fold_rmse.csv'));
writetable(oof, fullfile(out_dir, 'rf_krige_oof.csv'));
disp(S);
disp(C);
end
