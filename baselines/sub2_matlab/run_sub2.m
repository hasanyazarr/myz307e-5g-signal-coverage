function S = run_sub2()
%RUN_SUB2 Evaluate Hub submission #2's models on the four tests of main_table.
%
%   random9, spatial5  fixed folds of A-R1 (folds_sub6_r1.csv)
%   r2                 trained on all of A-R1, tested on A-R2
%   r1_from_r2         trained on A-R2, tested on A-R1
%
%   See sub2_fit_predict for the models, the repaired errors and the changes
%   made for the AT&T data. They were fixed before the first run. Models
%   ending in _orig repeat the submission's code.
%
%   The submission's own data (mySignals) is not in the repository, so its
%   reported numbers (reported_sub2.csv) cannot be reproduced here. Those of
%   LDPL, OK and OKD were computed on the points the models were built from.
%
%   Writes to results/:
%     sub2_summary.csv     one row per test and model (S)
%     sub2_fold_rmse.csv   RMSE per held-out fold
%     att_<test>_oof.csv   held-out predictions. row_id is the row number in
%                          att_sub6_r1.csv, for r2 in r2_predictions.csv

here = fileparts(mfilename('fullpath'));
out_dir = fullfile(here, 'results');
if ~isfolder(out_dir)
    mkdir(out_dir);
end
root = fileparts(fileparts(here));
models = ["LDPL_orig", "OK_orig", "OKD_orig", "GPR_orig", "LDPL", "OK", "OKD", "GPR"];

R1 = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
F = readtable(fullfile(root, 'data', 'processed', 'folds_sub6_r1.csv'));
assert(isequal(R1.row_id, F.row_id), 'Table and fold file rows differ.');
R2 = load_r2(root);

S = table();
C = table();
for test = ["random9", "spatial5", "r2", "r1_from_r2"]
    if ismember(test, ["random9", "spatial5"])
        T = R1;
        fold = F.("fold_" + test);
    elseif test == "r2"
        T = R2;
        fold = ones(height(T), 1);
    else
        T = R1;
        fold = ones(height(T), 1);
    end

    K = max(fold);
    pred = nan(height(T), numel(models));
    for k = 1:K
        te = fold == k;
        switch test
            case "r2",         train = R1;
            case "r1_from_r2", train = R2;
            otherwise,         train = R1(~te, :);
        end
        for m = 1:numel(models)
            pred(te, m) = sub2_fit_predict(models(m), [train.lat, train.lon], train.rsrp, train.cid, ...
                [T.lat(te), T.lon(te)]);
        end
    end
    assert(all(isfinite(pred), 'all'), 'A square of %s was not predicted.', test);

    err = pred - T.rsrp;
    fold_rmse = splitapply(@(e) sqrt(mean(e .^ 2, 1)), err, fold);
    n = numel(models);
    S = [S; table(repmat(test, n, 1), models', repmat(height(T), n, 1), sqrt(mean(err .^ 2, 1))', ...
        mean(abs(err), 1)', mean(fold_rmse, 1)', std(fold_rmse, 0, 1)', 'VariableNames', ...
        ["test", "model", "n_test", "rmse_oof", "mae_oof", "rmse_fold_mean", "rmse_fold_std"])]; %#ok<AGROW>
    C = [C; [table(repmat(test, K, 1), (1:K)', 'VariableNames', ["test", "fold"]), ...
        array2table(fold_rmse, 'VariableNames', models)]]; %#ok<AGROW>
    writetable(array2table([T.row_id, T.rsrp, pred], 'VariableNames', ["row_id", "y", models]), ...
        fullfile(out_dir, "att_" + test + "_oof.csv"));
end

writetable(S, fullfile(out_dir, 'sub2_summary.csv'));
writetable(C, fullfile(out_dir, 'sub2_fold_rmse.csv'));
disp(S);
disp(C);
end

function T = load_r2(root)
% The A-R2 squares of region_transfer, with the id of their strongest cell.
T = readtable(fullfile(root, 'models', 'results', 'r2_predictions.csv'));
T = T(:, ["lat", "lon", "rsrp"]);
T.row_id = (1:height(T))';
raw = readtable(fullfile(root, 'data', 'A-R2_rss_cell.csv'), 'TextType', 'string');
raw = raw(raw.rat == "sub6" & raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44, :);
raw = sortrows(raw, "rsrp_avg", "descend");     % ismember finds the first match
to_key = @(la, lo) round([la, lo] * 1e4);
[found, row] = ismember(to_key(T.lat, T.lon), to_key(raw.grid_lat, raw.grid_lon), 'rows');
assert(all(found) && max(abs(raw.rsrp_avg(row) - T.rsrp)) < 1e-9, 'Strongest cell does not match the A-R2 target.');
T.cid = raw.cid(row);
end
