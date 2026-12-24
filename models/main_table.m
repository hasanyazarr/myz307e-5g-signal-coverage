function [M, R] = main_table()
%MAIN_TABLE Collect every reported model and test in one comparison table.
%
%   Nothing is trained here: all metrics come from stored predictions for
%   squares the model had not seen.
%
%   Tests
%     random9   gaps between measured squares of A-R1 (submission #1's protocol)
%     spatial5  unmeasured district inside A-R1
%     r2          neighbouring region A-R2, trained on all of A-R1
%     r1_from_r2  the reverse: A-R1, trained on A-R2 (no cell model)
%   sub2_*_orig repeats submission #2's code including its errors; the fair
%   comparison is the repaired version without _orig (see sub2_fit_predict).
%   Metrics
%     rmse, mae  dB, lower is better
%     r2_score   1 = perfect, 0 = as good as knowing the test average
%     bias       mean(prediction - truth), positive = signal overestimated
%     weak_f1    how well squares below -95 dBm are found (0..1); same
%                threshold as the earlier Python evaluation
%
%   Writes to results/:
%     main_table.csv        one row per test and model (M)
%     main_table_regions.csv  spatial5, RMSE per held-out region (R)

root = fileparts(fileparts(mfilename('fullpath')));
ours = fullfile(root, 'models', 'results');
sub1_dir = fullfile(root, 'baselines', 'sub1_matlab', 'results');
sub1 = ["NN", "RF", "SVR", "GB", "KNN", "GLM", "GPR_ardse", "GPR_exp"];
sub2_dir = fullfile(root, 'baselines', 'sub2_matlab', 'results');
sub2 = ["LDPL_orig", "OK_orig", "OKD_orig", "GPR_orig", "LDPL", "OK", "OKD", "GPR"];
models = ["mean", "sub1_" + sub1, "sub2_" + sub2, "tree_loc", "tree_loc_lte", "tree_lte", "boost_loc", "boost_loc_lte", ...
    "boost_lte", "rf_loc", "rf_loc_lte", "rf_lte", "rf_krige", "cell", "adaptive"];
WEAK_DBM = -95;

M = table();
for test = ["random9", "spatial5", "r2", "r1_from_r2"]
    if ismember(test, ["r2", "r1_from_r2"])
        P = readtable(fullfile(ours, test + "_predictions.csv"));
        P = renamevars(P, ["rsrp", "mean_loc"], ["y", "mean"]);
    else
        P = readtable(fullfile(sub1_dir, "att_" + test + "_oof.csv"));
        P = renamevars(P, sub1, "sub1_" + sub1);
        P.mean = read_oof(ours, "mean", test + "_loc", P);
        for m = ["tree", "boost", "rf"]
            P.(m + "_loc") = read_oof(ours, m, test + "_loc", P);
            P.(m + "_loc_lte") = read_oof(ours, m, test + "_loc_lte", P);
            P.(m + "_lte") = read_oof(ours, m, test + "_lte", P);
        end
        P.cell = read_oof(ours, "cell", test, P);
        P.adaptive = read_oof(ours, "adaptive", test, P);
        P.rf_krige = read_oof(ours, "rf_krige", test, P);
    end
    for m = sub2
        P.("sub2_" + m) = read_oof(sub2_dir, "att_" + test, m, P, test);
    end
    M = [M; metrics(test, P, models, WEAK_DBM)]; %#ok<AGROW>
    if test == "spatial5"
        spatial = P;
    end
end
check_against_summaries(M, ours, sub1_dir, sub1, sub2_dir);

% spatial5 region by region. gain_* > 0 means RF with 4G has the lower error.
fold = load_model_data("spatial5", "loc").fold;
dist = readtable(fullfile(ours, 'adaptive_oof.csv')).spatial5_dist_m;
shown = ["sub1_KNN", "sub1_GPR_exp", "sub2_LDPL", "sub2_OK", "sub2_OKD", "sub2_GPR", ...
    "rf_loc", "rf_loc_lte", "rf_lte", "rf_krige", "adaptive"];
R = table((1:max(fold))', accumarray(fold, 1), splitapply(@median, dist, fold), ...
    'VariableNames', ["region", "n_squares", "median_dist_m"]);
for m = shown
    R.(m) = splitapply(@(e) sqrt(mean(e .^ 2)), spatial.(m) - spatial.y, fold);
end
R.gain_vs_sub1_KNN = R.sub1_KNN - R.rf_loc_lte;
R.gain_from_4G = R.rf_loc - R.rf_loc_lte;

writetable(M, fullfile(ours, 'main_table.csv'));
writetable(R, fullfile(ours, 'main_table_regions.csv'));
disp(M);
disp(R);
end

function v = read_oof(folder, model, column, P, test)
T = readtable(fullfile(folder, model + "_oof.csv"));
if nargin < 5 || ismember(test, ["random9", "spatial5"])
    row_id = P.row_id;
else
    row_id = (1:height(P))';    % region predictions carry no row_id
end
assert(isequal(T.row_id, row_id) && max(abs(T.y - P.y)) < 1e-9, 'Rows of %s do not match.', model);
v = T.(column);
end

function M = metrics(test, P, models, weak_dbm)
models = models(ismember(models, P.Properties.VariableNames));
n = numel(models);
[rmse_db, mae_db, r2_score, bias, weak_f1] = deal(nan(n, 1));
weak = P.y < weak_dbm;
for i = 1:n
    p = P.(models(i));
    e = p - P.y;
    rmse_db(i) = sqrt(mean(e .^ 2));
    mae_db(i) = mean(abs(e));
    r2_score(i) = 1 - sum(e .^ 2) / sum((P.y - mean(P.y)) .^ 2);
    bias(i) = mean(e);
    found = p < weak_dbm;
    weak_f1(i) = 2 * nnz(found & weak) / (nnz(found) + nnz(weak));
end
M = table(repmat(test, n, 1), models', repmat(height(P), n, 1), rmse_db, mae_db, r2_score, bias, weak_f1, ...
    'VariableNames', ["test", "model", "n_squares", "rmse", "mae", "r2_score", "bias", "weak_f1"]);
end

function check_against_summaries(M, ours, sub1_dir, sub1, sub2_dir)
% The table must repeat the RMSE already written by each experiment.
for test = ["random9", "spatial5"]
    S = readtable(fullfile(sub1_dir, "att_" + test + "_summary.csv"), 'TextType', 'string');
    [~, i] = ismember(sub1, S.model);
    compare(M, test, "sub1_" + sub1, S.rmse_oof(i));
    for m = ["tree", "boost", "rf"]
        S = readtable(fullfile(ours, m + "_summary.csv"), 'TextType', 'string');
        S = S(S.scheme == test, :);
        compare(M, test, m + "_" + S.inputs', S.rmse_oof);
    end
    S = readtable(fullfile(ours, 'adaptive_summary.csv'), 'TextType', 'string');
    compare(M, test, "adaptive", S.rmse_adaptive(S.scheme == test));
    S = readtable(fullfile(ours, 'cell_summary.csv'), 'TextType', 'string');
    compare(M, test, "cell", S.rmse_cell(S.scheme == test));
    S = readtable(fullfile(ours, 'rf_krige_summary.csv'), 'TextType', 'string');
    compare(M, test, "rf_krige", S.rmse_oof(S.scheme == test));
end
for test = ["r2", "r1_from_r2"]
    S = readtable(fullfile(ours, test + "_summary.csv"), 'TextType', 'string');
    S.model(S.model == "mean_loc") = "mean";
    compare(M, test, S.model', S.rmse);
end
S2 = readtable(fullfile(sub2_dir, 'sub2_summary.csv'), 'TextType', 'string');
for test = unique(S2.test)'
    S = S2(S2.test == test, :);
    compare(M, test, "sub2_" + S.model', S.rmse_oof);
end
end

function compare(M, test, models, expected)
T = M(M.test == test, :);
[found, i] = ismember(models, T.model);
assert(all(found) && max(abs(T.rmse(i) - expected)) < 1e-6, 'Table differs from stored %s results.', test);
end
