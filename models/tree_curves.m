function C = tree_curves()
%TREE_CURVES Training and validation error while trees are added one by one.
%
%   The counterpart of a loss curve over epochs, for models made of trees.
%   Random forest and boosting with the five 4G inputs, same folds, seeds and
%   settings as run_model. The held-out folds are the validation data. The
%   kriging step of the main model has no such steps and is not included.
%
%   Only a check: the number of trees (200) was fixed before and is not
%   changed by it. The errors at 200 trees must match main_table.
%
%   Writes to results/:
%     tree_curves.csv  one row per scheme, model and number of trees (C):
%                      rmse_train, rmse_val, both pooled over the folds

out_dir = fullfile(fileparts(mfilename('fullpath')), 'results');
M = readtable(fullfile(out_dir, 'main_table.csv'), 'TextType', 'string');
TREES = 200;
C = table();
for scheme = ["random9", "spatial5"]
    D = load_model_data(scheme, "lte");
    X = D.X;
    y = D.y;
    fold = D.fold;
    K = max(fold);
    for model = ["rf", "boost"]
        sse_train = zeros(TREES, K);
        sse_val = zeros(TREES, K);
        parfor k = 1:K
            te = fold == k;
            rng(k, 'twister');
            if model == "rf"
                mdl = TreeBagger(TREES, X(~te, :), y(~te), 'Method', 'regression');
                mse = @(q) error(mdl, X(q, :), y(q), 'Mode', 'cumulative');
            else
                mdl = fitrensemble(X(~te, :), y(~te), 'Method', 'LSBoost', 'NumLearningCycles', TREES, 'LearnRate', 0.1);
                mse = @(q) loss(mdl, X(q, :), y(q), 'Mode', 'cumulative');
            end
            sse_train(:, k) = nnz(~te) * mse(~te);
            sse_val(:, k) = nnz(te) * mse(te);
        end
        rmse_train = sqrt(sum(sse_train, 2) / ((K - 1) * numel(y)));
        rmse_val = sqrt(sum(sse_val, 2) / numel(y));
        stored = M.rmse(M.test == scheme & M.model == model + "_lte");
        assert(abs(rmse_val(end) - stored) < 1e-6, 'This is not the model of main_table.');
        C = [C; table(repmat(scheme, TREES, 1), repmat(model, TREES, 1), (1:TREES)', rmse_train, rmse_val, ...
            'VariableNames', ["scheme", "model", "trees", "rmse_train", "rmse_val"])]; %#ok<AGROW>
    end
end
writetable(C, fullfile(out_dir, 'tree_curves.csv'));
disp(C(ismember(C.trees, [1 5 10 20 30 50 100 200]), :));
end
