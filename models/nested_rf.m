function [S, C] = nested_rf()
%NESTED_RF Does the 4G gain survive when both random forests are tuned?
%
%   Grid search over two random forest settings with nested cross-validation:
%     outer loop  one fixed fold is held out and only used for the final error
%     inner loop  the remaining folds take turns as validation data; the
%                 setting with the lowest pooled inner RMSE is chosen
%   The held-out fold never influences the choice. Folds are the fixed ones.
%
%   For contrast, rmse_hindsight is the error of the setting that looks best
%   on the held-out folds themselves. It is optimistic and not a result.
%
%   Robustness check only: the main model keeps its default settings.
%
%   Writes to results/:
%     nested_rf_summary.csv  one row per scheme and input set (S)
%     nested_rf_folds.csv    chosen setting and error per held-out fold (C)
%     nested_rf_oof.csv      held-out predictions of the tuned models

out_dir = fullfile(fileparts(mfilename('fullpath')), 'results');

% Fixed before seeing any result. Both grids contain the TreeBagger defaults
% (MinLeafSize 5; one third of the inputs, rounded up: 1 of 2 and 3 of 7).
LEAF_SIZES = [2 5 10 20];
SPLIT_INPUTS = struct('loc', [1 2], 'loc_lte', [3 5 7]);
DEFAULT_LEAF = 5;

default = readtable(fullfile(out_dir, 'rf_summary.csv'), 'TextType', 'string');
S = table();
C = table();
oof = table();

for scheme = ["random9", "spatial5"]
    for inputs = ["loc", "loc_lte"]
        D = load_model_data(scheme, inputs);
        [leaf, n_in] = ndgrid(LEAF_SIZES, SPLIT_INPUTS.(inputs));
        leaf = leaf(:);
        n_in = n_in(:);
        nS = numel(leaf);
        K = max(D.fold);

        inner_rmse = nan(nS, K);
        outer_pred = cell(nS, K);
        parfor j = 1:nS * K
            [s, k] = ind2sub([nS, K], j);
            opts = {'MinLeafSize', leaf(s), 'NumPredictorsToSample', n_in(s)};
            [inner_rmse(j), outer_pred{j}] = evaluate_setting(D, k, opts);
        end

        % yhat(:, s): plain cross-validated predictions of setting s.
        yhat = nan(numel(D.y), nS);
        for k = 1:K
            yhat(D.fold == k, :) = [outer_pred{:, k}];
        end
        plain_rmse = rmse(yhat, D.y);

        % Same data, folds and seeds as run_model("rf"), so the default
        % setting has to give exactly the stored result.
        s0 = find(leaf == DEFAULT_LEAF & n_in == ceil(size(D.X, 2) / 3));
        rmse_default = default.rmse_oof(default.scheme == scheme & default.inputs == inputs);
        assert(abs(plain_rmse(s0) - rmse_default) < 1e-9, 'Default setting does not match run_model("rf").');

        [best_inner, chosen] = min(inner_rmse, [], 1);
        tuned = nan(size(D.y));
        fold_default = nan(K, 1);
        fold_tuned = nan(K, 1);
        for k = 1:K
            te = D.fold == k;
            tuned(te) = yhat(te, chosen(k));
            fold_default(k) = rmse(yhat(te, s0), D.y(te));
            fold_tuned(k) = rmse(tuned(te), D.y(te));
        end

        S = [S; table(scheme, inputs, nS, rmse_default, rmse(tuned, D.y), mean(abs(tuned - D.y)), ...
            mean(fold_tuned), std(fold_tuned), min(plain_rmse), 'VariableNames', ...
            ["scheme", "inputs", "n_settings", "rmse_default", "rmse_nested", "mae_nested", ...
             "rmse_fold_mean", "rmse_fold_std", "rmse_hindsight"])]; %#ok<AGROW>
        C = [C; table(repmat(scheme, K, 1), repmat(inputs, K, 1), (1:K)', leaf(chosen), n_in(chosen), ...
            best_inner', fold_default, fold_tuned, 'VariableNames', ...
            ["scheme", "inputs", "fold", "min_leaf_size", "inputs_per_split", ...
             "inner_rmse", "rmse_default", "rmse_nested"])]; %#ok<AGROW>
        oof.row_id = D.row_id;
        oof.y = D.y;
        oof.(scheme + "_" + inputs) = tuned;
    end
end

writetable(S, fullfile(out_dir, 'nested_rf_summary.csv'));
writetable(C, fullfile(out_dir, 'nested_rf_folds.csv'));
writetable(oof, fullfile(out_dir, 'nested_rf_oof.csv'));
disp(S);
disp(C);
end

function [inner_rmse, yhat] = evaluate_setting(D, k, opts)
% Inner RMSE of one setting without fold k, and its predictions for fold k.
te = D.fold == k;
val_pred = nan(size(D.y));
for v = setdiff(1:max(D.fold), k)
    va = D.fold == v;
    tr = ~te & ~va;
    val_pred(va) = fit_predict("rf", D.X(tr, :), D.y(tr), D.X(va, :), v, opts{:});
end
inner_rmse = rmse(val_pred(~te), D.y(~te));
yhat = fit_predict("rf", D.X(~te, :), D.y(~te), D.X(te, :), k, opts{:});
end
