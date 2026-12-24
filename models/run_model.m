function summary = run_model(model)
%RUN_MODEL Cross-validate one model on both fold schemes and all input sets.
%
%   RUN_MODEL("tree") trains on all folds but one, predicts the held-out fold,
%   and repeats until every square has been predicted exactly once.
%
%   rmse_oof, mae_oof  error over all held-out predictions (main result)
%   rmse_train         error on the rows the model was trained on
%
%   Writes results/<model>_{summary,fold_rmse,oof}.csv next to this file.

arguments
    model (1,1) string
end

out_dir = fullfile(fileparts(mfilename('fullpath')), 'results');
if ~isfolder(out_dir)
    mkdir(out_dir);
end

summary = table();
fold_table = table();
oof = table();

for scheme = ["random9", "spatial5"]
    for inputs = ["loc", "loc_lte", "lte"]
        D = load_model_data(scheme, inputs);
        K = max(D.fold);
        yhat = nan(size(D.y));
        fold_rmse = nan(K, 1);
        train_rmse = nan(K, 1);

        for k = 1:K
            te = D.fold == k;
            [yhat(te), yfit] = fit_predict(model, D.X(~te, :), D.y(~te), D.X(te, :), k);
            fold_rmse(k) = rmse(yhat(te), D.y(te));
            train_rmse(k) = rmse(yfit, D.y(~te));
        end

        summary = [summary; table(model, scheme, inputs, ...
            rmse(yhat, D.y), mean(abs(yhat - D.y)), mean(fold_rmse), std(fold_rmse), mean(train_rmse), ...
            'VariableNames', ["model", "scheme", "inputs", "rmse_oof", "mae_oof", ...
                              "rmse_fold_mean", "rmse_fold_std", "rmse_train"])]; %#ok<AGROW>
        fold_table = [fold_table; table(repmat(scheme, K, 1), repmat(inputs, K, 1), (1:K)', fold_rmse, ...
            'VariableNames', ["scheme", "inputs", "fold", "rmse"])]; %#ok<AGROW>
        oof.row_id = D.row_id;
        oof.y = D.y;
        oof.(scheme + "_" + inputs) = yhat;
    end
end

writetable(summary, fullfile(out_dir, model + "_summary.csv"));
writetable(fold_table, fullfile(out_dir, model + "_fold_rmse.csv"));
writetable(oof, fullfile(out_dir, model + "_oof.csv"));
disp(summary);
end
