function summary = run_sub1(dataset, scheme)
%RUN_SUB1 Evaluate Hub submission #1's model suite with fixed folds.
%
%   RUN_SUB1("sub1")             submission #1's own data (baseline reproduction)
%   RUN_SUB1("att", "random9")   AT&T sub6 table, fold scheme from folds_sub6_r1.csv
%
%   Every model is trained and tested on every fold (the loop submission #1
%   intended). From the same fold results two numbers are reported:
%     rmse_oof           RMSE over all out-of-fold predictions (main result)
%     sub1_protocol_rmse the number submission #1's better_models.m / GPR.m
%                        would print: "min" = best fold, "mean" = fold mean,
%                        "last" = last fold only. The GB, KNN and GLM loops in
%                        better_models.m never update trainIdx/testIdx, so they
%                        re-evaluate the last fold of the preceding SVR loop.
%
%   Writes results/<dataset>_<scheme>_{summary,fold_rmse,oof}.csv next to this file.

arguments
    dataset (1,1) string {mustBeMember(dataset, ["sub1", "att"])} = "sub1"
    scheme (1,1) string = "random9"
end

here = fileparts(mfilename('fullpath'));
out_dir = fullfile(here, 'results');
if ~isfolder(out_dir)
    mkdir(out_dir);
end
tag = dataset + "_" + scheme;

D = load_baseline_data(dataset, scheme);
models    = ["NN", "RF", "SVR", "GB", "KNN", "GLM", "GPR_ardse", "GPR_exp"];
sub1_rule = ["min", "min", "mean", "last", "last", "last", "min", "none"];

K = max(D.fold);
n = numel(D.y);
fprintf('%s: n=%d, inputs=[%s], %d folds\n', tag, n, strjoin(D.features, ', '), K);

if isempty(gcp('nocreate'))
    parpool('Processes', min(K, feature('numcores')));
end

oof = nan(n, numel(models));
fold_rmse = nan(K, numel(models));
seconds = zeros(numel(models), 1);
X = D.X;
y = D.y;
fold = D.fold;

for m = 1:numel(models)
    t0 = tic;
    model = models(m);
    pred = cell(K, 1);
    parfor k = 1:K
        te = fold == k;
        pred{k} = sub1_fit_predict(model, X(~te, :), y(~te), X(te, :), 1000 * m + k);
    end
    for k = 1:K
        te = fold == k;
        oof(te, m) = pred{k};
        fold_rmse(k, m) = rmse_of(y(te), pred{k});
    end
    seconds(m) = toc(t0);
    fprintf('  %-10s RMSE(oof)=%7.3f  fold mean=%7.3f  best fold=%7.3f  (%.0f s)\n', ...
        model, rmse_of(y, oof(:, m)), mean(fold_rmse(:, m)), min(fold_rmse(:, m)), seconds(m));
end

sub1_protocol_rmse = nan(numel(models), 1);
for m = 1:numel(models)
    switch sub1_rule(m)
        case "min",  sub1_protocol_rmse(m) = min(fold_rmse(:, m));
        case "mean", sub1_protocol_rmse(m) = mean(fold_rmse(:, m));
        case "last", sub1_protocol_rmse(m) = fold_rmse(K, m);
    end
end

err = oof - y;
summary = table(models', sqrt(mean(err .^ 2))', mean(abs(err))', ...
    mean(fold_rmse)', std(fold_rmse)', min(fold_rmse)', max(fold_rmse)', ...
    sub1_rule', sub1_protocol_rmse, seconds, ...
    'VariableNames', ["model", "rmse_oof", "mae_oof", "rmse_fold_mean", "rmse_fold_std", ...
                      "rmse_fold_min", "rmse_fold_max", "sub1_rule", "sub1_protocol_rmse", "seconds"]);

if dataset == "sub1"
    reported = readtable(fullfile(here, 'reported_sub1.csv'), 'TextType', 'string', 'Delimiter', ',');
    summary = outerjoin(summary, reported(:, ["model", "reported_rmse"]), ...
        'Keys', 'model', 'MergeKeys', true, 'Type', 'left');
    [~, order] = ismember(models, summary.model);
    summary = summary(order, :);
end

writetable(summary, fullfile(out_dir, tag + "_summary.csv"));
writetable(array2table([(1:K)', fold_rmse], 'VariableNames', ["fold", models]), ...
    fullfile(out_dir, tag + "_fold_rmse.csv"));
writetable(array2table([D.row_id, D.y, oof], 'VariableNames', ["row_id", "y", models]), ...
    fullfile(out_dir, tag + "_oof.csv"));

disp(summary);
end

function r = rmse_of(y, yhat)
r = sqrt(mean((y - yhat) .^ 2));
end
