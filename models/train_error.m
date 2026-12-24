function S = train_error()
%TRAIN_ERROR Do the models memorize? Error on the training squares themselves.
%
%   The other files report errors on hidden squares only. Here every model of
%   the report is trained as before (same squares, folds and seeds) and then
%   predicts the squares it was trained on as well. A model that memorizes has
%   a low training error and a much higher error on hidden squares.
%
%   Only a check of finished models: nothing is chosen or tuned with it. The
%   hidden-square errors are computed again and must match main_table.
%
%   A low training error is not a fault in itself. Nearest neighbours returns
%   the measured value at a measured square, and the Gaussian processes come
%   close to it. LDPL and OKD have no value at their assumed base station,
%   where the distance is 0, so their training error is NaN.
%
%   Writes to results/:
%     train_error.csv  one row per training set and model (S).
%                      scheme       random9, spatial5: mean over the folds;
%                                   all_r1: trained on every square of A-R1,
%                                   the models that are tested on A-R2
%                      rmse_train   error on the training squares
%                      rmse_hidden  error on the hidden squares (all_r1: A-R2)

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'baselines', 'sub1_matlab'), fullfile(root, 'baselines', 'sub2_matlab'));
P = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
M = readtable(fullfile(here, 'results', 'main_table.csv'), 'TextType', 'string');
SUB1 = ["NN", "RF", "SVR", "GB", "KNN", "GLM", "GPR_ardse", "GPR_exp"];
SUB2 = ["LDPL", "OK", "OKD", "GPR"];
models = ["sub1_" + SUB1, "sub2_" + SUB2, "rf_loc", "rf_lte", "rf_krige"];

S = table();
for scheme = ["random9", "spatial5", "all_r1"]
    if scheme == "all_r1"
        D = load_model_data("random9", "lte");
        fold = zeros(size(D.y));        % nothing is hidden
        K = 1;
    else
        D = load_model_data(scheme, "lte");
        fold = D.fold;
        K = max(fold);
    end
    assert(isequal(P.row_id, D.row_id), 'Processed files have different rows.');
    parts = cell(K, 1);
    parfor k = 1:K
        parts{k} = predict_all(P, D.X, fold ~= k, k, SUB1, SUB2);
    end

    train = nan(K, numel(models));
    held_out = nan(numel(D.y), numel(models));
    for k = 1:K
        err = parts{k} - D.y;
        train(k, :) = sqrt(mean(err(fold ~= k, :) .^ 2, 1));
        held_out(fold == k, :) = err(fold == k, :);
    end
    test = replace(scheme, "all_r1", "r2");
    hidden = arrayfun(@(m) M.rmse(M.test == test & M.model == m), models);
    if scheme ~= "all_r1"
        again = sqrt(mean(held_out .^ 2, 1));
        assert(max(abs(again - hidden)) < 1e-6, 'These are not the models of main_table.');
    end
    rmse_train = mean(train, 1)';
    rmse_train(isinf(rmse_train)) = NaN;
    S = [S; table(repmat(scheme, numel(models), 1), models', rmse_train, hidden', 'VariableNames', ...
        ["scheme", "model", "rmse_train", "rmse_hidden"])]; %#ok<AGROW>
end
writetable(S, fullfile(here, 'results', 'train_error.csv'));
disp(S);
end

function Y = predict_all(P, Xlte, train, seed, SUB1, SUB2)
% Train every model on the training squares and predict all squares.
loc = [P.lat, P.lon];
y = P.rsrp;
y(~train) = NaN;
Y = nan(numel(y), 0);
for m = 1:numel(SUB1)
    s = seed;
    if ~all(train)
        s = 1000 * m + seed;            % numbering of run_sub1
    end
    Y(:, end + 1) = sub1_fit_predict(SUB1(m), loc(train, :), y(train), loc, s); %#ok<AGROW>
end
for m = SUB2
    Y(:, end + 1) = sub2_fit_predict(m, loc(train, :), y(train), P.cid(train), loc); %#ok<AGROW>
end
Y(:, end + 1) = fit_predict("rf", loc(train, :), y(train), loc, seed);
Y(:, end + 1) = fit_predict("rf", Xlte(train, :), y(train), Xlte, seed);
Y(:, end + 1) = krige_fit_predict(Xlte, y, [P.x_m, P.y_m], train, true(size(y)), seed);
end
