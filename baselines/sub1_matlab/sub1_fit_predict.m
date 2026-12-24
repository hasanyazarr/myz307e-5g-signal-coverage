function yhat = sub1_fit_predict(model, Xtr, ytr, Xte, seed)
%SUB1_FIT_PREDICT Train one Hub submission #1 model on (Xtr, ytr), predict Xte.
%
%   Settings are copied from the submission's own scripts
%   (submissions/sub1_iisc_2025/matlab_codes/):
%     NN, RF, SVR, GB, KNN, GLM  -> better_models.m (the 9-fold CV table)
%     GPR_ardse                  -> GPR.m
%     GPR_exp                    -> approximation of the Regression Learner
%                                   "Exponential" GPR in ML_in_RSRP_prediction.md
%                                   (the app has no script; app default is to
%                                   standardize predictors)
%
%   seed fixes every random choice inside the model (NN init and its internal
%   train/validation split, RF bootstrap samples) so runs are repeatable.

rng(seed, 'twister');

switch model
    case "NN"
        % Two hidden layers (25, 15), Levenberg-Marquardt training. fitnet
        % keeps its default internal 70/15/15 split for early stopping.
        net = fitnet([25 15], 'trainlm');
        net.trainParam.showWindow = false;
        net.trainParam.showCommandLine = false;
        net = train(net, Xtr', ytr');
        yhat = net(Xte')';

    case "RF"
        % Bagged regression trees, 75 trees, TreeBagger defaults otherwise.
        mdl = TreeBagger(75, Xtr, ytr, 'Method', 'regression');
        yhat = predict(mdl, Xte);

    case "SVR"
        mdl = fitrsvm(Xtr, ytr, 'KernelFunction', 'rbf', 'Standardize', true);
        yhat = predict(mdl, Xte);

    case "GB"
        mdl = fitrensemble(Xtr, ytr, 'Method', 'LSBoost', 'NumLearningCycles', 100);
        yhat = predict(mdl, Xte);

    case "KNN"
        % 5 nearest neighbours in z-scored feature space, inverse-distance weights.
        mu = mean(Xtr, 1);
        sig = std(Xtr, 0, 1);
        sig(sig == 0) = 1;
        [idx, dist] = knnsearch((Xtr - mu) ./ sig, (Xte - mu) ./ sig, 'K', 5);
        w = 1 ./ (dist + 1e-9);
        w = w ./ sum(w, 2);
        yhat = sum(w .* reshape(ytr(idx), size(idx)), 2);

    case "GLM"
        mdl = fitglm(Xtr, ytr);
        yhat = predict(mdl, Xte);

    case "GPR_ardse"
        mdl = fitrgp(Xtr, ytr, 'FitMethod', 'sr', 'PredictMethod', 'fic', ...
            'BasisFunction', 'linear', 'KernelFunction', 'ardsquaredexponential');
        yhat = predict(mdl, Xte);

    case "GPR_exp"
        mdl = fitrgp(Xtr, ytr, 'KernelFunction', 'exponential', 'Standardize', true);
        yhat = predict(mdl, Xte);

    otherwise
        error('sub1_fit_predict:unknownModel', 'Unknown model "%s".', model);
end

yhat = yhat(:);
end
