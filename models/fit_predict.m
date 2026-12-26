function [yhat, yfit, mdl] = fit_predict(model, Xtr, ytr, Xte, seed, varargin)
%FIT_PREDICT Train one model on (Xtr, ytr) and predict the unseen rows Xte.
%
%   yhat  predictions for Xte
%   yfit  predictions for the training rows (shows how much is memorized)
%   mdl   the trained model (not for "mean")
%
%   Extra name-value arguments go to TreeBagger ("rf" only); the main results
%   use none. nested_rf uses them for its grid search.

rng(seed, 'twister');

switch model
    case "mean"
        % Reference: always answer with the training average.
        yhat = repmat(mean(ytr), size(Xte, 1), 1);
        yfit = repmat(mean(ytr), numel(ytr), 1);

    case "tree"
        % One regression tree with MATLAB defaults (grown deep, not pruned).
        mdl = fitrtree(Xtr, ytr);
        yhat = predict(mdl, Xte);
        yfit = predict(mdl, Xtr);

    case "rf"
        % Random forest: 200 bagged regression trees, TreeBagger defaults
        % otherwise (MinLeafSize 5, one third of the inputs tried per split).
        % The tree count was fixed in the plan before seeing any result.
        mdl = TreeBagger(200, Xtr, ytr, 'Method', 'regression', varargin{:});
        yhat = predict(mdl, Xte);
        yfit = predict(mdl, Xtr);

    case "boost"
        % Least-squares boosting: 200 small trees (fitrensemble default, at
        % most 10 splits), each fitted to the errors left by the previous ones.
        % LearnRate 0.1 adds only a tenth of each tree's correction; the
        % default (1), used by submission #1, adds all of it. Both values were
        % fixed in the plan before seeing any result.
        mdl = fitrensemble(Xtr, ytr, 'Method', 'LSBoost', ...
            'NumLearningCycles', 200, 'LearnRate', 0.1);
        yhat = predict(mdl, Xte);
        yfit = predict(mdl, Xtr);

    otherwise
        error('fit_predict:unknownModel', 'Unknown model "%s".', model);
end
end
