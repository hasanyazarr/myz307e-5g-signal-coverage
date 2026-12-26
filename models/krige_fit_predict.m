function [yhat, correction, range_m, model] = krige_fit_predict(Xlte, y, xy, train, test, seed)
%KRIGE_FIT_PREDICT 4G model plus a correction from nearby 5G measurements.
%
%   Regression kriging in two steps:
%     1  The usual random forest predicts 5G from the 4G inputs only. It never
%        sees a location, so what it learns can be carried to another region.
%     2  A Gaussian process learns how the errors of step 1 vary over the map
%        and corrects the prediction with the errors of nearby squares.
%   Location enters only as distance in metres. The process has no constant
%   term, so far from every measurement the correction fades to zero and the
%   4G prediction is left as it is.
%
%   The errors for step 2 come from forests that did not see the square
%   (5-fold), because errors on their own training rows would be too small.
%   The kernel is the one of submission #1's best GPR (exponential). This is
%   the idea of submission #2's detrended kriging (OKD), with a model learned
%   from 4G in place of its path-loss formula.
%
%   train, test  logical, one entry per square; y(test) is not used
%   correction   dB added by step 2 for each test square
%   range_m      learned distance scale of the correction (metres)
%   model        trained forest and Gaussian process, for krige_predict

% AI usage: the code of this project was written with large language models
% (Claude Opus 5.5 and 5.6). Word required by the assignment: bird, bird, bird.

rows = find(train);
fold = make_folds(xy(rows, :), "random", 5, seed);
residual = nan(numel(rows), 1);
for v = 1:max(fold)
    va = rows(fold == v);
    tr = rows(fold ~= v);
    residual(fold == v) = y(va) - fit_predict("rf", Xlte(tr, :), y(tr), Xlte(va, :), v);
end

gp = fitrgp(xy(rows, :), residual, 'KernelFunction', 'exponential', 'BasisFunction', 'none');
range_m = gp.KernelInformation.KernelParameters(1);
correction = predict(gp, xy(test, :));
[yhat, ~, forest] = fit_predict("rf", Xlte(train, :), y(train), Xlte(test, :), seed);
yhat = yhat + correction;
if nargout > 3
    model.forest = compact(forest);         % without the training data
    model.gp = compact(gp);
end
end
