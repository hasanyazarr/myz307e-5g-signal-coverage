function R = adaptive_fit_predict(Xloc, Xlte, y, xy, train, test, seed)
%ADAPTIVE_FIT_PREDICT Train the adaptive system on some squares, predict others.
%
%   For a square whose nearest 5G measurement is at most T metres away, use
%   submission #1's KNN (location only). Otherwise use our random forest with
%   location + 4G. Only the positions of the training squares are needed to
%   decide, so the rule can be applied to a square with unknown 5G signal.
%
%   T is learned from training data only: the training squares are divided
%   into regions, each region is predicted from the others, and the T with the
%   lowest pooled error is chosen. T = 0 means always RF, T = Inf always KNN.
%
%   train, test  logical, one entry per square; y(test) is not used
%   Per test square:  R.knn, R.rf    predictions of the two models
%                     R.dist_m       distance to the nearest training square
%                     R.use_knn      true where the system chose KNN
%                     R.yhat         prediction of the adaptive system
%   Learned:          R.T, R.inner_rmse

% Fixed before running any adaptive experiment. The candidates were listed
% after looking at held-out error by distance; T itself is chosen without it.
T_VALUES = [0 50 75 100 150 200 300 Inf];

[R.T, R.inner_rmse] = learn_threshold(Xloc(train, :), Xlte(train, :), y(train), xy(train, :), T_VALUES, seed);
[R.knn, R.rf, R.dist_m] = predict_both(Xloc, Xlte, y, xy, train, test, seed);
R.use_knn = R.dist_m <= R.T;
R.yhat = R.rf;
R.yhat(R.use_knn) = R.knn(R.use_knn);
end

function [T, best] = learn_threshold(Xloc, Xlte, y, xy, T_values, seed)
% Choose T by predicting each region of the training area from the others.
INNER_REGIONS = 5;
rng(seed, 'twister');
region = kmeans(xy, INNER_REGIONS, 'Replicates', 20, 'MaxIter', 1000);
knn = nan(size(y));
rf = nan(size(y));
d = nan(size(y));
for v = 1:INNER_REGIONS
    va = region == v;
    [knn(va), rf(va), d(va)] = predict_both(Xloc, Xlte, y, xy, ~va, va, v);
end
err = nan(size(T_values));
for i = 1:numel(T_values)
    p = rf;
    near = d <= T_values(i);
    p(near) = knn(near);
    err(i) = rmse(p, y);
end
[best, i] = min(err);
T = T_values(i);
end

function [knn, rf, d] = predict_both(Xloc, Xlte, y, xy, tr, te, seed)
% Predictions of both models for rows te, and the distance (m) from each to
% the nearest training square.
knn = sub1_fit_predict("KNN", Xloc(tr, :), y(tr), Xloc(te, :), seed);
rf = fit_predict("rf", Xlte(tr, :), y(tr), Xlte(te, :), seed);
[~, d] = knnsearch(xy(tr, :), xy(te, :));
end
