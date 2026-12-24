function R = adaptive_cv(Xloc, Xlte, y, xy, fold)
%ADAPTIVE_CV Cross-validate the adaptive system on any fold assignment.
%
%   See adaptive_fit_predict for the rule. Every square is predicted once,
%   by a system trained on the other folds.
%
%   Per square:  R.knn, R.rf, R.dist_m, R.use_knn, R.yhat
%   Per fold:    R.T, R.inner_rmse

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'baselines', 'sub1_matlab'));

K = max(fold);
parts = cell(K, 1);
parfor k = 1:K
    parts{k} = adaptive_fit_predict(Xloc, Xlte, y, xy, fold ~= k, fold == k, k);
end
parts = vertcat(parts{:});

R.T = vertcat(parts.T);
R.inner_rmse = vertcat(parts.inner_rmse);
for name = ["knn", "rf", "dist_m", "yhat"]
    R.(name) = nan(size(y));
end
R.use_knn = false(size(y));
for k = 1:K
    for name = ["knn", "rf", "dist_m", "yhat", "use_knn"]
        R.(name)(fold == k) = parts(k).(name);
    end
end
end
