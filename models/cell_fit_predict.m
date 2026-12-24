function [yhat, best] = cell_fit_predict(X, y, xy, C, train, test, inner_fold, seed)
%CELL_FIT_PREDICT Two-step prediction through the individual 5G cells.
%
%   Step 1  One random forest predicts the signal of a given cell in a given
%           square from cell_features and the location + 4G inputs X.
%   Step 2  The strongest and second strongest predicted cells of a square are
%           added to X, and the usual random forest predicts the target.
%
%   Step 2 must learn from step-1 predictions as uncertain as those it gets at
%   test time. So the training squares are predicted fold by fold as well:
%   inner_fold gives their fold ids, and no square is described or predicted
%   with its own 5G measurements.
%
%   train, test  logical, one entry per square; 5G values of test are not used
%   yhat         prediction for the test squares
%   best         step 1 alone: strongest predicted cell of each test square

assert(~any(train & test), 'Training and test squares overlap.');
n = numel(y);
measured = nan(n, max(C.cell));
measured(sub2ind(size(measured), C.square, C.cell)) = C.rsrp;
measured(~train, :) = NaN;

% Training pairs (square, cell), described without the square's own fold.
ids = unique(inner_fold(train))';
F = cell(numel(ids), 1);
target = cell(numel(ids), 1);
squares = cell(numel(ids), 1);
for i = 1:numel(ids)
    q = find(train & inner_fold == ids(i));
    [f, cells] = cell_features(C, xy, train & inner_fold ~= ids(i), q);
    F{i} = [f, repmat(X(q, :), numel(cells), 1)];
    target{i} = reshape(measured(q, cells), [], 1);
    squares{i} = q;
end

top2 = nan(n, 2);
for i = 1:numel(ids)
    others = setdiff(1:numel(ids), i);
    top2(squares{i}, :) = strongest_cells(vertcat(F{others}), vertcat(target{others}), ...
        F{i}, numel(squares{i}), seed);
end

q = find(test);
[f, cells] = cell_features(C, xy, train, q);
top2(q, :) = strongest_cells(vertcat(F{:}), vertcat(target{:}), ...
    [f, repmat(X(q, :), numel(cells), 1)], numel(q), seed);

best = top2(q, 1);
yhat = fit_predict("rf", [X(train, :), top2(train, :)], y(train), [X(q, :), top2(q, :)], seed);
end

function top2 = strongest_cells(Ftr, target, Fq, nq, seed)
% Step 1: predict every cell in every query square, keep the two strongest.
known = ~isnan(target);
signal = fit_predict("rf", Ftr(known, :), target(known), Fq, seed);
top2 = maxk(reshape(signal, nq, []), 2, 2);
end
