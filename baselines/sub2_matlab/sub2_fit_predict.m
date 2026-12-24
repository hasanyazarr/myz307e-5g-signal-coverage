function yhat = sub2_fit_predict(model, Ltr, ytr, cid, Lte)
%SUB2_FIT_PREDICT Train one Hub submission #2 model, predict the squares Lte.
%
%   Ltr, Lte  [lat, lon] of the training and test squares (degrees)
%   ytr       5G RSRP of the training squares (dBm)
%   cid       id of the strongest 5G cell of each training square
%
%   Models (submissions/sub2_sjtu_2022/). LDPL, OK and OKD are fitted per
%   cell (*_coverage.m), GPR once for the whole map:
%     LDPL  signal falls with log10(distance) from an assumed base station
%     OK    ordinary kriging of the measurements
%     OKD   LDPL, plus ordinary kriging of what LDPL leaves unexplained
%     GPR   Gaussian process on latitude, longitude and cell id, rational
%           quadratic kernel; the best model of the submission's report. It
%           was trained by hand in the Regression Learner app, so there is no
%           script to copy: the app's defaults are used (constant basis,
%           standardized inputs, cell id as a plain number). Only the
%           starting values of the kernel fit are those of fitrgp.
%
%   "<model>_orig" repeats the submission's code, "<model>" repairs it:
%     1  Kriging needs the semivariance to every known point on the right-hand
%        side of its equations; the code passes the plain distance in metres.
%     2  The semivariogram fit starts at a range of 0.39 m, where its
%        gradient is zero for points tens of metres apart, so it never moves.
%        Repaired: the same least-squares fit, by a search over the range.
%     3  "if a(1:2) ~= b" is true only when BOTH coordinates differ. Points
%        that share just the latitude or the longitude of the base station
%        are treated as the station itself. Common on the AT&T grid.
%     4  The signal at the base station is fixed to -50 dBm. The submission's
%        report defines it as the strength measured there, used here.
%     5  GPR: the report first applies the app's PCA, keeping 95% of the
%        variance. The app does not scale the inputs before that step. Cell
%        ids differ by hundreds and degrees by hundredths, so only the cell
%        id survives and the location is lost. Repaired: no PCA.
%
%   Changes needed for the AT&T data, in both versions:
%     - Time is not in the data: no time input and no time window.
%     - A test square gets the cell of its nearest training square, like
%       ID_dict in init.m. Its true cell is only known from measuring 5G.
%     - LDPL, OK and OKD leave out cells with fewer than MIN_SQUARES training
%       squares (the submission widens its time window until a cell has 30 or
%       60 points). GPR uses every training square.
%     - The base station is the strongest square of the cell. init.m also
%       adds 0.1 per measurement; with up to 16914 samples per square that
%       term would outweigh the signal.
%     - nlinfit replaces fit (Curve Fitting Toolbox), same curve and start.
%
%   Kept as in the submission: its degree-to-metre factors (set for Crete)
%   and a semivariogram without a nugget (measurement noise) term.

MIN_SQUARES = 10;

original = endsWith(model, "_orig");
method = erase(model, "_orig");
assert(ismember(method, ["LDPL", "OK", "OKD", "GPR"]), 'sub2_fit_predict:unknownModel', 'Unknown model "%s".', model);

if method == "GPR"
    [~, nearest] = min(distance_m(Lte, Ltr), [], 2);
    yhat = gpr([Ltr, cid], ytr, [Lte, cid(nearest)], original);
    return
end

[ids, ~, cell_no] = unique(cid);
large = accumarray(cell_no, 1) >= MIN_SQUARES;
keep = large(cell_no);
assert(any(keep), 'sub2_fit_predict:noCell', 'No cell has %d training squares.', MIN_SQUARES);
Ltr = Ltr(keep, :);
ytr = ytr(keep);
cell_no = cell_no(keep);

[~, nearest] = min(distance_m(Lte, Ltr), [], 2);
cell_te = cell_no(nearest);

yhat = nan(size(Lte, 1), 1);
for c = 1:numel(ids)
    te = cell_te == c;
    if ~any(te)
        continue
    end
    L = Ltr(cell_no == c, :);
    y = ytr(cell_no == c);
    Q = Lte(te, :);
    if method == "OK"
        yhat(te) = krige(L, y, Q, original);
        continue
    end
    [trend, residual] = path_loss(L, y, Q, original);
    if method == "OKD"
        trend = trend + krige(L, residual, Q, original);
    end
    yhat(te) = trend;
end
end

function yhat = gpr(X, y, Q, original)
if original
    [coeff, score, ~, ~, explained, centre] = pca(X);
    k = find(cumsum(explained) >= 95, 1);
    X = score(:, 1:k);
    Q = (Q - centre) * coeff(:, 1:k);
end
mdl = fitrgp(X, y, 'KernelFunction', 'rationalquadratic', 'BasisFunction', 'constant', 'Standardize', true);
yhat = predict(mdl, Q);
end

function [trend, residual] = path_loss(L, y, Q, original)
% Log-distance path loss around the strongest square: the trend at Q, and
% what it leaves unexplained at the training squares L.
[strongest, b] = max(y);
if original
    p0 = -50;
    is_station = any(L == L(b, :), 2);
else
    p0 = strongest;
    is_station = (1:numel(y))' == b;
end
loss_db = 10 * log10(distance_m(L, L(b, :)));
exponents = (p0 - y(~is_station)) ./ loss_db(~is_station);
% The submission averages over a table of n-1 rows; rows it skipped by
% mistake stay in there and count as exponent 0.
alpha = sum(exponents) / (numel(y) - 1);

residual = zeros(size(y));
residual(~is_station) = y(~is_station) - (p0 - alpha * loss_db(~is_station));
trend = p0 - alpha * 10 * log10(distance_m(Q, L(b, :)));
end

function zq = krige(L, z, Q, original)
% Ordinary kriging of the values z at L, evaluated at Q.
n = numel(z);
D = distance_m(L, L);
pairs = triu(true(n), 1);
half_sq_diff = 0.5 * (z - z') .^ 2;
semivariance = fit_semivariogram(D(pairs), half_sq_diff(pairs), original);

A = ones(n + 1);
A(n + 1, n + 1) = 0;
A(1:n, 1:n) = semivariance(D);
rhs = distance_m(L, Q);
if ~original
    rhs = semivariance(rhs);
end
weights = A \ [rhs; ones(1, size(Q, 1))];
zq = weights(1:n, :)' * z;
end

function f = fit_semivariogram(d, v, original)
% Least-squares fit of c * (1 - exp(-d / a)) to all pairs of points.
if original
    curve = @(p, x) p(2) * (1 - exp(-x / p(1)));
    start = [0.392227019534168, 0.655477890177557];     % semivariogram_Fit.m
    saved = warning;        % nlinfit warns that the range has no effect (error 2)
    restore = onCleanup(@() warning(saved));
    warning('off', 'stats:nlinfit:ModelConstantWRTParam');
    warning('off', 'MATLAB:rankDeficientMatrix');
    p = nlinfit(d, v, curve, start);
    f = @(x) curve(p, x);
    return
end
% For a given range a the best c has a closed form, so only a is searched.
% At 100 km the curve is a straight line on the scale of a cell.
ranges = logspace(1, 5, 400);
shape = 1 - exp(-d ./ ranges);
c = (v' * shape) ./ sum(shape .^ 2, 1);
[~, i] = min(sum((v - c .* shape) .^ 2, 1));
f = @(x) c(i) * (1 - exp(-x / ranges(i)));
end

function D = distance_m(P, Q)
% Distance between every row of P and of Q, with the factors of lat2dis.m.
D = hypot(100000 * (P(:, 1) - Q(:, 1)'), 111320 * (P(:, 2) - Q(:, 2)'));
end
