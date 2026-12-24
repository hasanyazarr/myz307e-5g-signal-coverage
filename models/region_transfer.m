function S = region_transfer(train_region)
%REGION_TRANSFER Train on one region, test on the neighbouring one.
%
%   REGION_TRANSFER("r1")  train on A-R1, test on A-R2 (files r2_*)
%   REGION_TRANSFER("r2")  train on A-R2, test on A-R1 (files r1_from_r2_*)
%
%   Order in which things were done, for an honest report:
%     1  All choices were made on A-R1. The first "r1" run compared sub1_KNN,
%        rf_loc, rf_loc_lte and adaptive (named before the run) and the other
%        models already reported on A-R1.
%     2  The 4G-only models (*_lte) and rf_krige were added AFTER seeing those
%        results. Their A-R2 errors are therefore not an untouched test.
%     3  The "r2" direction had not been run with any MATLAB model before.
%        Stated in advance: rf_lte beats rf_loc_lte there as well.
%   Earlier Python models, no longer in the repository, had already been
%   tested from A-R1 to A-R2.
%
%   Squares occurring in both regions belong to A-R1 only. The models receive
%   NaN instead of the 5G values of the test region.
%
%   Writes to results/:
%     <name>_summary.csv      one row per model (S); bias = mean(prediction - truth)
%     <name>_predictions.csv  test squares, truth and all predictions

arguments
    train_region (1,1) string {mustBeMember(train_region, ["r1", "r2"])}
end

SEED = 1;
root = fileparts(fileparts(mfilename('fullpath')));
out_dir = fullfile(root, 'models', 'results');
addpath(fullfile(root, 'baselines', 'sub1_matlab'));

R1 = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
D = load_model_data("spatial5", "loc_lte");
assert(isequal(R1.row_id, D.row_id), 'Processed files have different rows.');
[R2, Flte, n_shared] = load_r2(root, D.features(3:end));

% Same metre grid as x_m, y_m in the A-R1 table.
EARTH_M = 6371000;
ref_lat = R1.lat(1) - rad2deg(R1.y_m(1) / EARTH_M);
ref_lon = R1.lon(1) - rad2deg(R1.x_m(1) / (EARTH_M * cosd(ref_lat)));
xy2 = EARTH_M * [deg2rad(R2.lon - ref_lon) * cosd(ref_lat), deg2rad(R2.lat - ref_lat)];

n1 = height(R1);
n2 = height(R2);
Xlte = [D.X; R2.lat, R2.lon, Flte];
Xloc = Xlte(:, 1:2);
xy = [R1.x_m, R1.y_m; xy2];
squares = [R1(:, ["lat", "lon", "rsrp"]); R2];

train = (1:n1 + n2)' <= n1;
name = "r2";
if train_region == "r2"
    train = ~train;
    name = "r1_from_r2";
end
test = ~train;
y = squares.rsrp;
y(test) = NaN;
truth = squares.rsrp(test);

A = adaptive_fit_predict(Xloc, Xlte, y, xy, train, test, SEED);
P = table(A.knn, A.rf, A.yhat, 'VariableNames', ["sub1_KNN", "rf_loc_lte", "adaptive"]);
P.rf_loc = fit_predict("rf", Xloc(train, :), y(train), Xloc(test, :), SEED);
P = P(:, ["sub1_KNN", "rf_loc", "rf_loc_lte", "adaptive"]);
for m = ["mean", "tree", "boost"]
    P.(m + "_loc") = fit_predict(m, Xloc(train, :), y(train), Xloc(test, :), SEED);
    P.(m + "_loc_lte") = fit_predict(m, Xlte(train, :), y(train), Xlte(test, :), SEED);
end
P = removevars(P, "mean_loc_lte");      % identical to mean_loc
for m = ["tree", "boost", "rf"]
    P.(m + "_lte") = fit_predict(m, Xlte(train, 3:end), y(train), Xlte(test, 3:end), SEED);
end
[P.rf_krige, correction, range_m] = krige_fit_predict(Xlte(:, 3:end), y, xy, train, test, SEED);
if train_region == "r1"                 % cell rows are only prepared for A-R1
    P.cell = cell_fit_predict(Xlte, y, xy, load_cell_rows(), train, test, [D.fold; zeros(n2, 1)], SEED);
end
for m = ["NN", "RF", "SVR", "GB", "GLM", "GPR_ardse", "GPR_exp"]
    P.("sub1_" + m) = sub1_fit_predict(m, Xloc(train, :), y(train), Xloc(test, :), SEED);
end

err = P{:, :} - truth;
S = table(string(P.Properties.VariableNames)', sqrt(mean(err .^ 2))', mean(abs(err))', mean(err)', ...
    'VariableNames', ["model", "rmse", "mae", "bias"]);
S.n_test(:) = numel(truth);
writetable(S, fullfile(out_dir, name + "_summary.csv"));
writetable([squares(test, :), table(A.dist_m, double(A.use_knn), 'VariableNames', ["dist_m", "used_knn"]), P], ...
    fullfile(out_dir, name + "_predictions.csv"));

fprintf('Train %d, test %d squares (%d shared squares kept in A-R1 only)\n', nnz(train), nnz(test), n_shared);
fprintf('Distance to nearest training square: median %.0f m, max %.0f m. Learned T = %g m\n', ...
    median(A.dist_m), max(A.dist_m), A.T);
fprintf('Kriging range %.0f m, mean absolute correction %.2f dB\n', range_m, mean(abs(correction)));
fprintf('Target mean/std: train %.1f/%.1f dBm, test %.1f/%.1f dBm\n', ...
    mean(y(train)), std(y(train)), mean(truth), std(truth));
disp(S);
end

function [T, F, n_shared] = load_r2(root, features)
% Target and 4G inputs of A-R2, prepared exactly like the A-R1 tables.
raw = readtable(fullfile(root, 'data', 'A-R2_rss_cell.csv'), 'TextType', 'string');
raw1 = readtable(fullfile(root, 'data', 'A-R1_rss_cell.csv'), 'TextType', 'string');
to_key = @(R) round([R.grid_lat, R.grid_lon] * 1e4);

valid = raw(raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44, :);
sub6 = valid(valid.rat == "sub6", :);
[squares, first, g] = unique(to_key(sub6), 'rows');
T = table(sub6.grid_lat(first), sub6.grid_lon(first), accumarray(g, sub6.rsrp_avg, [], @max), ...
    'VariableNames', ["lat", "lon", "rsrp"]);

has_lte = ismember(squares, to_key(valid(valid.rat == "lte", :)), 'rows');
shared = ismember(squares, to_key(raw1), 'rows');
n_shared = nnz(shared & has_lte);
T = T(has_lte & ~shared, :);
F = lte_features(raw, T.lat, T.lon);
F = F{:, features};
end
