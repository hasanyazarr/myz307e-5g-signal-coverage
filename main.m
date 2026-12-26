function main(mode)
%MAIN Predict a 5G coverage map from 4G and nearby 5G measurements.
%
%   MAIN             loads the trained model and runs everything below
%   MAIN("retrain")  trains the model first (overwrites the saved model)
%
%   1  Read the AT&T measurements of two neighbouring regions, R1 and R2.
%   2  Load the model. It was trained on R1 only.
%   3  Predict R2 and compare with the 5G measured there.
%   4  Show the stored results of all four tests next to the two earlier
%      submissions. Nothing is trained for this table.
%   5  Predict 5G in every square with a 4G measurement and draw the map.
%      Writes docs/coverage_map.png.

arguments
    mode (1,1) string {mustBeMember(mode, ["pretrained", "retrain"])} = "pretrained"
end

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'models'));

% 1  Data
R1 = load_region("r1");
R2 = load_region("r2");
fprintf('R1: 4G in %d squares, 5G in %d of them\n', height(R1), nnz(~isnan(R1.rsrp)));
fprintf('R2: 4G in %d squares, 5G in %d of them\n\n', height(R2), nnz(~isnan(R2.rsrp)));

% 2  Model
if mode == "retrain"
    model = train_final_model();
else
    model = load(fullfile(root, 'models', 'trained', 'forest_kriging_r1.mat')).model;
end

% 3  Test on the region that the model has not seen
INPUTS = ["lte_max", "lte_mean", "lte_n_cells", "lte_low_mid_gap", "lte_nearby"];
R1.predicted = krige_predict(model, R1{:, INPUTS}, [R1.x_m, R1.y_m]);
R2.predicted = krige_predict(model, R2{:, INPUTS}, [R2.x_m, R2.y_m]);
err = R2.predicted - R2.rsrp;
err = err(~isnan(err));
M = readtable(fullfile(root, 'models', 'results', 'main_table.csv'), 'TextType', 'string');
stored = M(M.test == "r2" & M.model == "rf_krige", :);
disp('Trained on R1, tested on R2 (dB):');
disp(table([sqrt(mean(err .^ 2)); mean(abs(err)); mean(err)], [stored.rmse; stored.mae; stored.bias], ...
    'VariableNames', ["this_run", "expected"], 'RowNames', ["RMSE", "MAE", "Bias"]));

% 4  All tests, from stored predictions
disp('RMSE of all tests (dB), best model of each submission:');
disp(compare_submissions(M));

% 5  Coverage map
draw_map([R1; R2], min(R1.lat), fullfile(root, 'docs', 'coverage_map.png'));
end

function T = compare_submissions(M)
tests = ["random9", "spatial5", "r2", "r1_from_r2"];
fair = M(~endsWith(M.model, "_orig"), :);       % submission #2 without its errors
best = @(prefix) arrayfun(@(t) min(fair.rmse(fair.test == t & startsWith(fair.model, prefix))), tests)';
T = table(best("sub1_"), best("sub2_"), best("rf_krige"), ...
    'VariableNames', ["submission_1", "submission_2", "ours"], ...
    'RowNames', ["Nearby", "District", "R1 to R2", "R2 to R1"]);
end

function draw_map(S, border_lat, file)
f = figure('Color', 'w', 'Position', [100 100 1000 760]);
theme(f, 'light');
layout = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
panels = {S.rsrp, "Measured 5G"; S.predicted, "Predicted 5G (trained on R1 only)"};
for i = 1:2
    ax = nexttile(layout);
    draw_squares(ax, S, panels{i, 1}, border_lat);
    title(ax, sprintf('%s: %d squares', panels{i, 2}, nnz(~isnan(panels{i, 1}))), 'FontWeight', 'normal');
end
bar = colorbar(ax);
bar.Layout.Tile = 'south';
bar.Ticks = -110:10:-60;
bar.Label.String = 'RSRP (dBm)';
exportgraphics(f, file, 'Resolution', 150);
end

function draw_squares(ax, S, value, border_lat)
% The squares lie on a regular grid of 0.0005 degrees, so the map is an image.
STEP = 5e-4;
row = round((S.lat - min(S.lat)) / STEP) + 1;
col = round((S.lon - min(S.lon)) / STEP) + 1;
Z = accumarray([row, col], value, [], @max, NaN);
lat = min(S.lat) + (0:size(Z, 1) - 1) * STEP;
lon = min(S.lon) + (0:size(Z, 2) - 1) * STEP;
imagesc(ax, lon, lat, Z, 'AlphaData', ~isnan(Z));
axis(ax, 'xy', 'tight');
daspect(ax, [1, cosd(mean(lat)), 1]);           % equal metres in both directions
clim(ax, [-110 -60]);                           % five levels of 10 dB
colormap(ax, [255 185 56; 249 219 109; 126 217 181; 60 155 239; 42 63 168] / 255);
yline(ax, border_lat - STEP / 2, '--', 'R1 (north) / R2 (south)', 'LineWidth', 1.2, ...
    'LabelHorizontalAlignment', 'right', 'LabelVerticalAlignment', 'bottom');
xlabel(ax, 'Longitude');
ylabel(ax, 'Latitude');
end
