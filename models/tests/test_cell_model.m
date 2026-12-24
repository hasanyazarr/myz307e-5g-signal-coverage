function tests = test_cell_model
%TEST_CELL_MODEL Run with runtests('models/tests').
tests = functiontests(localfunctions);
end

function setupOnce(t)
addpath(fileparts(fileparts(mfilename('fullpath'))));
% 80 squares on a grid, 3 cells whose signal falls with distance.
[gx, gy] = meshgrid(0:50:450, 0:50:350);
t.TestData.xy = [gx(:), gy(:)];
centre = [0 0; 450 0; 200 350];
n = numel(gx);
square = repmat((1:n)', 3, 1);
cell_id = repelem((1:3)', n);
d = vecnorm(t.TestData.xy(square, :) - centre(cell_id, :), 2, 2);
t.TestData.C = struct('square', square, 'cell', cell_id, 'rsrp', -60 - d / 10);
end

function test_features_of_one_cell(t)
% One source square 100 m west of the query is the strongest of five equals.
xy = [0 0; 100 0; 200 0; 300 0; 400 0; 500 0];
C = struct('square', (1:6)', 'cell', ones(6, 1), 'rsrp', [-90; -80; -70; -60; -50; -10]);
[F, cells] = cell_features(C, xy, (1:6)' <= 5, 6);
verifyEqual(t, cells, 1);
w = 1 ./ [500 400 300 200 100];
verifyEqual(t, F(1), sum(w .* [-90 -80 -70 -60 -50]) / sum(w), 'AbsTol', 1e-9);
verifyEqual(t, F(2:7), [100 200 200 0 -50 5], 'AbsTol', 1e-9);
end

function test_rarely_seen_cell_is_left_out(t)
C = t.TestData.C;
extra = struct('square', (1:4)', 'cell', repmat(4, 4, 1), 'rsrp', repmat(-50, 4, 1));
C = struct('square', [C.square; extra.square], 'cell', [C.cell; extra.cell], 'rsrp', [C.rsrp; extra.rsrp]);
[~, cells] = cell_features(C, t.TestData.xy, true(80, 1), 1:3);
verifyEqual(t, cells, (1:3)');
end

function test_test_measurements_do_not_change_predictions(t)
% Overwriting all 5G values of the test squares must have no effect.
C = t.TestData.C;
xy = t.TestData.xy;
y = accumarray(C.square, C.rsrp, [], @max);
fold = mod((1:80)', 4) + 1;
te = fold == 1;
[a, a1] = cell_fit_predict(xy, y, xy, C, ~te, te, fold, 1);
y(te) = 1000;
C.rsrp(te(C.square)) = 1000;
[b, b1] = cell_fit_predict(xy, y, xy, C, ~te, te, fold, 1);
verifyEqual(t, b, a);
verifyEqual(t, b1, a1);
end
