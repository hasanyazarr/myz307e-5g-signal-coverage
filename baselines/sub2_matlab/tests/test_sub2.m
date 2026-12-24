function tests = test_sub2
%TEST_SUB2 Run with runtests('baselines/sub2_matlab/tests').
tests = functiontests(localfunctions);
end

function setupOnce(t)
t.applyFixture(matlab.unittest.fixtures.PathFixture(fileparts(fileparts(mfilename('fullpath')))));
end

function test_orig_models_match_the_submission_code(t)
% Runs the submission's own *_coverage.m files on synthetic data: five cells
% on a grid, so that many points share a row or column with the base station.
source = fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), ...
    'submissions', 'sub2_sjtu_2022');
folder = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
for f = ["LDPL_coverage", "OK_coverage", "OKD_coverage", "indx2lat", "lat2dis"]
    copyfile(fullfile(source, f + ".m"), folder);
end
% The submission's fit needs a toolbox we do not have; same curve and start.
writelines(["function [f, gof] = semivariogram_Fit(x, y)"
    "gof = [];"
    "curve = @(p, x) p(2) * (1 - exp(-x / p(1)));"
    "p = nlinfit(x, y, curve, [0.392227019534168 0.655477890177557]);"
    "f = @(x) curve(p, x);"
    "end"], fullfile(folder, "semivariogram_Fit.m"));
t.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture(folder));
t.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
    {'stats:nlinfit:ModelConstantWRTParam', 'MATLAB:rankDeficientMatrix'}));

rng(1, 'twister');
[i, j] = ndgrid(10:20:170, 10:20:170);      % 81 points per cell
L = [];
y = [];
cid = [];
dit_fd = zeros(5, 3);
ID_dict = zeros(302, 884);
for c = 1:5
    P = indx2lat_grid(i(:), j(:) + 175 * (c - 1));
    v = -75 + 10 * randn(numel(i), 1);
    [~, b] = max(v);
    dit_fd(c, :) = [60560 + c, P(b, :)];
    ID_dict(sub2ind(size(ID_dict), [45; 83; 121], 175 * (c - 1) + [66; 104; 27])) = 60560 + c;
    L = [L; P]; %#ok<AGROW>
    y = [y; v]; %#ok<AGROW>
    cid = [cid; repmat(60560 + c, numel(v), 1)]; %#ok<AGROW>
end
M = zeros(numel(y), 28);
M(:, [14 15 27 21 28]) = [L, y, cid, repmat(datenum(2012, 9, 13), numel(y), 1)]; %#ok<DATNM>
train = array2table(M);
save train.mat train
save dit_fd.mat dit_fd
save ID_dict.mat ID_dict

[qi, qj] = find(ID_dict);
Q = indx2lat_grid(qi, qj);
for method = ["LDPL", "OK", "OKD"]
    map = feval(method + "_coverage", {'2012-09-13 00:00:00'});
    expected = map(sub2ind(size(map), qi, qj));
    verifyEqual(t, sub2_fit_predict(method + "_orig", L, y, cid, Q), expected, 'RelTol', 1e-6);
end
end

function test_kriging_returns_the_measurement_at_a_known_square(t)
[L, y, cid] = one_cell();
verifyEqual(t, sub2_fit_predict("OK", L, y, cid, L), y, 'AbsTol', 1e-6);
other = y < max(y);     % path loss is undefined at the station itself
verifyEqual(t, sub2_fit_predict("OKD", L, y, cid, L(other, :)), y(other), 'AbsTol', 1e-6);
end

function test_ldpl_recovers_a_path_loss_law(t)
% -60 dBm at the station and exponent 2; the row and column of the station
% must count like all other squares.
[L, ~, cid] = one_cell();
d = hypot(100000 * (L(:, 1) - L(40, 1)), 111320 * (L(:, 2) - L(40, 2)));
y = -60 - 20 * log10(max(d, 1));
Q = L(40, :) + [0.0012 0.0007];
expected = -60 - 20 * log10(hypot(120, 111320 * 0.0007));
verifyEqual(t, sub2_fit_predict("LDPL", L, y, cid, Q), expected, 'AbsTol', 1e-6);
end

function test_pca_removes_the_location_from_gpr(t)
% Two cells side by side, signal falling from west to east inside each.
[L, ~, ~] = one_cell();
cid = 300 + 200 * (L(:, 2) > -86.158);
y = -80 - 4000 * (L(:, 2) + 86.16);
Q = L(1, :) + [0.0002 0.0001; 0.0032 0.0011];      % both in the western cell
pca_only = sub2_fit_predict("GPR_orig", L, y, cid, Q);
verifyEqual(t, pca_only(1), pca_only(2), 'AbsTol', 0.01);
expected = -80 - 4000 * (Q(:, 2) + 86.16);
verifyEqual(t, sub2_fit_predict("GPR", L, y, cid, Q), expected, 'AbsTol', 0.5);
end

function test_small_cell_is_replaced_by_the_nearest_large_cell(t)
[L, y, cid] = one_cell();
Q = L(1, :) - 0.01;
expected = sub2_fit_predict("OK", L, y, cid, Q);
small = Q + 0.0001 * (1:9)';
actual = sub2_fit_predict("OK", [L; small], [y; -40 * ones(9, 1)], [cid; 2 * ones(9, 1)], Q);
verifyEqual(t, actual, expected, 'AbsTol', 1e-9);
end

function [L, y, cid] = one_cell()
rng(2, 'twister');
[a, b] = ndgrid(0:8, 0:8);
L = [39.77 + 0.0005 * a(:), -86.16 + 0.0005 * b(:)];
y = -80 + 8 * randn(numel(a), 1);
cid = ones(numel(a), 1);
end

function P = indx2lat_grid(i, j)
% indx2lat.m for many points; both sides then use identical coordinates.
P = [(10000 * 35.5011 + i - 1) / 10000, (10000 * 23.9905 + j - 1) / 10000];
end
