function tests = test_lte_features
%TEST_LTE_FEATURES Run with runtests('models/tests').
tests = functiontests(localfunctions);
end

function setupOnce(~)
addpath(fileparts(fileparts(mfilename('fullpath'))));
end

function raw = rows(varargin)
% Each input: {lat, lon, rat, freq, cid, sample, rsrp}
raw = cell2table(vertcat(varargin{:}), 'VariableNames', ...
    ["grid_lat", "grid_lon", "rat", "freq", "cid", "sample", "rsrp_avg"]);
raw.rat = string(raw.rat);
end

function test_summary_of_one_square(t)
% Low band 5110, mid band 850; cell 1 is seen on both and counts once.
raw = rows({39.769, -86.145, 'lte', 5110, 1, 5, -80}, ...
           {39.769, -86.145, 'lte', 850, 1, 5, -90}, ...
           {39.769, -86.145, 'lte', 850, 2, 5, -100});
F = lte_features(raw, 39.769, -86.145);
verifyEqual(t, F{1, :}, [-80, -90, 2, 10, -80], 'AbsTol', 1e-9);
end

function test_ignores_5g_and_rarely_sampled_rows(t)
raw = rows({39.769, -86.145, 'lte', 850, 1, 3, -90}, ...
           {39.769, -86.145, 'lte', 850, 2, 2, -60}, ...
           {39.769, -86.145, 'sub6', 174300, 3, 9, -50});
F = lte_features(raw, 39.769, -86.145);
verifyEqual(t, F{1, :}, [-90, -90, 1, 0, -90], 'AbsTol', 1e-9);
end

function test_missing_band_uses_strongest_signal(t)
% No low band; strongest signal is a high-band (LAA) cell.
raw = rows({39.769, -86.145, 'lte', 52740, 1, 5, -70}, ...
           {39.769, -86.145, 'lte', 850, 2, 5, -90});
F = lte_features(raw, 39.769, -86.145);
verifyEqual(t, F.lte_low_mid_gap, 20, 'AbsTol', 1e-9);
end

function test_nearby_uses_squares_within_100_m(t)
% 0.0005 deg latitude is about 56 m, 0.0010 deg is about 111 m.
raw = rows({39.7690, -86.145, 'lte', 850, 1, 5, -90}, ...
           {39.7695, -86.145, 'lte', 850, 1, 5, -80}, ...
           {39.7700, -86.145, 'lte', 850, 1, 5, -50});
F = lte_features(raw, 39.7690, -86.145);
verifyEqual(t, F.lte_nearby, -85, 'AbsTol', 1e-9);
end

function test_square_without_lte_is_an_error(t)
raw = rows({39.769, -86.145, 'lte', 850, 1, 5, -90});
verifyError(t, @() lte_features(raw, 39.800, -86.145), 'lte_features:noLte');
end
