function tests = test_krige
%TEST_KRIGE Run with runtests('models/tests').
tests = functiontests(localfunctions);
end

function setupOnce(t)
addpath(fileparts(fileparts(mfilename('fullpath'))));
% The 4G input explains half of the signal; the west is 10 dB weaker than
% the 4G input alone suggests.
rng(1, 'twister');
[gx, gy] = meshgrid(0:50:950, 0:50:450);
t.TestData.xy = [gx(:), gy(:)];
t.TestData.X = 20 * rand(numel(gx), 1);
t.TestData.y = -90 + t.TestData.X - 10 * (gx(:) < 500);
end

function test_test_measurements_are_not_used(t)
y = t.TestData.y;
test = mod((1:numel(y))', 5) == 0;
a = krige_fit_predict(t.TestData.X, y, t.TestData.xy, ~test, test, 1);
y(test) = NaN;
b = krige_fit_predict(t.TestData.X, y, t.TestData.xy, ~test, test, 1);
verifyEqual(t, b, a);
end

function test_corrects_nearby_and_fades_far_away(t)
% Last two squares: one inside the weak western half, one 20 km away.
xy = [t.TestData.xy; 225 225; 20000 225];
X = [t.TestData.X; 10; 10];
y = [t.TestData.y; NaN; NaN];
test = (1:numel(y))' > numel(t.TestData.y);
[~, correction] = krige_fit_predict(X, y, xy, ~test, test, 1);
verifyLessThan(t, correction(1), -3);
verifyEqual(t, correction(2), 0, 'AbsTol', 0.1);
end
