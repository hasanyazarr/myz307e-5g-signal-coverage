function S = extra_lte()
%EXTRA_LTE Do three more 4G inputs improve the main model?
%
%   Runs rf_krige (see krige_fit_predict) with the five 4G inputs and again
%   with eight, on the fixed random9 and spatial5 folds. The three new inputs
%   are always added together:
%     lte_low_max    strongest low-band 4G signal (dBm). The 5G in the data is
%                    near 870 MHz, so low-band 4G is the closest in frequency.
%                    No low band in the square: lte_max, as in lte_features
%     lte_site_dist  distance (m) to the estimated site of the strongest 4G
%                    cell: mean position of the 3 squares where that cell is
%                    strongest. Real tower positions are not in the data
%     lte_n_strong   number of different 4G cells above -90 dBm
%
%   Decision rule, fixed before the first run: the model changes only if
%   rmse_oof is lower on both random9 and spatial5. A-R2 is not used.
%   The three inputs were picked after a look at their correlation with 5G and
%   with the errors of rf_lte on A-R1, so a gain here would be optimistic.
%
%   Repeat 0 uses the seeds of krige_model. It is the first run and the one
%   that decides: the error did not drop on random9, so the rule was not met.
%   Repeats 1 to 9 were added afterwards, with other seeds. They show how much
%   the result depends on chance and do not change the decision. The reason: a
%   rewrite of this file changed lte_site_dist by less than 1e-8 m, and that
%   alone moved the random9 change from +0.011 to -0.007 dB.
%
%   Writes to results/:
%     extra_lte_summary.csv  one row per scheme (S). change = eight minus five
%                            inputs, negative = better. first_* is repeat 0
%                            with its 95% bootstrap interval over squares
%                            (treats squares as independent), mean_* the
%                            average of all repeats
%     extra_lte_runs.csv     error of every repeat
%     extra_lte_oof.csv      new inputs and held-out predictions of repeat 0

REPEATS = 10;
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
out_dir = fullfile(here, 'results');
P = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
raw = readtable(fullfile(root, 'data', 'A-R1_rss_cell.csv'), 'TextType', 'string');
xy = [P.x_m, P.y_m];

S = table();
runs = table();
oof = table(P.row_id, P.rsrp, 'VariableNames', ["row_id", "y"]);
for scheme = ["random9", "spatial5"]
    D = load_model_data(scheme, "lte");
    assert(isequal(P.row_id, D.row_id), 'Processed files have different rows.');
    new = extra_features(raw, P.lat, P.lon, D.X(:, D.features == "lte_max"));
    K = max(D.fold);
    [fold, repeat] = ndgrid(1:K, 0:REPEATS - 1);
    parts = cell(numel(fold), 1);
    parfor j = 1:numel(fold)
        te = D.fold == fold(j);
        y = D.y;
        y(te) = NaN;
        seed = fold(j) + 1000 * repeat(j);
        parts{j} = [krige_fit_predict(D.X, y, xy, ~te, te, seed), ...
            krige_fit_predict([D.X, new{:, :}], y, xy, ~te, te, seed)];
    end
    pred = nan(numel(D.y), 2, REPEATS);
    for j = 1:numel(fold)
        pred(D.fold == fold(j), :, repeat(j) + 1) = parts{j};
    end

    err = pred - D.y;
    total = permute(sqrt(mean(err .^ 2)), [3, 2, 1]);      % repeats x models
    change = diff(total, 1, 2);
    rng(1, 'twister');
    ci = prctile(bootstrp(5000, @(e) diff(sqrt(mean(e .^ 2))), err(:, :, 1)), [2.5, 97.5]);
    S = [S; table(scheme, total(1, 1), total(1, 2), change(1), ci(1), ci(2), ...
        mean(total(:, 1)), mean(total(:, 2)), mean(change), nnz(change < 0), REPEATS, 'VariableNames', ...
        ["scheme", "first_rmse_five", "first_rmse_eight", "first_change", "first_change_low", "first_change_high", ...
        "mean_rmse_five", "mean_rmse_eight", "mean_change", "repeats_better", "repeats"])]; %#ok<AGROW>
    runs = [runs; table(repmat(scheme, REPEATS, 1), (0:REPEATS - 1)', total(:, 1), total(:, 2), change, ...
        'VariableNames', ["scheme", "repeat", "rmse_five", "rmse_eight", "change"])]; %#ok<AGROW>
    oof.(scheme + "_five") = pred(:, 1, 1);
    oof.(scheme + "_eight") = pred(:, 2, 1);
end

writetable(S, fullfile(out_dir, 'extra_lte_summary.csv'));
writetable(runs, fullfile(out_dir, 'extra_lte_runs.csv'));
writetable([oof, new], fullfile(out_dir, 'extra_lte_oof.csv'));
disp(S);
if all(S.first_change < 0)
    fprintf('Rule met: the error drops in both tests.\n');
else
    fprintf('Rule not met: the main model keeps its five inputs.\n');
end
end

function F = extra_features(raw, lat, lon, lte_max)
% The three new inputs. Same row filter as lte_features; 5G rows are ignored.
LOW_BAND = [5110 5330 2425];
STRONG_DBM = -90;
SITE_SQUARES = 3;

lte = raw(raw.rat == "lte" & raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44, :);
to_key = @(la, lo) round([la, lo] * 1e4);
[squares, ~, g] = unique(to_key(lte.grid_lat, lte.grid_lon), 'rows');
n = size(squares, 1);
power = lte.rsrp_avg;

low = power;
low(~ismember(lte.freq, LOW_BAND)) = NaN;    % max() skips NaN
low_max = accumarray(g, low, [n 1], @max);
strong = power > STRONG_DBM;
n_strong = accumarray(g(strong), lte.cid(strong), [n 1], @(c) numel(unique(c)));

xy = [squares(:, 2) * cosd(mean(squares(:, 1)) / 1e4), squares(:, 1)] / 1e4 * 6371000 * pi / 180;
[~, order] = sort(power, 'descend');
[~, first] = unique(g(order), 'stable');
top_cell = nan(n, 1);
top_cell(g(order(first))) = lte.cid(order(first));
site_dist = nan(n, 1);
for i = 1:n
    rows = lte.cid == top_cell(i);
    [where, ~, h] = unique(g(rows));
    [~, best] = sort(accumarray(h, power(rows), [], @max), 'descend');
    site = mean(xy(where(best(1:min(SITE_SQUARES, end))), :), 1);
    site_dist(i) = hypot(xy(i, 1) - site(1), xy(i, 2) - site(2));
end

[found, row] = ismember(to_key(lat, lon), squares, 'rows');
assert(all(found), 'extra_lte:noLte', '%d squares have no LTE measurement.', nnz(~found));
F = table(low_max(row), site_dist(row), n_strong(row), ...
    'VariableNames', ["lte_low_max", "lte_site_dist", "lte_n_strong"]);
missing_low = isnan(F.lte_low_max);
F.lte_low_max(missing_low) = lte_max(missing_low);
end
