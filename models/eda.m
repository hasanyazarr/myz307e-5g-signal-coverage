function eda()
%EDA Describe the AT&T measurements of both regions before any modelling.
%
%   Uses the same squares as the models: at least 3 samples per row, both 4G
%   and 5G measured, and the strongest 5G row of each square as its value.
%   Squares occurring in both regions belong to A-R1 only.
%
%   Writes to results/:
%     eda_overview.csv     one row per region
%     eda_histogram.csv    number of squares per 5 dB of 5G signal
%     eda_samples.csv      number of A-R1 squares per range of sample counts
%     eda_distance.csv     5G difference between two A-R1 squares by distance
%     eda_lte_quarters.csv mean 5G signal of A-R1 squares, from the quarter
%                          with the weakest to the one with the strongest 4G

root = fileparts(fileparts(mfilename('fullpath')));
out_dir = fullfile(root, 'models', 'results');
T = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
P = readtable(fullfile(out_dir, 'r2_predictions.csv'));

raw1 = read_raw(root, 'A-R1');
raw2 = read_raw(root, 'A-R2');
S1 = common_squares(raw1);
S2 = common_squares(raw2);
S2 = S2(~ismember(S2.key, S1.key, 'rows'), :);

% The squares rebuilt here must be the ones used by the models.
S1 = match_rows(S1, T.lat, T.lon);
S2 = match_rows(S2, P.lat, P.lon);
assert(max(abs(S1.rsrp - T.rsrp)) < 1e-6 && isequal(S1.n_samples, T.n_samples), 'A-R1 differs.');
assert(max(abs(S2.rsrp - P.rsrp)) < 1e-6, 'A-R2 differs.');

lte1 = lte_features(raw1, T.lat, T.lon).lte_mean;
lte2 = lte_features(raw2, P.lat, P.lon).lte_mean;
O = [overview("R1", raw1, S1, lte1); overview("R2", raw2, S2, lte2)];
writetable(O, fullfile(out_dir, 'eda_overview.csv'));

edges = (-115:5:-45)';
H = table(edges(1:end-1), edges(2:end), histcounts(S1.rsrp, edges)', histcounts(S2.rsrp, edges)', ...
    'VariableNames', ["from_dbm", "to_dbm", "r1", "r2"]);
assert(sum(H.r1) == height(S1) && sum(H.r2) == height(S2), 'Histogram misses squares.');
writetable(H, fullfile(out_dir, 'eda_histogram.csv'));

edges = [3 10 30 100 300 Inf]';
N = table(edges(1:end-1), edges(2:end) - 1, histcounts(S1.n_samples, edges)', ...
    'VariableNames', ["from_samples", "to_samples", "squares"]);
writetable(N, fullfile(out_dir, 'eda_samples.csv'));

% Every pair of squares once.
distance = pdist([T.x_m, T.y_m])';
difference = pdist(T.rsrp)';
edges = [0 60 100 150 200:100:1200]';
bin = discretize(distance, edges);
ok = ~isnan(bin);
G = table(edges(1:end-1), edges(2:end), accumarray(bin(ok), 1), ...
    accumarray(bin(ok), distance(ok), [], @mean), accumarray(bin(ok), difference(ok), [], @mean), ...
    'VariableNames', ["from_m", "to_m", "pairs", "mean_distance_m", "mean_difference_db"]);
writetable(G, fullfile(out_dir, 'eda_distance.csv'));

quarter = discretize(tiedrank(lte1) / numel(lte1), 0:0.25:1, 'IncludedEdge', 'right');
Q = table((1:4)', accumarray(quarter, 1), accumarray(quarter, lte1, [], @mean), ...
    accumarray(quarter, T.rsrp, [], @mean), ...
    'VariableNames', ["quarter", "squares", "mean_lte_dbm", "mean_sub6_dbm"]);
writetable(Q, fullfile(out_dir, 'eda_lte_quarters.csv'));

disp(rows2vars(O)); disp(H); disp(N); disp(G); disp(Q);
end

function raw = read_raw(root, region)
raw = readtable(fullfile(root, 'data', [region '_rss_cell.csv']), 'TextType', 'string');
end

function S = common_squares(raw)
% Strongest 5G row of every square that also has 4G.
key = round([raw.grid_lat, raw.grid_lon] * 1e4);
keep = raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44;
is_5g = keep & raw.rat == "sub6";
S = table(key(is_5g, :), raw.rsrp_avg(is_5g), raw.sample(is_5g), ...
    'VariableNames', ["key", "rsrp", "n_samples"]);
S = sortrows(S, "rsrp", "descend");
[~, first] = unique(S.key, 'rows', 'first');
S = S(first, :);
S = S(ismember(S.key, key(keep & raw.rat == "lte", :), 'rows'), :);
end

function S = match_rows(S, lat, lon)
[found, row] = ismember(round([lat, lon] * 1e4), S.key, 'rows');
assert(all(found) && height(S) == numel(lat), 'The squares differ from the processed ones.');
S = S(row, :);
end

function O = overview(region, raw, S, lte_mean)
O = table(region, height(raw), sum(raw.sample), height(S), mean(S.rsrp), std(S.rsrp), ...
    min(S.rsrp), max(S.rsrp), mean(S.rsrp < -95), median(S.n_samples), mean(S.n_samples < 10), ...
    corr(lte_mean, S.rsrp), ...
    'VariableNames', ["region", "raw_rows", "raw_samples", "squares", "mean_dbm", "std_db", ...
    "min_dbm", "max_dbm", "share_below_95", "median_samples", "share_under_10_samples", "corr_mean_lte"]);
end
