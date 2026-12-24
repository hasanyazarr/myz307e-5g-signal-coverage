function F = lte_features(raw, lat, lon)
%LTE_FEATURES Summarize the 4G (LTE) measurements around each grid square.
%
%   F = LTE_FEATURES(raw, lat, lon) returns one row per queried square.
%   raw is the AT&T table: one row per square, cell and frequency.
%   5G rows in raw are ignored, so the prediction target cannot leak in.
%
%   lte_max          strongest LTE signal in the square (dBm)
%   lte_mean         mean over the LTE rows of the square (dBm)
%   lte_n_cells      number of different LTE cells seen in the square
%   lte_low_mid_gap  strongest low-band minus strongest mid-band signal (dB);
%                    a missing band is replaced by lte_max
%   lte_nearby       mean lte_max of all squares within 100 m, itself included

LOW_BAND  = [5110 5330 2425];                               % 700-850 MHz
MID_BAND  = [850 2000 2175 9820 9840 66486 66661 66936];    % 1900-2300 MHz
MIN_SAMPLES = 3;
NEARBY_M = 100;

% Same row filter as the Python data preparation.
keep = raw.rat == "lte" & raw.sample >= MIN_SAMPLES & ...
       raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44;
lte = raw(keep, :);

% Integer keys, so that squares are matched without floating point issues.
to_key = @(la, lo) round([la, lo] * 1e4);
[squares, ~, g] = unique(to_key(lte.grid_lat, lte.grid_lon), 'rows');
n = size(squares, 1);

power = lte.rsrp_avg;
low = power;
low(~ismember(lte.freq, LOW_BAND)) = NaN;    % max() skips NaN
mid = power;
mid(~ismember(lte.freq, MID_BAND)) = NaN;

lte_max     = accumarray(g, power, [n 1], @max);
lte_mean    = accumarray(g, power, [n 1], @mean);
lte_n_cells = accumarray(g, lte.cid, [n 1], @(c) numel(unique(c)));
low_max     = accumarray(g, low, [n 1], @max);
mid_max     = accumarray(g, mid, [n 1], @max);
low_max(isnan(low_max)) = lte_max(isnan(low_max));
mid_max(isnan(mid_max)) = lte_max(isnan(mid_max));
lte_low_mid_gap = low_max - mid_max;

% Square centres in metres (flat-earth approximation, fine at city scale).
deg = squares / 1e4;
m_per_deg = 6371000 * pi / 180;
xy = [deg(:, 2) * cosd(mean(deg(:, 1))), deg(:, 1)] * m_per_deg;
neighbours = rangesearch(xy, xy, NEARBY_M);
lte_nearby = cellfun(@(i) mean(lte_max(i)), neighbours);

[found, row] = ismember(to_key(lat, lon), squares, 'rows');
assert(all(found), 'lte_features:noLte', '%d squares have no LTE measurement.', nnz(~found));

F = table(lte_max, lte_mean, lte_n_cells, lte_low_mid_gap, lte_nearby);
F = F(row, :);
end
