function S = load_region(region)
%LOAD_REGION Every square of a region that has a 4G measurement.
%
%   region  "r1" (A-R1) or "r2" (A-R2). Squares that occur in both regions
%           belong to A-R1 only.
%
%   S has one row per square: lat, lon, x_m, y_m (metre grid of A-R1), the
%   five 4G inputs (see lte_features) and rsrp, the strongest 5G signal in
%   dBm. rsrp is NaN where 5G was not measured.

arguments
    region (1,1) string {mustBeMember(region, ["r1", "r2"])}
end

data_dir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'data');
read_raw = @(name) readtable(fullfile(data_dir, name + "_rss_cell.csv"), 'TextType', 'string');
raw = read_raw("A-" + upper(region));

% Same row filter as the Python data preparation.
valid = raw(raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44, :);
lte = valid(valid.rat == "lte", :);
sub6 = valid(valid.rat == "sub6", :);

% Integer keys, so that squares are matched without floating point issues.
to_key = @(T) round([T.grid_lat, T.grid_lon] * 1e4);
[squares, first] = unique(to_key(lte), 'rows');
[found, square] = ismember(to_key(sub6), squares, 'rows');
S = table(lte.grid_lat(first), lte.grid_lon(first), 'VariableNames', ["lat", "lon"]);
S.rsrp = accumarray(square(found), sub6.rsrp_avg(found), [height(S), 1], @max, NaN);
if region == "r2"
    S = S(~ismember(squares, to_key(read_raw("A-R1")), 'rows'), :);
end

% Same metre grid as x_m, y_m in the A-R1 table.
EARTH_M = 6371000;
R1 = readtable(fullfile(data_dir, 'processed', 'att_sub6_r1.csv'));
ref_lat = R1.lat(1) - rad2deg(R1.y_m(1) / EARTH_M);
ref_lon = R1.lon(1) - rad2deg(R1.x_m(1) / (EARTH_M * cosd(ref_lat)));
S.x_m = EARTH_M * (deg2rad(S.lon - ref_lon) * cosd(ref_lat));
S.y_m = EARTH_M * deg2rad(S.lat - ref_lat);

S = [S(:, ["lat", "lon", "x_m", "y_m"]), lte_features(raw, S.lat, S.lon), S(:, "rsrp")];
end
