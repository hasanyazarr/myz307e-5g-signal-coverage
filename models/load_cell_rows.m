function C = load_cell_rows()
%LOAD_CELL_ROWS Signal of every sub6 5G cell in the 904 modelled squares.
%
%   The usual target keeps only the strongest cell of a square. Here all
%   measured cells are kept, one row per square and cell.
%
%   C.square  row number in att_sub6_r1.csv
%   C.cell    cell number 1..n (n different cid values)
%   C.rsrp    mean RSRP (dBm). A cid seen on both carriers (174270, 174300)
%             counts as one cell with its stronger value.

root = fileparts(fileparts(mfilename('fullpath')));
raw = readtable(fullfile(root, 'data', 'A-R1_rss_cell.csv'), 'TextType', 'string');
T = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));

% Same row filter as the Python data preparation.
raw = raw(raw.rat == "sub6" & raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44, :);

% Integer keys, so that squares are matched without floating point issues.
to_key = @(la, lo) round([la, lo] * 1e4);
[found, square] = ismember(to_key(raw.grid_lat, raw.grid_lon), to_key(T.lat, T.lon), 'rows');
[~, ~, cell_id] = unique(raw.cid(found));
[pairs, ~, g] = unique([square(found), cell_id], 'rows');

C.square = pairs(:, 1);
C.cell = pairs(:, 2);
C.rsrp = accumarray(g, raw.rsrp_avg(found), [], @max);

strongest = accumarray(C.square, C.rsrp, [height(T), 1], @max, NaN);
assert(max(abs(strongest - T.rsrp)) < 1e-6, 'Strongest cell does not match the target table.');
end
