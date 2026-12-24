function [F, cells] = cell_features(C, xy, source, query)
%CELL_FEATURES Describe every known 5G cell as seen from the query squares.
%
%   C       measured cells (see load_cell_rows)
%   xy      position of every square (metres)
%   source  logical, squares whose 5G measurements may be used
%   query   row numbers of the squares to describe
%
%   F has numel(query) rows per cell, cell after cell in the order of cells:
%     1    signal of the cell at its 5 nearest source squares (weights 1/distance)
%     2    distance to the nearest source square where the cell was measured
%     3    distance to the estimated centre of the cell
%     4-5  east and north offset from that centre
%     6    strongest measurement of the cell
%     7    number of squares where the cell was measured
%   The centre is the mean position of the 3 strongest measurements; real
%   tower positions are not in the data. Cells measured in fewer than 5
%   source squares are left out.

MIN_SQUARES = 5;

use = source(C.square);
square = C.square(use);
cell_id = C.cell(use);
rsrp = C.rsrp(use);

cells = find(accumarray(cell_id, 1) >= MIN_SQUARES);
nq = numel(query);
Q = xy(query, :);
F = nan(nq * numel(cells), 7);
for c = 1:numel(cells)
    mine = cell_id == cells(c);
    P = xy(square(mine), :);
    v = rsrp(mine);
    [idx, d] = knnsearch(P, Q, 'K', 5);
    w = 1 ./ max(d, 1);
    near = sum(w .* reshape(v(idx), size(idx)), 2) ./ sum(w, 2);
    [~, top] = maxk(v, 3);
    offset = Q - mean(P(top, :), 1);
    F((c - 1) * nq + (1:nq), :) = [near, d(:, 1), vecnorm(offset, 2, 2), offset, ...
        repmat([max(v), numel(v)], nq, 1)];
end
end
