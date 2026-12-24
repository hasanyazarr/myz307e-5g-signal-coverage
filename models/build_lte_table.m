function build_lte_table()
%BUILD_LTE_TABLE Write the LTE inputs of the 904 sub6 squares to a CSV file.
%
%   Rows follow data/processed/att_sub6_r1.csv (same row_id), so the shared
%   table and the fixed folds stay untouched.

root = fileparts(fileparts(mfilename('fullpath')));
raw = readtable(fullfile(root, 'data', 'A-R1_rss_cell.csv'), 'TextType', 'string');
T = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));

F = [T(:, ["row_id", "lat", "lon"]), lte_features(raw, T.lat, T.lon)];
writetable(F, fullfile(root, 'data', 'processed', 'lte_sub6_r1.csv'));
fprintf('Wrote LTE inputs for %d squares.\n', height(F));
end
