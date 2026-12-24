function D = load_model_data(scheme, inputs)
%LOAD_MODEL_DATA Inputs, target and fixed fold ids for our own models.
%
%   scheme  "random9" or "spatial5" (columns of folds_sub6_r1.csv)
%   inputs  "loc"      latitude and longitude only
%           "loc_lte"  location plus the five LTE inputs (see lte_features)
%           "lte"      the five LTE inputs only, no location
%
%   D.X, D.y (5G RSRP, dBm), D.fold, D.row_id, D.features

arguments
    scheme (1,1) string {mustBeMember(scheme, ["random9", "spatial5"])}
    inputs (1,1) string {mustBeMember(inputs, ["loc", "loc_lte", "lte"])}
end

folder = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'data', 'processed');
T = readtable(fullfile(folder, 'att_sub6_r1.csv'));
F = readtable(fullfile(folder, 'folds_sub6_r1.csv'));
L = readtable(fullfile(folder, 'lte_sub6_r1.csv'));
assert(isequal(T.row_id, F.row_id, L.row_id), 'Processed files have different rows.');

D.features = ["lat", "lon"];
D.X = [T.lat, T.lon];
if inputs ~= "loc"
    names = ["lte_max", "lte_mean", "lte_n_cells", "lte_low_mid_gap", "lte_nearby"];
    D.features = [D.features, names];
    D.X = [D.X, L{:, names}];
end
if inputs == "lte"
    D.features = D.features(3:end);
    D.X = D.X(:, 3:end);
end
D.y = T.rsrp;
D.fold = F.("fold_" + scheme);
D.row_id = T.row_id;
end
