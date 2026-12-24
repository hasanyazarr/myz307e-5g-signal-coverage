function D = load_baseline_data(dataset, scheme)
%LOAD_BASELINE_DATA Inputs, target and fixed fold ids for a baseline run.
%
%   D = LOAD_BASELINE_DATA("sub1")         submission #1's own data, 9-fold
%   D = LOAD_BASELINE_DATA("att", scheme)  AT&T sub6 table, scheme is a column
%                                          of data/processed/folds_sub6_r1.csv
%                                          ("random9", "random5", "spatial5")
%
%   D.X        n-by-p inputs, same columns submission #1 uses where available
%   D.y        n-by-1 RSRP (dBm)
%   D.fold     n-by-1 fold id; row i is a test row in fold D.fold(i)
%   D.row_id   n-by-1 row identifier, written next to predictions
%   D.features names of the columns of X

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));

switch dataset
    case "sub1"
        % Same reading and conversion as submission #1's scripts.
        data = readtable(fullfile(root, 'submissions', 'sub1_iisc_2025', 'cleaned2_network_data.xlsx'));
        lat = str2double(data.Lattitude);
        lon = str2double(data.Longitude);
        alt = str2double(data.Altitude);
        D.X = [lat, lon, alt];
        D.y = str2double(data.RSRP_54_);
        D.features = ["lat", "lon", "alt"];

        % Submission #1 uses cvpartition(n, 'KFold', 9) without a seed; we fix one.
        n = numel(D.y);
        rng(42, 'twister');
        cv = cvpartition(n, 'KFold', 9);
        D.fold = zeros(n, 1);
        for k = 1:cv.NumTestSets
            D.fold(test(cv, k)) = k;
        end
        D.row_id = (1:n)';

    case "att"
        T = readtable(fullfile(root, 'data', 'processed', 'att_sub6_r1.csv'));
        F = readtable(fullfile(root, 'data', 'processed', 'folds_sub6_r1.csv'));
        assert(isequal(T.row_id, F.row_id), 'Table and fold file rows differ.');
        % No altitude in the AT&T data: submission #1's inputs minus altitude.
        D.X = [T.lat, T.lon];
        D.y = T.rsrp;
        D.features = ["lat", "lon"];
        D.fold = F.("fold_" + scheme);
        D.row_id = T.row_id;

    otherwise
        error('load_baseline_data:unknownDataset', 'Unknown dataset "%s".', dataset);
end

assert(all(D.fold >= 1), 'Every row needs a fold id.');
end
