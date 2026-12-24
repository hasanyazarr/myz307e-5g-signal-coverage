function S = krige_no_lte()
%KRIGE_NO_LTE Ablation: what is left of the main model without 4G inputs?
%
%   krige_loc     kriging of the 5G values only: one Gaussian process on the
%                 position in metres, same kernel as in rf_krige. Unlike there
%                 it has a constant term, because far from every measurement it
%                 has to fall back to the average signal, not to 0 dBm.
%   rf_loc_krige  rf_krige with latitude and longitude as forest inputs in
%                 place of the 4G inputs, everything else unchanged.
%
%   Run to explain rf_krige, after its results were known; the main model was
%   not chosen with it. Same four tests as main_table. The A-R2 squares are
%   read from r2_predictions.csv (region_transfer). The models receive NaN
%   instead of the 5G values of the test squares.
%
%   Writes to results/:
%     krige_no_lte_summary.csv      one row per test and model (S)
%     krige_no_lte_predictions.csv  every test square, truth and predictions

SEED = 1;
here = fileparts(mfilename('fullpath'));
out_dir = fullfile(here, 'results');
R1 = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
R2 = readtable(fullfile(out_dir, 'r2_predictions.csv'));

% Same metre grid as x_m, y_m in the A-R1 table.
EARTH_M = 6371000;
ref_lat = R1.lat(1) - rad2deg(R1.y_m(1) / EARTH_M);
ref_lon = R1.lon(1) - rad2deg(R1.x_m(1) / (EARTH_M * cosd(ref_lat)));
xy = [R1.x_m, R1.y_m; ...
    EARTH_M * [deg2rad(R2.lon - ref_lon) * cosd(ref_lat), deg2rad(R2.lat - ref_lat)]];
loc = [R1.lat, R1.lon; R2.lat, R2.lon];
y = [R1.rsrp; R2.rsrp];
in_r1 = (1:numel(y))' <= height(R1);

S = table();
P = table();
for test = ["random9", "spatial5", "r2", "r1_from_r2"]
    % fold > 0: held out in that fold; 0: always training; NaN: not used
    if test == "r2"
        fold = double(~in_r1);
    elseif test == "r1_from_r2"
        fold = double(in_r1);
    else
        D = load_model_data(test, "loc");
        assert(isequal(R1.row_id, D.row_id), 'Processed files have different rows.');
        fold = [D.fold; nan(height(R2), 1)];
    end
    K = max(fold);
    parts = cell(K, 1);
    range_m = nan(K, 1);
    parfor k = 1:K
        te = fold == k;
        tr = ~te & ~isnan(fold);
        yk = y;
        yk(te) = NaN;
        seed = k;
        if K == 1
            seed = SEED;
        end
        gp = fitrgp(xy(tr, :), yk(tr), 'KernelFunction', 'exponential', 'BasisFunction', 'constant');
        range_m(k) = gp.KernelInformation.KernelParameters(1);
        parts{k} = [predict(gp, xy(te, :)), krige_fit_predict(loc, yk, xy, tr, te, seed)];
    end
    pred = nan(numel(y), 2);
    for k = 1:K
        pred(fold == k, :) = parts{k};
    end

    rows = fold > 0;
    err = pred(rows, :) - y(rows);
    fold_rmse = splitapply(@(e) sqrt(mean(e .^ 2, 1)), err, fold(rows));
    model = ["krige_loc"; "rf_loc_krige"];
    S = [S; table(repmat(test, 2, 1), model, repmat(nnz(rows), 2, 1), ...
        sqrt(mean(err .^ 2))', mean(abs(err))', (1 - sum(err .^ 2) / sum((y(rows) - mean(y(rows))) .^ 2))', ...
        mean(fold_rmse, 1)', std(fold_rmse, 0, 1)', [median(range_m); NaN], 'VariableNames', ...
        ["test", "model", "n_test", "rmse_db", "mae_db", "r2_score", "rmse_fold_mean", "rmse_fold_std", "range_m"])]; %#ok<AGROW>
    P = [P; table(repmat(test, nnz(rows), 1), loc(rows, 1), loc(rows, 2), y(rows), pred(rows, 1), pred(rows, 2), ...
        'VariableNames', ["test", "lat", "lon", "y", "krige_loc", "rf_loc_krige"])]; %#ok<AGROW>
end

writetable(S, fullfile(out_dir, 'krige_no_lte_summary.csv'));
writetable(P, fullfile(out_dir, 'krige_no_lte_predictions.csv'));
disp(S);
end
