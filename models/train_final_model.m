function model = train_final_model()
%TRAIN_FINAL_MODEL Train our model on all 904 squares of A-R1 and save it.
%
%   Same data and seed as region_transfer("r1"), so the saved model gives the
%   A-R2 predictions of the report. main.m loads the file.
%
%   Writes trained/forest_kriging_r1.mat.

SEED = 1;
here = fileparts(mfilename('fullpath'));
P = readtable(fullfile(fileparts(here), 'data', 'processed', 'att_sub6_r1.csv'));
D = load_model_data("spatial5", "lte");
assert(isequal(P.row_id, D.row_id), 'Processed files have different rows.');

all_squares = true(height(P), 1);
[~, ~, ~, model] = krige_fit_predict(D.X, D.y, [P.x_m, P.y_m], all_squares, all_squares, SEED);

out_dir = fullfile(here, 'trained');
if ~isfolder(out_dir)
    mkdir(out_dir);
end
save(fullfile(out_dir, 'forest_kriging_r1.mat'), 'model');
end
