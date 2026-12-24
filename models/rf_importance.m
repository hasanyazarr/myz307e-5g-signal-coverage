function imp = rf_importance()
%RF_IMPORTANCE How much the random forest relies on each input.
%
%   Fits the forest (same settings as fit_predict "rf") on all squares with
%   the location + LTE inputs and measures out-of-bag permutation importance:
%   for the squares a tree did not train on, shuffle one input and record how
%   much the error grows. MATLAB scales the growth by its spread over trees,
%   so the value has no unit; larger means the forest relies on it more.
%
%   Out-of-bag squares are scattered at random, so this describes the
%   random-split setting, not prediction inside an unmeasured district.
%   Inputs that carry the same information (e.g. lte_max and lte_mean) share
%   the credit, so each one can look less important than the group is.
%
%   Writes results/rf_importance.csv.

D = load_model_data("random9", "loc_lte");  % fold ids are not used here

rng(1, 'twister');
mdl = TreeBagger(200, D.X, D.y, 'Method', 'regression', 'OOBPredictorImportance', 'on');

imp = table(D.features(:), mdl.OOBPermutedPredictorDeltaError(:), ...
    'VariableNames', ["feature", "importance"]);
imp = sortrows(imp, "importance", "descend");

writetable(imp, fullfile(fileparts(mfilename('fullpath')), 'results', 'rf_importance.csv'));
disp(imp);
end
