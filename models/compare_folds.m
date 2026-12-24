function C = compare_folds(scheme, ours, sub1)
%COMPARE_FOLDS Fold-by-fold RMSE of our models next to submission #1's.
%
%   C = COMPARE_FOLDS("spatial5", ["mean", "tree", "rf"], ["RF", "KNN"])
%
%   ours  models run with run_model; one column per input set
%         (e.g. rf_loc, rf_loc_lte)
%   sub1  models from baselines/sub1_matlab/results (location inputs only),
%         one column each (e.g. sub1_RF)
%
%   One row per test fold, plus a last row "oof" with the error over all
%   held-out predictions (the main result). Every value is read from the
%   result files; nothing is recomputed here.
%
%   Writes results/compare_folds_<scheme>.csv.

arguments
    scheme (1,1) string {mustBeMember(scheme, ["random9", "spatial5"])}
    ours (1,:) string
    sub1 (1,:) string = string.empty
end

here = fileparts(mfilename('fullpath'));
our_dir = fullfile(here, 'results');
sub1_dir = fullfile(fileparts(here), 'baselines', 'sub1_matlab', 'results');

C = table();
for m = ours
    F = readtable(fullfile(our_dir, m + "_fold_rmse.csv"), 'TextType', 'string');
    S = readtable(fullfile(our_dir, m + "_summary.csv"), 'TextType', 'string');
    for inputs = ["loc", "loc_lte"]
        f = F(F.scheme == scheme & F.inputs == inputs, :);
        s = S(S.scheme == scheme & S.inputs == inputs, :);
        C.(m + "_" + inputs) = [sortrows(f, "fold").rmse; s.rmse_oof];
    end
end

if ~isempty(sub1)
    F = readtable(fullfile(sub1_dir, "att_" + scheme + "_fold_rmse.csv"), 'TextType', 'string');
    S = readtable(fullfile(sub1_dir, "att_" + scheme + "_summary.csv"), 'TextType', 'string');
    F = sortrows(F, "fold");
    for m = sub1
        C.("sub1_" + m) = [F.(m); S.rmse_oof(S.model == m)];
    end
end

K = height(C) - 1;
C = [table([string(1:K)'; "oof"], 'VariableNames', "fold"), C];

writetable(C, fullfile(our_dir, "compare_folds_" + scheme + ".csv"));
disp(C);
end
