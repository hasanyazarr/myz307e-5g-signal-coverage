function make_report_inputs()
%MAKE_REPORT_INPUTS Numbers, tables and figures of the report.
%
%   Nothing is trained here. Everything is read from the stored results, so
%   that no number in main.tex is typed by hand. Run models/eda.m and
%   models/main_table.m first if the results have changed.
%
%   Writes to report/generated/:
%     numbers.tex        one LaTeX command per number used in the text
%     table_*.tex        table rows
%     fig_*.pdf          figures

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
out = fullfile(here, 'generated');
if ~isfolder(out)
    mkdir(out);
end
D = load_all(root);
write_numbers(D, out);
write_tables(D, out);
draw_figures(D, out);
end

% ------------------------------------------------------------------- input

function D = load_all(root)
res = @(f) readtable(fullfile(root, 'models', 'results', f), 'TextType', 'string');
pro = @(f) readtable(fullfile(root, 'data', 'processed', f));
D.R1 = pro('att_sub6_r1.csv');
D.F = pro('folds_sub6_r1.csv');
D.P2 = res('r2_predictions.csv');
D.M = res('main_table.csv');
D.regions = res('main_table_regions.csv');
D.K = res('krige_no_lte_summary.csv');
D.folds = res('rf_krige_fold_rmse.csv');
D.ours_cv = res('rf_krige_summary.csv');
D.sens = res('krige_sensitivity_summary.csv');
D.gain = res('krige_sensitivity_gain.csv');
D.eda = res('eda_overview.csv');
D.eda_dist = res('eda_distance.csv');
D.train = res('train_error.csv');
D.trees = res('tree_curves.csv');
D.seeds = res('extra_lte_runs.csv');
D.extra = res('extra_lte_summary.csv');
D.tabpfn = res('tabpfn_trial.csv');     % trial run outside this repository
sub1 = fullfile(root, 'baselines', 'sub1_matlab', 'results');
D.rep = readtable(fullfile(sub1, 'sub1_random9_summary.csv'), 'TextType', 'string');
D.n_sub1 = height(readtable(fullfile(sub1, 'sub1_random9_oof.csv')));
D.sub1_cv.random9 = readtable(fullfile(sub1, 'att_random9_summary.csv'), 'TextType', 'string');
D.sub1_cv.spatial5 = readtable(fullfile(sub1, 'att_spatial5_summary.csv'), 'TextType', 'string');
sub2 = fullfile(root, 'baselines', 'sub2_matlab', 'results');
D.sub2_cv = readtable(fullfile(sub2, 'sub2_summary.csv'), 'TextType', 'string');
D.sub2_r2 = readtable(fullfile(sub2, 'att_r2_oof.csv'));

raw = readtable(fullfile(root, 'data', 'A-R1_rss_cell.csv'), 'TextType', 'string');
raw = raw(raw.sample >= 3 & raw.rsrp_avg >= -140 & raw.rsrp_avg <= -44, :);
D.n_sub6 = height(unique(raw(raw.rat == "sub6", ["grid_lat", "grid_lon"])));
D.lte = groupsummary(raw(raw.rat == "lte", :), ["grid_lat", "grid_lon"], "max", "rsrp_avg");

% Metre grid of the x_m, y_m columns, also for the other squares.
EARTH_M = 6371000;
lat0 = D.R1.lat(1) - rad2deg(D.R1.y_m(1) / EARTH_M);
lon0 = D.R1.lon(1) - rad2deg(D.R1.x_m(1) / (EARTH_M * cosd(lat0)));
to_xy = @(lat, lon) EARTH_M * [deg2rad(lon - lon0) * cosd(lat0), deg2rad(lat - lat0)];
D.xy1 = [D.R1.x_m, D.R1.y_m];
D.xy2 = to_xy(D.P2.lat, D.P2.lon);
D.xy_lte = to_xy(D.lte.grid_lat, D.lte.grid_lon);
D.cell = to_xy(lat0 + 0.0005, lon0 + 0.0005);       % width, height of a square

% Median distance from a hidden square to the nearest training square.
d = squareform(pdist(D.xy1));
for test = ["random9", "spatial5"]
    fold = D.F.("fold_" + test);
    e = d;
    e(fold == fold') = Inf;
    D.near.(test) = median(min(e, [], 2));
end
e = pdist2(D.xy2, D.xy1);
D.near.r2 = median(min(e, [], 2));
D.near.r1_from_r2 = median(min(e, [], 1));
end

function v = metric(D, test, model, column)
v = D.M.(column)(D.M.test == test & D.M.model == model);
assert(isscalar(v), '%s / %s not found.', test, model);
end

function [model, v] = best_of(D, test, prefix)
% Lowest RMSE among the fair (repaired) models of a submission.
T = D.M(D.M.test == test & startsWith(D.M.model, prefix) & ~endsWith(D.M.model, "_orig"), :);
[v, i] = min(T.rmse);
model = T.model(i);
end

% ----------------------------------------------------------------- numbers

function write_numbers(D, out)
fid = fopen(fullfile(out, 'numbers.tex'), 'w');
closer = onCleanup(@() fclose(fid));
fprintf(fid, '%% Written by make_report_inputs.m. Do not edit.\n');
put = @(name, fmt, v) fprintf(fid, '\\newcommand{\\%s}{%s}\n', name, strrep(sprintf(fmt, v), '-', '\ensuremath{-}'));
count = @(name, v) fprintf(fid, '\\newcommand{\\%s}{%s}\n', name, thousands(v));

TESTS = ["random9", "spatial5", "r2", "r1_from_r2"];
TAGS = ["Rand", "Dist", "RtwoFwd", "RtwoRev"];
for i = 1:4
    t = TESTS(i);
    ours = metric(D, t, "rf_krige", "rmse");
    [m1, v1] = best_of(D, t, "sub1_");
    [m2, v2] = best_of(D, t, "sub2_");
    best = min(v1, v2);
    models = [m1, m2];
    fprintf('%-11s ours %.2f, %s %.2f, %s %.2f\n', t, ours, m1, v1, m2, v2);
    put("ours" + TAGS(i), '%.2f', ours);
    put("best" + TAGS(i), '%.2f', best);
    put("gain" + TAGS(i), '%.0f', 100 * (1 - ours / best));
    put("oursMae" + TAGS(i), '%.2f', metric(D, t, "rf_krige", "mae"));
    put("bestMae" + TAGS(i), '%.2f', metric(D, t, models(1 + (v2 < v1)), "mae"));
    put("weak" + TAGS(i), '%.2f', metric(D, t, "rf_krige", "weak_f1"));
    put("bestWeak" + TAGS(i), '%.2f', metric(D, t, models(1 + (v2 < v1)), "weak_f1"));
    put("rfLoc" + TAGS(i), '%.2f', metric(D, t, "rf_loc", "rmse"));
    put("rfLte" + TAGS(i), '%.2f', metric(D, t, "rf_lte", "rmse"));
    count("near" + TAGS(i), D.near.(t));
end
% The text names these models as the best baselines.
assert(best_of(D, "random9", "sub1_") == "sub1_GPR_exp" && best_of(D, "spatial5", "sub1_") == "sub1_KNN" && ...
    best_of(D, "r2", "sub2_") == "sub2_OKD" && best_of(D, "r1_from_r2", "sub1_") == "sub1_GPR_exp");
put('biasOurs', '%.1f', metric(D, "r2", "rf_krige", "bias"));
put('biasBest', '%.1f', metric(D, "r2", "sub2_OKD", "bias"));
put('subTwoMaeRand', '%.2f', metric(D, "random9", "sub2_GPR", "mae"));

orig = D.M.rmse(ismember(D.M.model, ["sub2_OK_orig", "sub2_OKD_orig"]));
put('origMin', '%.0f', min(orig));
put('origMax', '%.0f', max(orig));

% Error on the training squares, for the models trained on all of R1.
for m = ["rf_loc", "Loc"; "rf_lte", "Lte"; "rf_krige", "Ours"; "sub1_GPR_exp", "SubOne"; "sub2_GPR", "SubTwo"]'
    put("train" + m(2), '%.1f', D.train.rmse_train(D.train.scheme == "all_r1" & D.train.model == m(1)));
end

for r = 1:2
    tag = ["Rone", "Rtwo"];
    tag = tag(r);
    E = D.eda(r, :);
    count("squares" + tag, E.squares);
    count("rows" + tag, E.raw_rows);
    put("samples" + tag, '%.1f', E.raw_samples / 1e6);
    put("mean" + tag, '%.1f', E.mean_dbm);
    put("std" + tag, '%.1f', E.std_db);
    put("weakShare" + tag, '%.0f', 100 * E.share_below_95);
    put("medSamples" + tag, '%.0f', E.median_samples);
    put("few" + tag, '%.0f', 100 * E.share_under_10_samples);
    put("corr" + tag, '%.2f', E.corr_mean_lte);
end
put('diffNear', '%.1f', D.eda_dist.mean_difference_db(1));
put('diffFar', '%.1f', D.eda_dist.mean_difference_db(D.eda_dist.from_m == 600));
count('subOneRows', D.n_sub1);

weak = D.P2.rsrp < -95;
put('weakSquares', '%d', nnz(weak));
put('weakFoundOurs', '%d', nnz(weak & D.P2.rf_krige < -95));
put('weakFoundBest', '%d', nnz(weak & D.sub2_r2.OKD < -95));
put('weakFalseOurs', '%d', nnz(~weak & D.P2.rf_krige < -95));
put('weakFalseBest', '%d', nnz(~weak & D.sub2_r2.OKD < -95));
put('weakPrecOurs', '%.0f', 100 * mean(weak(D.P2.rf_krige < -95)));
put('weakPrecBest', '%.0f', 100 * mean(weak(D.sub2_r2.OKD < -95)));
put('weakRecOurs', '%.0f', 100 * mean(D.P2.rf_krige(weak) < -95));
put('weakRecBest', '%.0f', 100 * mean(D.sub2_r2.OKD(weak) < -95));
put('weakAll', '%.2f', 2 * nnz(weak) / (nnz(weak) + numel(weak)));     % F1 of calling every square weak
f1 = @(t) max(D.M.weak_f1(D.M.test == t & startsWith(D.M.model, "sub") & ~endsWith(D.M.model, "_orig")));
put('topWeakRand', '%.2f', f1("random9"));
put('topWeakDist', '%.2f', f1("spatial5"));
assert(f1("r2") == metric(D, "r2", "sub2_OKD", "weak_f1"), 'The text says that this baseline has the highest F1 score.');

G = D.gain(D.gain.scheme == "spatial", :);
put('spatialSplits', '%d', sum(G.splits(G.reference == "sub1_KNN")));
base = ["sub1_KNN", "sub1_GPR_exp", "sub2_GPR"];
assert(all(G.wins(ismember(G.reference, base)) == G.splits(ismember(G.reference, base))), ...
    'The text says that every spatial split is won.');
put('gainSplitMin', '%.1f', min(G.gain_mean(ismember(G.reference, base))));
put('gainSplitMax', '%.1f', max(G.gain_mean(ismember(G.reference, base))));
put('splitMaps', '%d', sum(G.distinct(G.reference == "sub1_KNN")));

% Boosting overfits, the forest does not (errors after 50 and 200 trees).
trees = @(model, test, n, column) D.trees.(column)(D.trees.model == model & D.trees.scheme == test & D.trees.trees == n);
for n = [50, 200]
    tag = "Fifty";
    if n == 200
        tag = "End";
    end
    put("boostTrain" + tag, '%.1f', trees("boost", "random9", n, "rmse_train"));
    put("boostNear" + tag, '%.1f', trees("boost", "random9", n, "rmse_val"));
    put("boostDist" + tag, '%.1f', trees("boost", "spatial5", n, "rmse_val"));
end
late = D.trees(D.trees.model == "rf" & D.trees.trees >= 30, :);
for test = ["random9", "spatial5"]
    assert(range(late.rmse_val(late.scheme == test)) < 0.1, 'The text says that the forest stays level.');
end

% Our model with ten random seeds.
for t = ["random9", "Rand"; "spatial5", "Dist"]'
    v = D.seeds.rmse_five(D.seeds.scheme == t(1));
    assert(numel(v) == 10, 'The text says ten seeds.');
    put("seedMin" + t(2), '%.2f', min(v));
    put("seedMax" + t(2), '%.2f', max(v));
end

% Models that were tried and not kept.
put('biasLocLte', '%.1f', metric(D, "r2", "rf_loc_lte", "bias"));
put('biasLte', '%.1f', metric(D, "r2", "rf_lte", "bias"));
for t = ["random9", "Rand"; "spatial5", "Dist"]'
    E = D.extra(D.extra.scheme == t(1), :);
    put("extraFive" + t(2), '%.2f', E.mean_rmse_five);
    put("extraEight" + t(2), '%.2f', E.mean_rmse_eight);
    for v = ["v2", "Two"; "v3.5", "Three"]'
        tab = D.tabpfn.rmse_krige(D.tabpfn.version == v(1) & D.tabpfn.test == t(1));
        gain = metric(D, t(1), "rf_krige", "rmse") - tab;
        assert(gain > 0 && gain < 0.2, 'The text says that TabPFN is better by less than 0.2 dB.');
        put("tab" + v(2) + t(2), '%.2f', tab);
    end
end
assert(D.extra.first_change(D.extra.scheme == "random9") > 0, 'The text says that the first run did not improve.');

R = D.regions;
won = R.rf_krige < R.sub1_KNN;
put('districtsWon', '%s', words(nnz(won)));
lost = find(~won);
assert(isscalar(lost), 'The text says that one district is lost.');
put('lostOurs', '%.2f', R.rf_krige(lost));
put('lostKnn', '%.2f', R.sub1_KNN(lost));
put('rangeMin', '%.0f', min(D.folds.range_m));
put('rangeMax', '%.0f', max(D.folds.range_m));

rep = D.rep(~isnan(D.rep.reported_rmse) & D.rep.model ~= "GPR_exp", :);
change = 100 * (rep.sub1_protocol_rmse ./ rep.reported_rmse - 1);
gp = D.rep(D.rep.model == "GPR_exp", :);
put('gpReported', '%.2f', gp.reported_rmse);
put('gpRerun', '%.2f', gp.rmse_oof);
put('repClose', '%s', words(nnz(abs(change) < 5)));
put('repAll', '%s', words(height(rep)));
count('squaresFour', height(D.lte));
count('squaresFive', D.n_sub6);
end

function s = words(n)
names = ["one", "two", "three", "four", "five", "six", "seven", "eight"];
s = names(n);
end

function s = thousands(v)
s = regexprep(sprintf('%d', round(v)), '(\d)(?=(\d{3})+$)', '$1,');
end

% ------------------------------------------------------------------ tables

function write_tables(D, out)
% Reproduction of submission #1 on its own data.
names = dictionary(["NN", "RF", "SVR", "GB", "KNN", "GLM"], ["Neural network", "Random forest", ...
    "Support vector regression", "Gradient boosting", "Nearest neighbours", "Linear model"]);
rows = strings(0);
for m = keys(names)'
    r = D.rep(D.rep.model == m, :);
    change = 100 * (r.sub1_protocol_rmse / r.reported_rmse - 1);
    rows(end + 1) = sprintf('%s & %.2f & %.2f & $%+.1f$\\%% & %.2f \\\\', names(m), r.reported_rmse, ...
        r.sub1_protocol_rmse, change, r.rmse_oof); %#ok<AGROW>
end
save_rows(out, 'table_reproduction.tex', rows);

% All models on all tests.
groups = {
    "Submission \#1", ["sub1_NN", "sub1_RF", "sub1_SVR", "sub1_GB", "sub1_KNN", "sub1_GLM", "sub1_GPR_ardse", "sub1_GPR_exp"], ...
        ["Neural network", "Random forest", "Support vector regr.", "Gradient boosting", "Nearest neighbours", ...
         "Linear model", "Gaussian process, ARD", "Gaussian process, exp."];
    "Submission \#2", ["sub2_LDPL", "sub2_OK", "sub2_OKD", "sub2_GPR"], ...
        ["Path loss", "Kriging", "Path loss + kriging", "Gaussian process, RQ"];
    "Ours", "rf_krige", "4G forest + kriging"};
all_models = [groups{:, 2}];
low = @(t) min(arrayfun(@(m) round(metric(D, t, m, "rmse"), 2), all_models));
rows = strings(0);
for g = 1:3
    for i = 1:numel(groups{g, 2})
        m = groups{g, 2}(i);
        s = "";
        if i == 1
            s = groups{g, 1};
        end
        s = s + " & " + groups{g, 3}(i);
        for t = ["random9", "spatial5", "r2", "r1_from_r2"]
            v = round(metric(D, t, m, "rmse"), 2);
            cellv = sprintf('%.2f', v);
            if v == low(t)
                cellv = sprintf('\\textbf{%.2f}', v);
            end
            s = s + " & " + cellv + sprintf(' & %.2f', metric(D, t, m, "mae"));
            if ismember(t, ["random9", "spatial5"])
                s = s + sprintf(' & $%.2f \\pm %.2f$', fold_stats(D, t, m));
            end
        end
        rows(end + 1) = s + " \\"; %#ok<AGROW>
    end
    if g < 3
        rows(end + 1) = "\midrule"; %#ok<AGROW>
    end
end
save_rows(out, 'table_results.tex', rows);

% What each part of the model contributes.
kr = @(t, m) D.K.rmse_db(D.K.test == t & D.K.model == m);
parts = {"Forest on location", @(t) metric(D, t, "rf_loc", "rmse");
         "Forest on location + kriging", @(t) kr(t, "rf_loc_krige");
         "Kriging only", @(t) kr(t, "krige_loc");
         "Forest on 4G", @(t) metric(D, t, "rf_lte", "rmse");
         "Forest on 4G + kriging (ours)", @(t) metric(D, t, "rf_krige", "rmse")};
tests = ["random9", "spatial5", "r2", "r1_from_r2"];
V = zeros(size(parts, 1), 4);
for i = 1:size(parts, 1)
    V(i, :) = round(arrayfun(parts{i, 2}, tests), 2);
end
rows = strings(0);
for i = 1:size(parts, 1)
    s = parts{i, 1};
    for j = 1:4
        if V(i, j) == min(V(:, j))
            s = s + sprintf(' & \\textbf{%.2f}', V(i, j));
        else
            s = s + sprintf(' & %.2f', V(i, j));
        end
    end
    rows(end + 1) = s + " \\"; %#ok<AGROW>
end
save_rows(out, 'table_parts.tex', rows);

% Models that were tried and not kept. The per-cell model was not run from R2 to R1.
tried = ["tree_lte", "Single tree on 4G"; "boost_lte", "Gradient boosting on 4G"; ...
    "rf_loc_lte", "Forest on location and 4G"; "adaptive", "Switching model"; "cell", "Per-cell model"; ...
    "rf_krige", "Final model"];
rows = strings(0);
for m = tried'
    s = m(2);
    for t = tests
        v = D.M.rmse(D.M.test == t & D.M.model == m(1));
        if isempty(v)
            s = s + " & --";
        elseif m(1) == "rf_krige"
            s = s + sprintf(' & \\textbf{%.2f}', v);
        else
            assert(v > metric(D, t, "rf_krige", "rmse"), 'The text says that these models have higher errors.');
            s = s + sprintf(' & %.2f', v);
        end
    end
    rows(end + 1) = s + " \\"; %#ok<AGROW>
end
save_rows(out, 'table_tried.tex', rows);
end

function v = fold_stats(D, test, model)
% Mean and standard deviation of the RMSE over the held-out folds.
if model == "rf_krige"
    T = D.ours_cv(D.ours_cv.scheme == test, :);
elseif startsWith(model, "sub1_")
    T = D.sub1_cv.(test);
    T = T(T.model == extractAfter(model, "sub1_"), :);
else
    T = D.sub2_cv(D.sub2_cv.test == test & D.sub2_cv.model == extractAfter(model, "sub2_"), :);
end
assert(height(T) == 1, 'No fold results for %s.', model);
v = [T.rmse_fold_mean, T.rmse_fold_std];
end

function save_rows(out, name, rows)
writelines(["% Written by make_report_inputs.m. Do not edit."; rows(:)], fullfile(out, name));
end

% ----------------------------------------------------------------- figures

function draw_figures(D, out)
INK = hex('16224F');
OURS = hex('E4532B');
SUB1 = hex('7F90C6');
SUB2 = hex('2F9E8F');
GREY = hex('C3CCE3');
RAMP = [hex('FFB938'); hex('F9DB6D'); hex('7ED9B5'); hex('3C9BEF'); hex('2A3FA8')];
level = @(v) RAMP(1 + (v >= -100) + (v >= -90) + (v >= -80) + (v >= -70), :);

% 4G and 5G signal in R1.
f = new_figure(3.5, 2.45);
panels = {D.xy1, D.R1.rsrp, "(a) 5G"; D.xy_lte, D.lte.max_rsrp_avg, "(b) 4G, strongest cell"};
for i = 1:2
    ax = axes(f, 'Position', [0.01 + (i - 1) * 0.5, 0.16, 0.48, 0.75]);
    squares(ax, panels{i, 1}, level(panels{i, 2}), D.cell);
    map_axes(ax, D.xy_lte, D.cell);
    title(ax, panels{i, 3}, 'FontWeight', 'normal', 'FontSize', 8);
end
line(ax, [450 950], [-1235 -1235], 'Color', INK, 'LineWidth', 1.2, 'Clipping', 'off');
text(ax, 700, -1300, '500 m', 'FontSize', 7, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
ax = axes(f, 'Position', [0.03, 0.06, 0.66, 0.035]);
hold(ax, 'on');
for i = 1:5
    patch(ax, i + [-1 0 0 -1], [0 0 1 1], RAMP(i, :), 'EdgeColor', 'none');
end
for i = 1:4
    text(ax, i, -0.4, sprintf('%s%d', char(8722), 110 - 10 * i), 'FontSize', 7, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
end
text(ax, 5.15, 0.5, 'dBm', 'FontSize', 7);
axis(ax, [0 5 0 1], 'off');
save_figure(f, out, 'fig_maps.pdf');

% Similarity of nearby squares.
f = new_figure(3.5, 1.75);
ax = axes(f, 'Position', [0.12 0.22 0.85 0.74]);
plot(ax, D.eda_dist.mean_distance_m, D.eda_dist.mean_difference_db, '-o', 'Color', INK, ...
    'MarkerFaceColor', INK, 'MarkerSize', 3.5, 'LineWidth', 1.2);
axis(ax, [0 1200 0 14]);
style(ax);
xlabel(ax, 'Distance between two squares (m)');
ylabel(ax, 'Mean difference (dB)');
save_figure(f, out, 'fig_distance.pdf');

% The three kinds of tests.
f = new_figure(3.5, 2.2);
all_xy = [D.xy1; D.xy2];
hidden = {D.F.fold_random9 == 1, D.F.fold_spatial5 == 3};
names = ["(a) Nearby", "(b) District", "(c) New region"];
for i = 1:3
    ax = axes(f, 'Position', [0.005 + (i - 1) * 0.335, 0.0, 0.325, 0.9]);
    if i < 3
        xy = D.xy1;
        is_hidden = hidden{i};
    else
        xy = all_xy;
        is_hidden = (1:height(all_xy))' > height(D.R1);
    end
    c = repmat(GREY, height(xy), 1);
    c(is_hidden, :) = repmat(OURS, nnz(is_hidden), 1);
    squares(ax, xy, c, D.cell);
    map_axes(ax, all_xy, D.cell);
    title(ax, names(i), 'FontWeight', 'normal', 'FontSize', 8);
end
save_figure(f, out, 'fig_tests.pdf');

% Weak squares of the unseen region.
f = new_figure(3.5, 1.35);
WEAK = hex('F5A524');
REST = hex('C9D3EA');
maps = {D.P2.rsrp, "(a) Measured"; D.sub2_r2.OKD, "(b) Path loss + kriging"; D.P2.rf_krige, "(c) Ours"};
for i = 1:3
    ax = axes(f, 'Position', [0.005 + (i - 1) * 0.335, 0.0, 0.325, 0.87]);
    c = repmat(REST, height(D.P2), 1);
    is_weak = maps{i, 1} < -95;
    c(is_weak, :) = repmat(WEAK, nnz(is_weak), 1);
    squares(ax, D.xy2, c, D.cell);
    map_axes(ax, D.xy2, D.cell);
    title(ax, maps{i, 2}, 'FontWeight', 'normal', 'FontSize', 8);
end
save_figure(f, out, 'fig_weak.pdf');

% Error on the training squares and on hidden squares.
f = new_figure(3.5, 2.35);
panels = {["rf_loc", "rf_lte"], ["Forest on location", "Forest on 4G"], [INK; OURS], ["o", "o"], "(a) Same forest, other inputs"; ...
    ["sub1_GPR_exp", "sub2_GPR", "rf_krige"], ["Sub. #1, Gaussian process", "Sub. #2, Gaussian process", "Ours"], ...
    [SUB1; SUB2; OURS], ["s", "^", "o"], "(b) Baselines and our model"};
for i = 1:2
    ax = axes(f, 'Position', [0.115 + (i - 1) * 0.455, 0.385, 0.42, 0.53]);
    hold(ax, 'on');
    names = panels{i, 1};
    h = gobjects(1, numel(names));
    for j = 1:numel(names)
        v = [D.train.rmse_train(D.train.scheme == "all_r1" & D.train.model == names(j)), ...
            arrayfun(@(t) metric(D, t, names(j), "rmse"), ["random9", "spatial5", "r2"])];
        c = panels{i, 3}(j, :);
        line_style = "-";
        if names(j) == "rf_lte"
            line_style = "--";                  % a part of our model, not the model
        end
        h(j) = plot(ax, 1:4, v, line_style + panels{i, 4}(j), 'Color', c, 'MarkerFaceColor', c, 'MarkerSize', 3.5, 'LineWidth', 1.2);
    end
    axis(ax, [0.6 4.4 0 13]);
    style(ax);
    set(ax, 'XTick', 1:4, 'XTickLabel', {'Training', 'Nearby', 'District', 'R1 to R2'}, 'XTickLabelRotation', 30, 'FontSize', 7.5);
    title(ax, panels{i, 5}, 'FontWeight', 'normal', 'FontSize', 8);
    if i == 1
        ylabel(ax, 'RMSE (dB)');
    else
        set(ax, 'YTickLabel', []);
    end
    lg = legend(ax, h, panels{i, 2}, 'NumColumns', 1, 'Box', 'off', 'FontSize', 7);
    lg.Units = 'normalized';
    lg.Position(1:2) = [0.1 + (i - 1) * 0.455, 0.165 - lg.Position(4)];
end
save_figure(f, out, 'fig_overfit.pdf');

% Error while trees are added.
f = new_figure(3.5, 1.95);
kinds = ["rf", "(a) Random forest"; "boost", "(b) Gradient boosting"];
for i = 1:2
    ax = axes(f, 'Position', [0.115 + (i - 1) * 0.475, 0.31, 0.40, 0.59]);
    hold(ax, 'on');
    near = D.trees(D.trees.model == kinds(i, 1) & D.trees.scheme == "random9", :);
    far = D.trees(D.trees.model == kinds(i, 1) & D.trees.scheme == "spatial5", :);
    h = [plot(ax, near.trees, near.rmse_train, '-', 'Color', INK, 'LineWidth', 1.2), ...
        plot(ax, near.trees, near.rmse_val, '-', 'Color', OURS, 'LineWidth', 1.2), ...
        plot(ax, far.trees, far.rmse_val, '--', 'Color', OURS, 'LineWidth', 1.2)];
    axis(ax, [0 200 0 13]);
    style(ax);
    xlabel(ax, 'Number of trees');
    title(ax, kinds(i, 2), 'FontWeight', 'normal', 'FontSize', 8);
    if i == 1
        ylabel(ax, 'RMSE (dB)');
    else
        set(ax, 'YTickLabel', []);
    end
end
lg = legend(ax, h, ["Training", "Hidden, nearby", "Hidden, district"], 'NumColumns', 3, 'Box', 'off', 'FontSize', 7);
lg.Position = [0.05 0.0 0.92 0.08];
save_figure(f, out, 'fig_trees.pdf');

% Other ways of cutting the map.
f = new_figure(3.5, 2.3);
models = ["sub1_KNN", "sub1_GPR_exp", "sub2_GPR", "rf_krige"];
labels = ["Sub. #1, nearest neighbours", "Sub. #1, Gaussian process", "Sub. #2, Gaussian process", "Ours"];
colours = [SUB1; SUB1; SUB2; OURS];
markers = ["o", "s", "^", "o"];
schemes = ["random", "spatial"];
for i = 1:2
    ax = axes(f, 'Position', [0.115 + (i - 1) * 0.455, 0.34, 0.42, 0.57]);
    hold(ax, 'on');
    h = gobjects(1, 4);
    for j = 1:4
        T = D.sens(D.sens.scheme == schemes(i) & D.sens.model == models(j), :);
        h(j) = errorbar(ax, 1:height(T), T.mean_rmse, T.std_rmse, "-" + markers(j), 'Color', colours(j, :), ...
            'MarkerFaceColor', colours(j, :), 'MarkerSize', 3.5, 'LineWidth', 1.1, 'CapSize', 3);
    end
    axis(ax, [0.6 height(T) + 0.4 5 11]);
    style(ax);
    set(ax, 'XTick', 1:height(T), 'XTickLabel', T.k);
    xlabel(ax, 'Number of parts');
    if i == 1
        ylabel(ax, 'RMSE (dB)');
        title(ax, '(a) Random parts', 'FontWeight', 'normal', 'FontSize', 8);
    else
        set(ax, 'YTickLabel', []);
        title(ax, '(b) Connected districts', 'FontWeight', 'normal', 'FontSize', 8);
    end
end
lg = legend(ax, h, labels, 'NumColumns', 2, 'Box', 'off', 'FontSize', 7);
lg.Position = [0.03 0.0 0.94 0.13];
save_figure(f, out, 'fig_splits.pdf');
end

function f = new_figure(w, h)
f = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 w h], 'Color', 'w', ...
    'DefaultAxesFontName', 'Helvetica', 'DefaultTextFontName', 'Helvetica', 'DefaultAxesFontSize', 8, ...
    'DefaultTextColor', 'k', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k');
try
    theme(f, 'light');
catch
end
end

function style(ax)
set(ax, 'FontSize', 8, 'Box', 'off', 'TickDir', 'out', 'YGrid', 'on', 'GridColor', [0.6 0.65 0.8], ...
    'GridAlpha', 0.35, 'LineWidth', 0.5);
end

function squares(ax, xy, colours, cell_size)
n = size(xy, 1);
w = 0.44 * cell_size(1);
h = 0.44 * cell_size(2);
x = xy(:, 1) + [-w w w -w];
y = xy(:, 2) + [-h -h h h];
patch(ax, 'Vertices', [reshape(x', [], 1), reshape(y', [], 1)], 'Faces', reshape(1:4 * n, 4, n)', ...
    'FaceVertexCData', colours, 'FaceColor', 'flat', 'EdgeColor', 'none');
end

function map_axes(ax, xy, cell_size)
lo = min(xy) - cell_size;
hi = max(xy) + cell_size;
axis(ax, 'equal');
axis(ax, [lo(1) hi(1) lo(2) hi(2)]);
axis(ax, 'off');
end

function c = hex(s)
c = sscanf(s, '%2x')' / 255;
end

function save_figure(f, out, name)
exportgraphics(f, fullfile(out, name), 'ContentType', 'vector');
close(f);
end
