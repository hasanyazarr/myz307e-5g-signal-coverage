# Predicting 5G signal coverage from 4G and nearby 5G measurements

**MYZ 307E: Machine Learning for Electrical and Electronics Engineering** (Elektrik-Elektronik Mühendisleri için Makine Öğrenmesi), CRN 14713

Istanbul Technical University, Fall 2026-2027, group project

**Team:** Hasan Yazar, Abdurrahman Kaya, Ayça Bilgesu Güner, Elay Mammadli

**Documents:** [report](report/report.pdf), [presentation](report/presentation.pdf)

The project is MATLAB & Simulink Challenge Project 151, *Signal Coverage Maps Using Measurements and Machine Learning*.

Our model predicts the 5G signal (RSRP, dBm) of a map square in two steps. A random forest predicts it from the 4G signals measured in the same square. Kriging then corrects this prediction with nearby 5G measurements. The model is in `models/krige_fit_predict.m`.

## Folders

|Folder|Content|
|---|---|
|`models/`|Our model and all experiments; outputs in `models/results/`|
|`baselines/sub1_matlab/`|Submission #1 (IISc, 2025), run on its own data and on ours|
|`baselines/sub2_matlab/`|Submission #2 (SJTU, 2022), repaired and adapted to our data|
|`submissions/`|Original code of both submissions, unchanged|
|`data/`|AT&T measurements from Indianapolis (regions R1 and R2)|
|`data/processed/`|Model table of R1 and the fixed folds|
|`src/`|Python code that made the model table and the folds|
|`report/`|Report source and the script that writes its numbers, tables and figures|

## Requirements

- MATLAB R2026b with Statistics and Machine Learning Toolbox, Deep Learning Toolbox and Parallel Computing Toolbox
- Only to rebuild the report: `tectonic` (LaTeX)
- Only to rebuild the data table: Python 3 with `numpy`, `pandas` and `scikit-learn`

## Quick check

All results are stored, so nothing has to be trained to see them. Start MATLAB in this folder:

```matlab
addpath('models', 'baselines/sub1_matlab', 'baselines/sub2_matlab')
main_table;                             % all models on all tests, from stored predictions
krige_model;                            % trains and tests our model again on R1
runtests({'models/tests', 'baselines/sub2_matlab/tests'})
```

## Run everything again

The order matters, because later scripts read the results of earlier ones. The scripts overwrite the stored results. The processed data and the folds are already in `data/processed/` and should not be made again.

```matlab
addpath('models', 'baselines/sub1_matlab', 'baselines/sub2_matlab')

% Baselines and our models on the fixed folds of R1
run_sub1("sub1");                       % submission #1 on its own data
run_sub1("att", "random9");
run_sub1("att", "spatial5");
for m = ["mean", "tree", "boost", "rf"]
    run_model(m);
end
adaptive;
cell_model;
krige_model;                            % our final model

% New region, in both directions
region_transfer("r1");
region_transfer("r2");
run_sub2;

main_table;                             % main comparison

% Further experiments of the report
eda;
krige_no_lte;                           % what each part of the model adds
train_error;
tree_curves;
extra_lte;
cv_sensitivity;                         % other ways of splitting the map
krige_sensitivity;
```

Four more checks are not in the report: `nested_rf`, `compare_folds`, `rf_importance` and `adaptive_mixed`.

`models/results/tabpfn_trial.csv` comes from a short trial outside this repository. It cannot be made again with this code.

## Report

```bash
cd report
./build.sh          # numbers, tables, figures and report.pdf
./build.sh text     # only compiles the text
```

## Data and earlier work

- Measurements: Y. Liu and C. Peng, IEEE INFOCOM 2023, https://github.com/mssn/INFOCOM23-5GMeas
- Submission #1: https://github.com/anandr16910/Signal-Coverage-Maps-Using-Interpolation-techniques-and-ML
- Submission #2: https://github.com/OxygenFunction/coverageMap
