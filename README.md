# Predicting 5G signal coverage from 4G and nearby 5G measurements

**MYZ 307E: Machine Learning for Electrical and Electronics Engineering** (Elektrik-Elektronik Mühendisleri için Makine Öğrenmesi), CRN 14713

Istanbul Technical University, Fall 2026-2027, group project

**Team:** Hasan Yazar, Abdurrahman Kaya, Ayça Bilgesu Güner, Elay Mammadli

**Documents:** [report](report/report.pdf), [presentation](report/presentation.pdf)

The project is MATLAB & Simulink Challenge Project 151, *Signal Coverage Maps Using Measurements and Machine Learning*.

Measuring 5G coverage street by street is expensive. Our model predicts the 5G signal (RSRP, dBm) of a map square in two steps. A random forest predicts it from the 4G signals measured in the same square. Kriging then corrects this prediction with nearby 5G measurements. The model is in `models/krige_fit_predict.m`.

![Measured and predicted 5G signal in both regions](docs/coverage_map.png)

The model was trained on the northern region R1 only. The southern region R2 is a real test. In R1 the model has already seen the measured squares, so the similarity of the two maps there is not a test. The right map also covers 298 squares in which only 4G was measured.

## Results

RMSE in dB on squares hidden from the model. For each test, the table shows the best model of each earlier submission.

|Test|Submission #1|Submission #2|Ours|
|---|---:|---:|---:|
|Nearby: random squares of R1|**6.14**|6.65|6.15|
|District: a whole district of R1|8.87|9.94|**7.92**|
|New region: trained on R1, tested on R2|9.92|8.59|**5.51**|
|New region: trained on R2, tested on R1|10.27|11.09|**8.19**|

Close to measurements our model is level with the best earlier model. Away from them its error is 11% to 36% lower. It needs a 4G measurement in every predicted square, and it was tested in one city with one operator. The [report](report/report.pdf) has all models, the MAE and the limits of the study.

## Run

Open this folder in MATLAB and run:

```matlab
main
```

This loads the measurements and the trained model, tests the model on R2, shows the table above and draws the map. No download and no other setup is needed. `main("retrain")` trains the model first and overwrites the saved one.

Expected output:

```text
R1: 4G in 1148 squares, 5G in 904 of them
R2: 4G in 251 squares, 5G in 197 of them

Trained on R1, tested on R2 (dB):
            this_run    expected
            ________    ________

    RMSE     5.5109      5.5109
    MAE      4.5469      4.5469
    Bias     1.0142      1.0142
```

The tests run with:

```matlab
runtests({'models/tests', 'baselines/sub2_matlab/tests'})
```

## Folders

|Folder|Content|
|---|---|
|`main.m`|Entry point: test on R2, results and coverage map|
|`models/`|Our model and all experiments; outputs in `models/results/`, trained model in `models/trained/`|
|`baselines/sub1_matlab/`|Submission #1 (IISc, 2025), run on its own data and on ours|
|`baselines/sub2_matlab/`|Submission #2 (SJTU, 2022), repaired and adapted to our data|
|`submissions/`|Original code of both submissions, unchanged|
|`data/`|AT&T measurements from Indianapolis (regions R1 and R2)|
|`data/processed/`|Model table of R1 and the fixed folds|
|`src/`|Python code that made the model table and the folds|
|`report/`|Report source and the script that writes its numbers, tables and figures|

## Requirements

- MATLAB R2026b. `main` needs only the Statistics and Machine Learning Toolbox
- For the baselines and the other experiments also Deep Learning Toolbox and Parallel Computing Toolbox
- Only to rebuild the report: `tectonic` (LaTeX)
- Only to rebuild the data table: Python 3 with `numpy`, `pandas` and `scikit-learn`

## Main comparison

`main` reads the table of all tests from stored results. To make it again from the stored predictions, or to repeat the tests of our model on R1:

```matlab
addpath('models')
main_table;                             % all models on all tests, from stored predictions
krige_model;                            % trains and tests our model again on R1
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

## AI usage

Large language models (Claude Opus 5.5 and 5.6, used through a coding agent) were used to write the code, run the experiments and draft the documents. See the section "AI Usage" of the report.

## License

Our code is under the [BSD 2-Clause License](LICENSE). Other parts keep their own licenses:

- `data/`: MIT License of the measurement authors ([data/LICENSE](data/LICENSE))
- `submissions/` and the code adapted from them in `baselines/`: BSD 2-Clause License of the original authors ([submission #1](submissions/sub1_iisc_2025/LICENSE), [submission #2](submissions/sub2_sjtu_2022/LICENSE))
