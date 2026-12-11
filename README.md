
# CNC Vibration Fault Detection

EECE 5644 - Machine Learning and Pattern Recognition  
Northeastern University, Fall 2026

## Team
- Eduardo Scopelli
- Mageto Nyakoni

## Project overview

We use CNC vibration data to identify machines and machining operations and
to detect vibration patterns that may indicate faults.

## Dataset

The Bosch CNC Machining Dataset contains 1,702 HDF5 recordings from three
machines running multiple operations. Each recording has X, Y, and Z
vibration measurements sampled at 2 kHz.
[Dataset source](https://github.com/boschresearch/CNC_Machining)

## Models

Random Forest and XGBoost classify machines and operations. The anomaly detection models are One-Class SVM and Isolation Forest.

## Run the classification benchmark

1. Check out the `classification` branch and open a terminal in the repository
   root.
2. On macOS, install the OpenMP runtime for XGBoost with `brew install libomp`.
3. Create a Python 3.11 environment and install the pinned dependencies.

   ```sh
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

4. Confirm the Bosch recordings are under `data/` with their original directory
   layout. If needed, download them from the dataset source above.
5. Open `classification.ipynb` from the repository root in VS Code or Jupyter.
   Select the `.venv` kernel and run all cells. The last two tables show model
   scores and window counts by class.

The notebook divides each recording into non-overlapping two-second windows
of 4,000 samples and drops any shorter tail. For every complete window it
extracts 100 time- and frequency-domain features from X, Y, Z, and their
combined magnitude.

| Protocol | Training | Evaluation |
| --- | --- | --- |
| Anomaly-style window split | Healthy windows equal to 80% of all windows | Remaining healthy and all faulty windows, divided into selection and final test |
| Recording split | Approximately 80% of healthy recordings | Remaining healthy recordings, with zero overlap in source files |

The window split can put windows from the same recording in training and
evaluation. Sorting file paths and using seed 42 keeps the split reproducible.
Use the recording split to measure performance on unseen healthy recordings.
The window split also evaluates faulty windows.

Random Forest uses the original settings. It fits 300 trees with up to 1,024
bootstrap samples per tree, considers 70% of features at each split, and gives
all training windows equal weight. XGBoost uses 300 boosting rounds with
histogram-based splits. For each target, it gives more weight to windows
from rarer training classes. Both models use the same features and rows for
each target and split. They train on the CPU with fixed seeds.

Accuracy counts every holdout window. Macro F1 gives equal weight to each
class present in the holdout, as in the original Random Forest report. A class
that appears only in the holdout contributes zero F1. XGBoost requires at least
two training classes. With one class, the table marks the fit unavailable.

Fit time measures training only. For the window split, each model trains once
per target, then scores the selection and final test sets. Both rows show
the same fit time.

The previously recorded Random Forest machine baseline was **91.0% accuracy**
and **63.4% macro F1** on the anomaly-style final test.

Run the checks with `python -m unittest discover -s tests -v`.

## Measured Bosch results

On an Apple M2, the notebook processed 43,847 complete windows from 1,702
recordings. The window selection set shared 761 recordings with training.
The window final test shared 818. The recording test covered 8,166 windows
from 327 healthy recordings held out entirely from training.

| Protocol | Target | Model | Holdout | Accuracy | Macro F1 | Fit (s) |
| --- | --- | --- | --- | --- | --- | ---: |
| anomaly | machine | Random Forest | selection | 89.58% | 90.78% | 5.107 |
| anomaly | machine | Random Forest | final test | 90.99% | 63.43% | 5.107 |
| anomaly | machine | XGBoost | selection | 94.84% | 95.25% | 9.428 |
| anomaly | machine | XGBoost | final test | 96.24% | 81.96% | 9.428 |
| anomaly | operation | Random Forest | selection | 71.53% | 65.55% | 4.904 |
| anomaly | operation | Random Forest | final test | 68.51% | 64.05% | 4.904 |
| anomaly | operation | XGBoost | selection | 84.53% | 81.87% | 43.560 |
| anomaly | operation | XGBoost | final test | 84.95% | 81.66% | 43.560 |
| recording | machine | Random Forest | test | 95.53% | 95.48% | 4.278 |
| recording | machine | XGBoost | test | 98.27% | 98.23% | 7.818 |
| recording | operation | Random Forest | test | 76.32% | 73.69% | 4.839 |
| recording | operation | XGBoost | test | 92.02% | 91.21% | 41.042 |

## Random Forest sample-cap experiment

Open `rf_sample_cap_experiment.ipynb` for the code walkthrough, or run:

```sh
python rf_sample_cap_experiment.py
```

If the original feature cache is available, reuse it instead of extracting
features again:

```sh
python rf_sample_cap_experiment.py --features-cache ../bosch-features.pkl
```

This experiment changes only `max_samples`: 1,024 draws per tree (the
baseline), 25% of the training-fold size, 50%, or a full training-fold-sized
bootstrap sample (`None`). Bootstrap sampling uses replacement, so draws
are not necessarily unique windows. All other model settings match the
original Random Forest.

The experiment focuses on operation classification with the recording
split. It reserves the original test recordings and compares all four
settings on identical three-fold `StratifiedGroupKFold` partitions within
the training recordings. It checks class coverage and recording separation
before fitting. The best mean validation macro F1 determines the selected
sample cap. A tie retains the earlier setting, starting with the baseline.

The selection is saved before the original baseline and selected model are
fitted on the complete training set and evaluated on the test recordings.
The scores remain per-window scores; recordings determine the split groups.
XGBoost and the anomaly-style benchmark retain their original settings.

Outputs in `results/rf_sample_cap/` include validation summaries and fold
scores, recording assignments, final test scores, per-operation test scores,
test predictions, confusion matrices, and an experiment configuration with
package versions and source hashes. The notebook's last cell reads these
saved scores without repeating training.

### Sample-cap results

Operation macro F1 on the original recording test increased from **73.69%**
to **88.90%** (**+15.21 percentage points**) with `max_samples=None`.
The selected model had **84.86%** mean three-fold validation macro F1, compared
with **72.12%** for the original cap. Its final fit took **158.2 s**, versus
**3.9 s** for the baseline. Only the sample cap changed.

See [the experiment results](results/rf_sample_cap/README.md) for the validation
comparison, final test results and reproduction details.

## Sample-cap measurements on the remaining tasks

| Task | Original macro F1 | Updated macro F1 | Change |
| --- | ---: | ---: | ---: |
| Machine, recording split | 95.48% | 97.91% | +2.43 pp |
| Machine, anomaly-style final test | 63.43% | 69.43% | +6.00 pp |
| Operation, anomaly-style final test | 64.05% | 78.95% | +14.90 pp |

| Task | Original accuracy | Updated accuracy | Updated fit time |
| --- | ---: | ---: | ---: |
| Machine, recording split | 95.53% | 97.94% | 279.1 s |
| Machine, anomaly-style final test | 90.99% | 94.18% | 424.8 s |
| Operation, anomaly-style final test | 68.51% | 82.26% | 483.4 s |

These use `max_samples=None` with the other Random Forest parameters fixed.
The original baselines were reproduced before comparison. The anomaly-style
rows retain the original split with overlapping source recordings.

See [the complete measurements](results/rf_other_tasks/README.md) for selection
scores, per-class limitations, runtime, and reproduction instructions. Run
`python rf_other_tasks.py --features-cache ../bosch-features.pkl` to repeat them.

## Completed project on main

Both classification and anomaly detection are included in this version.
The notebooks and saved result tables retain the experiments used in the report.

Run `anomaly_detection.ipynb` from the repository root after installing
`requirements.txt`. It uses 4,096-sample windows, whereas classification uses
4,000-sample windows. Anomaly feature extraction lives in
`utils/anomaly_features.py`; classification feature extraction remains in
`utils/data_loader_utils.py`. This preserves each branch's numerical behavior
and avoids the conflicting filename argument in the original helper functions.

The saved anomaly notebook contains 42,978 windows: 34,382 healthy training
windows, 4,297 validation windows, and 4,299 final test windows. This is a
window-level split; recordings are not kept together. Validation selects
features with absolute univariate ROC-AUC distance from 0.5 greater than 0.1,
then chooses model parameters by average precision. One-Class SVM standardizes
features using training data. Final metrics are ROC-AUC and average precision
(labelled PR-AUC in the notebook). These results are not recording-separated
fault-detection estimates.

The original classification notebook keeps its capped Random Forest baseline.
The completed sample-cap experiment and remaining-task measurements use the
selected full-size bootstrap and are documented above. XGBoost remains fixed.
The shared report subsection is `report/training_model_selection_evaluation.tex`.
