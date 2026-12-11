# Random Forest sample-cap results

Operation-classification test macro F1 increased from 73.69%
to 88.90%, a gain of **15.21 percentage points**.

Only `max_samples` changed. The selected setting is `None`, which draws a
training-set-sized bootstrap sample per tree. Sampling uses replacement;
the draw count does not mean every training window is included in each tree.

## Validation comparison

All candidates used the same three validation folds within the 1,305 healthy
training recordings (34,306 windows). Whole recordings stayed together and
all 15 operations were present in every training and validation fold.
The 327 original test recordings were excluded from model selection.
Scores are per-window macro F1. Fold SD describes variation across these
three folds; it is not a confidence interval.

| Bootstrap draws per tree | Mean validation macro F1 | Fold SD | Mean fit (s) |
| --- | ---: | ---: | ---: |
| 1024 | 72.12% | 0.82 pp | 2.9 |
| 25% | 80.94% | 0.28 pp | 19.0 |
| 50% | 83.48% | 0.56 pp | 42.9 |
| 100% | 84.86% | 0.30 pp | 92.3 |

The full-size sample was selected by the highest mean validation macro F1,
and the decision was saved before the final test evaluation.

## Final test comparison

Both models were refitted on all 34,306 training windows and evaluated on
the original 8,166 windows from 327 held-out healthy recordings.

| Bootstrap draws per tree | Test macro F1 | Test accuracy | Final fit (s) |
| --- | ---: | ---: | ---: |
| 1024 | 73.69% | 76.32% | 3.9 |
| 100% | 88.90% | 89.76% | 158.2 |

The baseline reproduces the previously saved 73.69% macro F1. The selected
model improved the score with a longer fit time: about 158 seconds rather
than 4 seconds. These results cover unseen healthy recordings under the
existing recording split. The anomaly-style split was not rerun.
The existing XGBoost result remains 91.21% operation macro F1 on this test set.

## Model code

```python
model = RandomForestClassifier(
    n_estimators=300,
    bootstrap=True,
    max_samples=None,
    max_features=0.7,
    class_weight=None,
    random_state=42,
    n_jobs=-1,
)
```

The original cap was `max_samples=min(1024, len(train))`. All other settings,
100 vibration features, and original train/test recordings were retained.
The original classification benchmark continues to use its baseline settings;
the experiment stores its selected setting separately.

## Reproduction and checks

From the repository root, run:

```sh
python rf_sample_cap_experiment.py --features-cache ../bosch-features.pkl
```

Without the existing local cache, omit `--features-cache` to extract features
from the original `data/` recordings. The cache's first raw window was checked
against the current feature extractor. The saved configuration includes a
feature-table fingerprint, source hashes, and runtime versions.

All 10 unit tests passed, including recording separation and missing-class
checks. Saved recording assignments were also verified to contain 1,305
unique training recordings with no overlap with the 327 test recordings.

The walkthrough is `../../rf_sample_cap_experiment.ipynb`; implementation is
in `../../utils/rf_sample_cap.py` and `../../rf_sample_cap_experiment.py`.
