# Random Forest: remaining classification tasks

The full-size bootstrap improved macro F1 on all three additional tasks.
These measurements compare the original `max_samples=1024` against
`max_samples=None`, retaining 300 trees, 70% of features per split,
equal class weights, and seed 42.

## Final evaluation results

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

The previously measured recording-split operation result remains **88.90%**
macro F1, compared with **73.69%** originally. It was not retrained in this
measurement; this run covers the other three tasks.

## Selection-set results

| Anomaly-style selection task | Original macro F1 | Updated macro F1 |
| --- | ---: | ---: |
| Machine | 90.78% | 91.46% |
| Operation | 65.55% | 80.62% |

For the anomaly-style protocol, each model was fitted once and used to score
both selection and final test. Both scores therefore share a fit time.
The sample cap was fixed before these additional measurements. This run
performed no further tuning.

## What the splits measure

The recording split uses 34,306 healthy training windows from 1,305 recordings
and 8,166 healthy test windows from 327 other recordings. Its training and
test source files have zero overlap.

The anomaly-style split trains on 35,078 healthy windows from 1,632 recordings.
Its selection set has 4,384 windows (3,697 healthy and 687 faulty), and its
final test has 4,385 windows (3,697 healthy and 688 faulty). Selection and
final test share 761 and 818 source recordings with training, respectively,
as in the original benchmark. These are machine/operation classification
scores under that split, rather than fault-detection scores. Interpret them
separately from scores on entirely unseen recordings.

## Remaining machine-classification weakness

In the anomaly-style final test, M01 F1 increased from **7.32% to 19.51%**.
That partition has only 21 M01 windows, all faulty; the updated model
correctly identifies 4. M02 and M03 reach **93.33%** and **95.44%** F1.
Because macro F1 weights the three classes equally, M01's low F1 keeps the
macro score at 69.43%, despite 94.18% overall accuracy.

## Code and verification

Run from the repository root:

```sh
python rf_other_tasks.py --features-cache ../bosch-features.pkl
```

The common fit is:

```python
model = make_forest(max_samples=None, seed=42)
model.fit(train[feature_columns], train[target_column])
```

`target_column` is `machine` or `process`. The original train/test splitting
function and the exact feature table from the first experiment were reused.
Each original baseline was rerun. Recorded original macro F1 values were
reproduced to the published precision.

All 10 evaluation rows were independently recalculated from saved predictions.
All confusion matrices include every class observed or predicted for that
target, including classes absent from a selection partition. Macro metrics
retain the original benchmark's convention of scoring classes present in the
holdout. The three saved updated models were reloaded and checked against
saved predictions on eight windows each.

Files in this directory include `comparison.csv`, `metrics.csv`,
`per_class.csv`, `split_audit.csv`, per-setting predictions and confusion
matrices, the experiment configuration and the three trained model bundles.
Fit times are measurements from this run and vary with system load.
