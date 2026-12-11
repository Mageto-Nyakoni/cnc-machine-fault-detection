# Selected Random Forest run

Operation classification was rerun with `max_samples=None`, 300 trees,
`max_features=0.7`, equal class weights, and seed 42.

| Measure | Result |
| --- | ---: |
| Test macro F1 | 88.90% |
| Test accuracy | 89.76% |
| Fit time | 108.7 seconds |
| Training windows / recordings | 34,306 / 1,305 |
| Test windows / recordings | 8,166 / 327 |
| Predictions match the previous run | Yes, all 8,166 |

The feature-table fingerprint, model source hashes and original test recordings
were checked against the sample-cap experiment before fitting. This run confirms
reproduction on the same split and seed. The saved model was reloaded and its
predictions checked on eight saved test windows.

The trained estimator, input feature order and original experiment metadata are
stored together in `model.joblib`. To predict operations for another table
containing the same extracted vibration features:

```python
import joblib

bundle = joblib.load("results/rf_selected_run/model.joblib")
model = bundle["model"]
columns = bundle["feature_columns"]
predictions = model.predict(new_features[columns])
```

Per-window predictions, the confusion matrix, class scores and metrics are
saved in the same directory.
