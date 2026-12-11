"""Run the operation-classification sample-cap experiment and save its results.

Example, from the repository root:
    python rf_sample_cap_experiment.py --features-cache ../bosch-features.pkl

Without a cache, extract the same 100 features from data/ first.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.classification import classification_splits
from utils.data_loader_utils import extract_window_features, find_all_h5s_in_dir, format_file
from utils.rf_sample_cap import SAMPLE_CAPS, compare_sample_caps, make_forest


def load_features(cache_path, data_path):
    """Use our existing cache or reproduce the notebook's feature extraction."""
    columns = list(extract_window_features(np.zeros((4000, 3)), fs=2000))
    if cache_path is not None:
        features = pd.read_pickle(cache_path)
    else:
        rows = []
        for file in sorted(find_all_h5s_in_dir(data_path)):
            path = Path(file)
            recording = format_file(path)
            vibration = recording[["X", "Y", "Z"]].to_numpy()
            for window in range(len(vibration) // 4000):
                values = extract_window_features(vibration[window * 4000:(window + 1) * 4000])
                rows.append({
                    **values,
                    "source_file": path.relative_to(data_path).as_posix(),
                    "filename": path.name,
                    "healthy": path.parent.name == "good",
                    "machine": int(recording.machine.iloc[0]),
                    "process": int(recording.process.iloc[0]),
                    "window": window,
                })
        features = pd.DataFrame(rows)
    if features.empty:
        raise ValueError("No complete windows found.")
    if not np.isfinite(features[columns].to_numpy()).all():
        raise ValueError("Features contain missing or infinite values.")
    if features.duplicated(["source_file", "window"]).any():
        raise ValueError("Duplicate recording/window pairs found.")
    return features, columns


def run_experiment(features, columns, output_dir, seed=42):
    """Select with training-only CV, then score the baseline and winner on test."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, holdouts = classification_splits(features, train_fraction=0.8, seed=seed)["recording"]
    test = holdouts["test"]
    print(f"Training: {len(train):,} windows / {train.source_file.nunique()} recordings", flush=True)
    print(f"Reserved test: {len(test):,} windows / {test.source_file.nunique()} recordings", flush=True)

    summary, fold_scores, membership = compare_sample_caps(train, columns, seed=seed)
    summary.to_csv(output_dir / "cv_summary.csv", index=False)
    fold_scores.to_csv(output_dir / "cv_folds.csv", index=False)
    membership.to_csv(output_dir / "validation_recordings.csv", index=False)
    test[["source_file"]].drop_duplicates().to_csv(output_dir / "test_recordings.csv", index=False)
    winner = summary.sort_values("mean_macro_f1", ascending=False, kind="stable").iloc[0].setting
    metadata = {
        "target": "operation",
        "selection_metric": "mean three-fold validation macro F1",
        "selected_setting": winner,
        "selected_max_samples": SAMPLE_CAPS[winner],
        "seed": seed,
        "window_samples": 4000,
        "sample_rate_hz": 2000,
        "feature_columns": columns,
        "train_windows": len(train),
        "train_recordings": train.source_file.nunique(),
        "test_windows": len(test),
        "test_recordings": test.source_file.nunique(),
        "fixed_parameters": {
            key: value for key, value in make_forest(None, seed).get_params().items()
            if key != "max_samples"
        },
        "feature_table_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(features, index=True).values.tobytes()
        ).hexdigest(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "source_sha256": {
            path: hashlib.sha256(Path(__file__).with_name("utils").joinpath(path).read_bytes()).hexdigest()
            for path in ["classification.py", "data_loader_utils.py", "rf_sample_cap.py"]
        },
    }
    # Freeze the choice on disk BEFORE accessing test labels for evaluation.
    (output_dir / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"\nSelected max_samples={winner} by validation macro F1.", flush=True)
    print(summary.to_string(index=False), flush=True)

    test_scores = []
    per_class = []
    predictions = test[["source_file", "window", "process"]].copy()
    for setting in dict.fromkeys(["1024", winner]):
        print(f"Final fit and test evaluation: max_samples={setting}", flush=True)
        model = make_forest(SAMPLE_CAPS[setting], seed=seed)
        start = perf_counter()
        model.fit(train[columns], train.process)
        fit_seconds = perf_counter() - start
        predicted = model.predict(test[columns])
        labels = sorted(test.process.unique())
        report = classification_report(
            test.process, predicted, labels=labels, output_dict=True, zero_division=0,
        )
        test_scores.append({
            "setting": setting,
            "macro_f1": report["macro avg"]["f1-score"],
            "accuracy": accuracy_score(test.process, predicted),
            "fit_seconds": fit_seconds,
        })
        for label in labels:
            per_class.append({"setting": setting, "operation": int(label), **report[str(label)]})
        operation_names = [f"OP{label:02d}" for label in labels]
        pd.DataFrame(
            confusion_matrix(test.process, predicted, labels=labels),
            index=operation_names, columns=operation_names,
        ).to_csv(output_dir / f"confusion_{setting.replace('%', 'pct')}.csv", index_label="actual")
        predictions[f"prediction_{setting}"] = predicted
    test_scores = pd.DataFrame(test_scores)
    test_scores.to_csv(output_dir / "test_scores.csv", index=False)
    pd.DataFrame(per_class).to_csv(output_dir / "test_per_class.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    print("\nFinal test results:\n" + test_scores.to_string(index=False), flush=True)
    return summary, test_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-cache", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/rf_sample_cap"))
    args = parser.parse_args()
    features, columns = load_features(args.features_cache, args.data)
    run_experiment(features, columns, args.output)
