"""Measure the selected Random Forest sample cap on the remaining tasks."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from rf_sample_cap_experiment import load_features
from utils.classification import classification_splits
from utils.rf_sample_cap import make_forest


def run_remaining_tasks(features, columns, output, seed=42):
    """Compare 1,024 draws with a full-size bootstrap; do no further tuning."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / ".gitignore").write_text("model_*.joblib\n")
    partitions = classification_splits(features, 0.80, seed)
    tasks = [("recording", "machine", "machine"),
             ("anomaly", "machine", "machine"),
             ("anomaly", "operation", "process")]
    settings = {"1024": 1024, "full": None}
    audit = []
    for protocol, (train, holdouts) in partitions.items():
        for split, partition in {"train": train, **holdouts}.items():
            shared = 0 if split == "train" else len(set(train.source_file) & set(partition.source_file))
            if protocol == "recording" and shared:
                raise ValueError("Recording split contains overlapping source files.")
            audit.append({
                "protocol": protocol, "split": split,
                "windows": len(partition), "recordings": partition.source_file.nunique(),
                "healthy_windows": int(partition.healthy.sum()),
                "faulty_windows": int((~partition.healthy).sum()),
                "recordings_shared_with_train": shared,
            })
    pd.DataFrame(audit).to_csv(output / "split_audit.csv", index=False)
    metadata = {
        "seed": seed, "settings": settings,
        "purpose": "Measure the previously selected sample cap on three additional tasks; no tuning",
        "feature_columns": columns,
        "feature_table_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(features, index=True).values.tobytes()
        ).hexdigest(),
        "fixed_parameters": {key: value for key, value in make_forest(None, seed).get_params().items()
                             if key != "max_samples"},
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), Path("utils/classification.py"), Path("utils/rf_sample_cap.py")]
        },
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    metrics, per_class = [], []
    for protocol, target, column in tasks:
        train, holdouts = partitions[protocol]
        for setting, cap in settings.items():
            print(f"\n{protocol} / {target}: fitting max_samples={cap} on {len(train):,} windows", flush=True)
            model = make_forest(cap, seed)
            start = perf_counter()
            model.fit(train[columns], train[column])
            seconds = perf_counter() - start
            for split, partition in holdouts.items():
                predicted = model.predict(partition[columns])
                labels = sorted(partition[column].unique())
                report = classification_report(
                    partition[column], predicted, labels=labels, output_dict=True, zero_division=0,
                )
                scores = {"protocol": protocol, "target": target, "holdout": split, "setting": setting,
                          "macro_f1": report["macro avg"]["f1-score"],
                          "macro_precision": report["macro avg"]["precision"],
                          "macro_recall": report["macro avg"]["recall"],
                          "accuracy": accuracy_score(partition[column], predicted),
                          "fit_seconds": seconds, "holdout_windows": len(partition)}
                metrics.append(scores)
                for label in labels:
                    per_class.append({"protocol": protocol, "target": target, "holdout": split,
                                      "setting": setting, "class": int(label),
                                      "train_windows": int((train[column] == label).sum()),
                                      **report[str(label)]})
                name = f"{protocol}_{target}_{split.replace(' ', '_')}_{setting}"
                predictions = partition[["source_file", "window", "healthy", column]].copy()
                predictions["prediction"] = predicted
                predictions.to_csv(output / f"predictions_{name}.csv", index=False)
                matrix_labels = sorted(set(train[column]) | set(labels) | set(predicted))
                pd.DataFrame(confusion_matrix(partition[column], predicted, labels=matrix_labels),
                             index=matrix_labels, columns=matrix_labels).to_csv(
                                 output / f"confusion_{name}.csv", index_label="actual")
                print(f"  {split}: macro F1={scores['macro_f1']:.2%}, accuracy={scores['accuracy']:.2%}, fit={seconds:.1f}s", flush=True)
            pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
            pd.DataFrame(per_class).to_csv(output / "per_class.csv", index=False)
            if cap is None:
                joblib.dump({"model": model, "feature_columns": columns, "metadata": metadata,
                             "protocol": protocol, "target": target},
                            output / f"model_{protocol}_{target}.joblib", compress=3)

    metrics = pd.DataFrame(metrics)
    comparison = []
    for (protocol, target, split), group in metrics.groupby(["protocol", "target", "holdout"], sort=False):
        before = group.loc[group.setting == "1024"].iloc[0]
        after = group.loc[group.setting == "full"].iloc[0]
        comparison.append({"protocol": protocol, "target": target, "holdout": split,
                           "macro_f1_before": before.macro_f1, "macro_f1_after": after.macro_f1,
                           "change_pp": (after.macro_f1 - before.macro_f1) * 100,
                           "accuracy_before": before.accuracy, "accuracy_after": after.accuracy,
                           "fit_seconds_before": before.fit_seconds, "fit_seconds_after": after.fit_seconds})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(output / "comparison.csv", index=False)
    print("\nCompleted comparisons:\n" + comparison.to_string(index=False), flush=True)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-cache", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/rf_other_tasks"))
    args = parser.parse_args()
    features, columns = load_features(args.features_cache, args.data)
    previous = json.loads(Path("results/rf_sample_cap/experiment.json").read_text())
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(features, index=True).values.tobytes()).hexdigest()
    if fingerprint != previous["feature_table_sha256"] or columns != previous["feature_columns"]:
        raise ValueError("Feature table differs from the original sample-cap experiment.")
    run_remaining_tasks(features, columns, args.output, seed=previous["seed"])
