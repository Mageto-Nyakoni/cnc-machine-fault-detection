"""Compare Random Forest bootstrap sizes using training recordings only."""

from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold


SAMPLE_CAPS = {"1024": 1024, "25%": 0.25, "50%": 0.5, "100%": None}


def make_forest(max_samples, seed=42):
    """Keep the original baseline settings, varying only max_samples."""
    return RandomForestClassifier(
        n_estimators=300,
        bootstrap=True,
        max_samples=max_samples,
        max_features=0.7,
        class_weight=None,
        random_state=seed,
        n_jobs=-1,
    )


def compare_sample_caps(
    train, feature_columns, target="process", seed=42, n_splits=3,
    sample_caps=None, progress=print,
):
    """Return CV summary, fold scores and recording assignments; never accept test data.

    Every candidate uses identical folds. Macro F1 includes the same classes
    in every fold. Stop if a fold lacks a class instead of silently changing
    the problem being scored. Times cover fit calls, excluding prediction.
    """
    sample_caps = SAMPLE_CAPS if sample_caps is None else sample_caps
    X = train[feature_columns]
    y = train[target]
    groups = train["source_file"]
    classes = sorted(y.unique())
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(X, y, groups=groups))
    membership = []

    # Validate all folds before starting any fits.
    for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
        fit_groups = set(groups.iloc[fit_idx])
        val_groups = set(groups.iloc[val_idx])
        if fit_groups & val_groups:
            raise ValueError("A recording appears in both training and validation.")
        if set(y.iloc[fit_idx]) != set(classes) or set(y.iloc[val_idx]) != set(classes):
            raise ValueError(f"Fold {fold} lacks a class. Reduce n_splits or inspect coverage.")
        membership.extend(
            {"source_file": name, "validation_fold": fold} for name in sorted(val_groups)
        )

    scores = []
    for setting, cap in sample_caps.items():
        for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
            # Clip the integer baseline only for small fixtures, as in the original model.
            effective_cap = min(cap, len(fit_idx)) if isinstance(cap, int) else cap
            model = make_forest(effective_cap, seed=seed)
            if progress:
                progress(f"max_samples={setting}, fold {fold}/{n_splits}: fitting...", flush=True)
            start = perf_counter()
            model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            fit_seconds = perf_counter() - start
            predicted = model.predict(X.iloc[val_idx])
            macro_f1 = f1_score(
                y.iloc[val_idx], predicted, labels=classes, average="macro", zero_division=0,
            )
            scores.append({
                "setting": setting,
                "fold": fold,
                "train_windows": len(fit_idx),
                "validation_windows": len(val_idx),
                "train_recordings": groups.iloc[fit_idx].nunique(),
                "validation_recordings": groups.iloc[val_idx].nunique(),
                "macro_f1": macro_f1,
                "accuracy": accuracy_score(y.iloc[val_idx], predicted),
                "fit_seconds": fit_seconds,
            })
            if progress:
                progress(f"  validation macro F1: {macro_f1:.2%}; fit: {fit_seconds:.1f}s", flush=True)

    fold_scores = pd.DataFrame(scores)
    summary = fold_scores.groupby("setting", sort=False).agg(
        mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std"),
        mean_accuracy=("accuracy", "mean"),
        mean_fit_seconds=("fit_seconds", "mean"),
    ).reset_index()
    baseline = summary.loc[summary.setting == next(iter(sample_caps)), "mean_macro_f1"].iloc[0]
    summary["change_pp"] = (summary.mean_macro_f1 - baseline) * 100
    return summary, fold_scores, pd.DataFrame(membership)
