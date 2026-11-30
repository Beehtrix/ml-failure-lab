"""A scaler fitted before cross-validation learns from validation rows."""

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def report(approach: str) -> dict:
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")
    values = np.array([0, 2, 4, 100, 102, 104], dtype=float).reshape(-1, 1)
    all_ids = np.arange(len(values))
    folds = []
    for training_ids, validation_ids in KFold(n_splits=3).split(values):
        fit_ids = all_ids if approach == "bad" else training_ids
        scaler = StandardScaler().fit(values[fit_ids])
        folds.append(
            {
                "fit_ids": fit_ids.tolist(),
                "validation_ids": validation_ids.tolist(),
                "training_mean": float(np.mean(values[training_ids])),
                "fitted_mean": float(scaler.mean_[0]),
                "validation_transformed": scaler.transform(values[validation_ids]).ravel().tolist(),
            }
        )
    return {"approach": approach, "folds": folds}


def run() -> dict:
    return {
        "case": "fold-local-scaling",
        "question": "Were scaling parameters fitted without the fold's validation rows?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "Every scaler sees only the corresponding fold's training rows.",
        "interpretation": "A global mean of 52 conceals fold-specific shifts in the inputs.",
        "limitation": "With a different estimator or split, the score effect may differ.",
    }


def verify(approach: str) -> None:
    for number, fold in enumerate(report(approach)["folds"], start=1):
        leaked = set(fold["fit_ids"]).intersection(fold["validation_ids"])
        if leaked:
            raise ValueError(f"Fold {number} fits on validation IDs {sorted(leaked)}.")
        if not np.isclose(fold["fitted_mean"], fold["training_mean"]):
            raise ValueError(f"Fold {number} does not use its training mean.")
