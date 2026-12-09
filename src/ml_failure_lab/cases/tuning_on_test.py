"""Choosing k on the final test set turns the reported score into a best-of-grid maximum."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

K_GRID = (1, 3, 5, 7, 9, 15, 25)


def fixture(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features, targets = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        class_sep=0.8,
        random_state=seed,
    )
    return train_test_split(features, targets, test_size=0.25, random_state=seed, stratify=targets)


def best_k(
    fit_features: np.ndarray,
    fit_targets: np.ndarray,
    score_features: np.ndarray,
    score_targets: np.ndarray,
) -> tuple[int, float]:
    scores = []
    for k in K_GRID:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(fit_features, fit_targets)
        scores.append((float(accuracy_score(score_targets, model.predict(score_features))), k))
    accuracy, k = max(scores, key=lambda item: (item[0], -item[1]))
    return k, accuracy


def select(approach: str, seed: int = 42) -> dict:
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")
    train_features, test_features, train_targets, test_targets = fixture(seed)
    train_ids = np.arange(len(train_targets))
    test_ids = np.arange(len(train_targets), len(train_targets) + len(test_targets))
    if approach == "bad":
        # Misleading operation: score every k on the final test records and keep the maximum.
        selection_ids = test_ids
        k, selection_accuracy = best_k(train_features, train_targets, test_features, test_targets)
    else:
        # Correction: choose k on a validation split that is disjoint from the test records.
        fit_ids, selection_ids = train_test_split(
            train_ids, test_size=0.25, random_state=seed, stratify=train_targets
        )
        k, selection_accuracy = best_k(
            train_features[fit_ids],
            train_targets[fit_ids],
            train_features[selection_ids],
            train_targets[selection_ids],
        )
    model = KNeighborsClassifier(n_neighbors=k).fit(train_features, train_targets)
    test_accuracy = float(accuracy_score(test_targets, model.predict(test_features)))
    return {
        "selected_k": k,
        "selection_ids": frozenset(int(row) for row in selection_ids),
        "test_ids": frozenset(int(row) for row in test_ids),
        "selection_accuracy": selection_accuracy,
        "test_accuracy": test_accuracy,
    }


def report(approach: str, seed: int = 42) -> dict:
    chosen = select(approach, seed)
    return {
        "approach": approach,
        "selected_k": chosen["selected_k"],
        "selection_accuracy": round(chosen["selection_accuracy"], 4),
        "test_accuracy": round(chosen["test_accuracy"], 4),
        "test_rows_used_for_selection": len(chosen["selection_ids"] & chosen["test_ids"]),
    }


def verify(approach: str) -> None:
    chosen = select(approach)
    shared = chosen["selection_ids"] & chosen["test_ids"]
    if shared:
        raise ValueError(
            f"k={chosen['selected_k']} was selected using {len(shared)} final test rows, "
            f"so test_accuracy={chosen['test_accuracy']:.4f} is not an independent estimate."
        )


def run() -> dict:
    return {
        "case": "tuning-on-test",
        "question": "Did the final test records choose the hyperparameter they then report?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "Select hyperparameters on records disjoint from the final test set.",
        "interpretation": (
            "The bad approach scans the k grid on the test set, so its reported score is the "
            "maximum of several test evaluations. The fixed approach chooses k on a validation "
            "split of the training rows and scores the test set once. The requirement is about "
            "which records influenced the choice, not which score happens to be larger."
        ),
        "limitation": (
            "One synthetic split illustrates the selection boundary. It does not prove that "
            "validation or cross-validation always estimates generalization better, and a "
            "single test score remains a noisy estimate."
        ),
    }
