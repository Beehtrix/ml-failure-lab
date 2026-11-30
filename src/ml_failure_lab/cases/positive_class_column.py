"""Unconditionally selecting column 1 of predict_proba scrambles event probabilities."""

import math

import numpy as np
from sklearn.linear_model import LogisticRegression


def training_fixture() -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    # Binary classification with non-standard classes 2 and 7
    # Class 2 is associated with negative feature values, Class 7 with positive values
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]], dtype=float)
    y = np.array([2, 2, 7, 7], dtype=int)
    model = LogisticRegression(random_state=42).fit(X, y)
    return model, X, y


def report(
    approach: str,
    positive_class: int = 2,
    test_data: np.ndarray | list[float] | None = None,
) -> dict:
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")

    model, X_train, _ = training_fixture()
    if test_data is None:
        X_test = X_train
    else:
        raw = np.asarray(test_data, dtype=float)
        X_test = raw.reshape(-1, 1) if raw.ndim == 1 else raw

    if X_test.ndim != 2 or X_test.shape[1] != 1 or len(X_test) == 0:
        raise ValueError("Test data must be a non-empty two-dimensional array with one column.")

    all_probabilities = model.predict_proba(X_test)
    classes = [int(c) for c in model.classes_]

    if approach == "bad":
        # Misleading: unconditionally taking column 1
        applied_index = 1
        applied_class = classes[1]
        probs = all_probabilities[:, 1]
    else:
        # Correction: dynamically locate the column index of the declared positive class
        if positive_class not in classes:
            raise ValueError(
                f"Declared positive class {positive_class} not found in model classes {classes}."
            )
        applied_index = classes.index(positive_class)
        applied_class = positive_class
        probs = all_probabilities[:, applied_index]

    expected_index = classes.index(positive_class) if positive_class in classes else None
    expected_probs = (
        all_probabilities[:, expected_index].tolist() if expected_index is not None else []
    )

    return {
        "approach": approach,
        "declared_positive_class": positive_class,
        "model_classes": classes,
        "applied_class": applied_class,
        "applied_column_index": applied_index,
        "probabilities": [round(float(p), 4) for p in probs.flatten().tolist()],
        "expected_probabilities": [round(float(p), 4) for p in expected_probs],
        "class_matched": applied_class == positive_class,
    }


def require_declared_class_probabilities(result: dict) -> None:
    classes = result["model_classes"]
    declared = result["declared_positive_class"]
    if declared not in classes:
        raise ValueError(f"Declared positive class {declared} is not in model classes {classes}.")
    expected_index = classes.index(declared)
    if result["applied_column_index"] != expected_index:
        raise ValueError(
            f"Extracted probabilities for column {result['applied_column_index']} "
            f"(class {result['applied_class']}), but declared positive class {declared} "
            f"is at column {expected_index} in model classes {classes}."
        )
    for actual, expected in zip(
        result["probabilities"],
        result["expected_probabilities"],
        strict=True,
    ):
        if not math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(
                f"Reported probabilities {result['probabilities']} do not match "
                f"expected probabilities {result['expected_probabilities']}."
            )


def run() -> dict:
    return {
        "case": "positive-class-column",
        "question": "Do predicted event probabilities correspond to the declared positive class?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": (
            "Event probabilities must be selected by indexing the declared positive class "
            "in the model's actual class ordering."
        ),
        "interpretation": (
            "Unconditionally selecting column 1 outputs P(Y=7) while interpreting it as P(Y=2), "
            "inverting event probabilities. Resolving the column index from model.classes_ "
            "selects column 0, correctly reporting P(Y=2)."
        ),
        "limitation": (
            "Aligning the probability column to the declared class guarantees correct output "
            "interpretation, but it does not evaluate whether predicted probabilities "
            "are calibrated."
        ),
    }


def verify(approach: str) -> None:
    result = report(approach)
    require_declared_class_probabilities(result)
