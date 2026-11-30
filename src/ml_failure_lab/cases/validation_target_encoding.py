"""Target encoding must not read labels for the rows it will transform."""

from collections import defaultdict
from statistics import mean


def report(approach: str, validation_labels: tuple[int, ...] = (1, 1, 1)) -> dict:
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")
    training = [("a", 0), ("a", 0), ("b", 1), ("b", 0)]
    validation_categories = ["a", "a", "new"]
    validation = list(zip(validation_categories, validation_labels, strict=True))
    rows = training + validation
    train_ids = list(range(len(training)))
    validation_ids = list(range(len(training), len(rows)))
    fit_ids = [*train_ids, *validation_ids] if approach == "bad" else train_ids

    labels_by_category = defaultdict(list)
    for row_id in fit_ids:
        category, label = rows[row_id]
        labels_by_category[category].append(label)

    means = {category: float(mean(labels)) for category, labels in labels_by_category.items()}
    fallback = float(mean(rows[row_id][1] for row_id in fit_ids))
    return {
        "approach": approach,
        "fit_ids": fit_ids,
        "validation_ids": validation_ids,
        "means": means,
        "fallback": fallback,
        "validation_values": [means.get(category, fallback) for category in validation_categories],
    }


def run() -> dict:
    return {
        "case": "validation-target-encoding",
        "question": "Could changing a validation label influence the validation encodings?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "Fit the category means and fallback using only the training labels.",
        "interpretation": "Category a moves from 0 to 0.5 when validation labels enter the fit.",
        "limitation": "This holdout example does not address out-of-fold training encodings.",
    }


def verify(approach: str) -> None:
    result = report(approach)
    if set(result["fit_ids"]).intersection(result["validation_ids"]):
        raise ValueError("Category means used validation labels.")
    if result["validation_values"] != report(approach, (0, 0, 0))["validation_values"]:
        raise ValueError("Changing validation labels changed the validation encodings.")
