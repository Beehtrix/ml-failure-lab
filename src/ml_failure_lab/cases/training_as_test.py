"""A decision tree can memorize records that appeared in its training set."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def report(approach: str, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    features = rng.permutation(64).reshape(-1, 1)
    labels = rng.integers(0, 2, len(features))
    ids = np.arange(len(features))
    fit_ids, holdout_ids = train_test_split(ids, test_size=16, random_state=seed)
    model = DecisionTreeClassifier(random_state=seed).fit(features[fit_ids], labels[fit_ids])
    evaluation_ids = fit_ids if approach == "bad" else holdout_ids
    result = {
        "approach": approach,
        "fit_ids": fit_ids.tolist(),
        "evaluation_ids": evaluation_ids.tolist(),
    }
    accuracy = float(model.score(features[evaluation_ids], labels[evaluation_ids]))
    if approach == "bad":
        result["claimed_holdout_accuracy"] = accuracy
    elif approach == "fixed":
        result["training_accuracy"] = float(model.score(features[fit_ids], labels[fit_ids]))
        result["held_out_accuracy"] = accuracy
    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
    return result


ROLES = ("holdout", "training")


def require_disjoint_ids(fit_ids: list[int], score_ids: list[int], role: str) -> None:
    if role not in ROLES:
        raise ValueError(f"Unknown role {role!r}; use {', '.join(repr(name) for name in ROLES)}.")
    if role == "holdout" and (shared := set(fit_ids).intersection(score_ids)):
        raise ValueError(f"Fit and held-out records overlap ({len(shared)} IDs).")


def run() -> dict:
    return {
        "case": "training-as-test",
        "question": "Did the generalization estimate use records unseen during fit?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "An evaluation labelled held out uses IDs absent from the fit input.",
        "interpretation": "An unrestricted tree can memorize training rows with random labels.",
        "limitation": "A single synthetic split cannot establish a general accuracy gap.",
    }


def verify(approach: str) -> None:
    result = report(approach)
    require_disjoint_ids(result["fit_ids"], result["evaluation_ids"], "holdout")
