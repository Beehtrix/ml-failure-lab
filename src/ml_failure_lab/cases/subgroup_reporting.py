"""An aggregate score can hide failure in a predefined group."""

GROUPS = ("A", "B")


def report(approach: str, requested: tuple[str, ...] = GROUPS) -> dict:
    outcomes = [0, 1] * 12
    predictions = outcomes[:20] + [1 - label for label in outcomes[20:]]
    group_by_id = {i: "A" if i < 20 else "B" for i in range(len(outcomes))}
    correct = {
        i: actual == predicted
        for i, (actual, predicted) in enumerate(zip(outcomes, predictions, strict=True))
    }
    groups = {}
    if approach == "fixed":
        for group in requested:
            ids = [i for i, membership in group_by_id.items() if membership == group]
            groups[group] = {
                "support": len(ids),
                "accuracy": sum(correct[i] for i in ids) / len(ids) if ids else None,
            }
    elif approach != "bad":
        raise ValueError("Choose 'bad' or 'fixed'.")
    return {
        "approach": approach,
        "count": len(correct),
        "accuracy": sum(correct.values()) / len(correct),
        "groups": groups,
    }


def require_group_reporting(result: dict, requested: tuple[str, ...]) -> None:
    for group in requested:
        if group not in result["groups"] or result["groups"][group]["accuracy"] is None:
            raise ValueError(f"Missing group score for {group}.")
    if sum(result["groups"][group]["support"] for group in requested) != result["count"]:
        raise ValueError("Group support does not account for all evaluation records.")


def run() -> dict:
    return {
        "case": "subgroup-reporting",
        "question": "Does the evaluation describe both predefined groups?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "Report support and accuracy for both declared groups.",
        "interpretation": "Twenty correct predictions hide four errors concentrated in group B.",
        "limitation": "Small group scores here illustrate reporting, not population performance.",
    }


def verify(approach: str) -> None:
    require_group_reporting(report(approach), GROUPS)
