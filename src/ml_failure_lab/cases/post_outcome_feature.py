"""The date a feature becomes available governs whether it can be used."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Feature:
    name: str
    available_at: int
    value: int


def report(approach: str) -> dict:
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")
    labels = [0, 1, 0, 1]
    traces = []
    predictions = []
    for row_id, label in enumerate(labels):
        prediction_time = 10 + row_id * 10
        candidates = [
            Feature("sensor_level", prediction_time - 1, row_id % 2),
            Feature("shift_index", prediction_time, row_id // 2),
            Feature("status_code", prediction_time + 1, 4 * label),
        ]
        inputs = [
            feature
            for feature in candidates
            if approach == "bad" or feature.available_at <= prediction_time
        ]
        traces.append(
            {
                "id": row_id,
                "prediction_time": prediction_time,
                "features": [asdict(feature) for feature in inputs],
            }
        )
        predictions.append(int(any(feature.value >= 3 for feature in inputs)))
    return {
        "approach": approach,
        "prediction_inputs": traces,
        "predictions": predictions,
        "targets": labels,
    }


def run() -> dict:
    return {
        "case": "post-outcome-feature",
        "question": "Could the scorer have observed every feature at prediction time?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "Every input feature must be available at or before the prediction time.",
        "interpretation": "A harmless name can hide a status that encodes a future outcome.",
        "limitation": "The threshold rule and outcomes are synthetic; this is an eligibility test.",
    }


def verify(approach: str) -> None:
    for row in report(approach)["prediction_inputs"]:
        for feature in row["features"]:
            if feature["available_at"] > row["prediction_time"]:
                raise ValueError(f"Row {row['id']} uses {feature['name']} before it is available.")
