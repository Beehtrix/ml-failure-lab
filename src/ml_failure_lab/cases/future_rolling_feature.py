"""Trace which observations a rolling mean reads at prediction time."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

OBSERVATIONS = ((0, 2), (1, 4), (2, 6), (3, 8), (4, 38), (5, 40), (6, 42))


@dataclass(frozen=True)
class RollingFeature:
    prediction_time: int
    source_indices: tuple[int, ...]
    source_times: tuple[int, ...]
    value: float


def rolling_features(
    observations: Sequence[tuple[int, float]], approach: str
) -> list[RollingFeature]:
    """Compute complete three-observation windows over increasing (time, value) pairs."""
    if approach not in {"bad", "fixed"}:
        raise ValueError("Choose 'bad' or 'fixed'.")

    indexed = list(enumerate(observations))
    lookback = 1 if approach == "bad" else 3
    features = []
    for prediction_index, (prediction_time, _) in indexed:
        start = prediction_index - lookback
        stop = start + 3
        if start < 0 or stop > len(indexed):
            continue
        window = indexed[start:stop]
        features.append(
            RollingFeature(
                prediction_time=prediction_time,
                source_indices=tuple(index for index, _ in window),
                source_times=tuple(time for _, (time, _) in window),
                value=mean(value for _, (_, value) in window),
            )
        )
    return features


def require_available_sources(features: Sequence[RollingFeature]) -> None:
    for feature in features:
        unavailable = [
            f"index {index} (time {time})"
            for index, time in zip(feature.source_indices, feature.source_times, strict=True)
            if time >= feature.prediction_time
        ]
        if unavailable:
            raise ValueError(
                f"Prediction at time {feature.prediction_time} used unavailable observations: "
                + ", ".join(unavailable)
                + "."
            )


def run() -> dict:
    return {
        "case": "future-rolling-feature",
        "question": "Can a rolling mean be computed before the current observation arrives?",
        "measurements": [
            {
                "approach": approach,
                "prediction_time": feature.prediction_time,
                "source_indices": list(feature.source_indices),
                "source_times": list(feature.source_times),
                "mean": feature.value,
            }
            for approach in ("bad", "fixed")
            for feature in rolling_features(OBSERVATIONS, approach)
        ],
        "requirement": "Every observation used must have a timestamp before prediction time.",
        "interpretation": (
            "The centered mean at time 3 already reflects the jump at time 4. "
            "The trailing mean first reflects the jump at time 5. "
            "Prediction times without a complete window are omitted."
        ),
        "limitation": (
            "This fixture assumes each observation arrives at the end of its timestamp. "
            "Real delays require actual availability times. Centered means can be used "
            "for retrospective smoothing once all source observations have arrived."
        ),
    }


def verify(approach: str) -> None:
    require_available_sources(rolling_features(OBSERVATIONS, approach))
