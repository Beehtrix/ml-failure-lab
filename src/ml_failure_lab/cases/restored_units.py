"""A model trained on a transformed target reports an error in the wrong units."""

import numpy as np


def fixture() -> tuple[np.ndarray, np.ndarray]:
    """Targets in metres, predictions on the log1p scale the model was trained on."""
    target_metres = np.array([100.0, 200.0, 300.0])
    predicted_metres = np.array([106.6667, 206.6667, 306.6667])
    return target_metres, np.log1p(predicted_metres)


def mse_from_transformed(target_metres: np.ndarray, predicted_log: np.ndarray) -> float:
    """MSE between a metre target and a log-scale prediction, as if both were metres."""
    target_metres = np.asarray(target_metres)
    predicted_log = np.asarray(predicted_log)

    return float(np.mean((target_metres - predicted_log) ** 2))


def mse_and_rmse_in_units(
    target_metres: np.ndarray, predicted_log: np.ndarray
) -> tuple[float, float]:
    """Restore the predictions to metres first, then report MSE in m^2 and RMSE in m."""
    target_metres = np.asarray(target_metres)
    predicted_log = np.asarray(predicted_log)

    if target_metres.shape != predicted_log.shape:
        raise ValueError("Targets and predictions must describe the same records.")

    predicted_metres = np.expm1(predicted_log)
    squared = (target_metres - predicted_metres) ** 2

    return float(np.mean(squared)), float(np.sqrt(np.mean(squared)))


def check_units(target_metres: np.ndarray, predicted_log: np.ndarray) -> None:
    """Raise when the report is not in the units the target was declared in."""
    as_if_metres = mse_from_transformed(target_metres, predicted_log)
    mse_units, rmse_units = mse_and_rmse_in_units(target_metres, predicted_log)

    if np.isclose(as_if_metres, mse_units):
        return

    raise ValueError(
        "Incorrect approach reports an error in the wrong units: "
        f"{as_if_metres:.1f} from a log-scale prediction, not the {mse_units:.1f} m^2 "
        f"({rmse_units:.1f} m) the target is declared in."
    )


def run() -> dict:
    target_metres, predicted_log = fixture()

    reported = mse_from_transformed(target_metres, predicted_log)
    mse_units, rmse_units = mse_and_rmse_in_units(target_metres, predicted_log)

    return {
        "case": "restored-units",
        "question": "Is the reported error in the units the target was declared in?",
        "measurements": [
            {"approach": "bad", "mse": reported},
            {"approach": "fixed", "mse_m2": mse_units, "rmse_m": rmse_units},
        ],
        "requirement": (
            "An error against a target in metres must be reported in square metres and metres, "
            "after the prediction is restored to metres."
        ),
        "interpretation": (
            "The model was trained on log1p metres, so its prediction of 4.6772, 5.2017 and "
            "5.5841 is on that scale. Comparing it with the metre targets gives an MSE of about "
            "44525.2 with no unit, which reads as a real error in metres. Restoring the "
            "predictions first gives an MSE of 44.4 m^2 and an RMSE of 6.7 m, which is the "
            "6.6667 m miss per record. An MSE on the transformed scale is a valid separate "
            "number only when it is labelled as such and compared across runs, never reported "
            "as an error in the target's units."
        ),
        "limitation": (
            "This shows the effect of one wrong-unit report on a small synthetic fixture. "
            "It does not cover a non-invertible transform, a skewed target where RMSE hides "
            "the shape, or a model that predicts a standardised target."
        ),
    }


def verify(approach: str) -> None:
    target_metres, predicted_log = fixture()

    if approach == "bad":
        check_units(target_metres, predicted_log)
        raise ValueError("The fixture no longer shows a unit effect.")

    elif approach == "fixed":
        mse_units, rmse_units = mse_and_rmse_in_units(target_metres, predicted_log)

        if not np.isclose(mse_units, 44.44448888888888):
            raise ValueError(f"Expected an MSE of 44.4445 m^2, got {mse_units:.4f}.")
        if not np.isclose(rmse_units, 6.6667, atol=1e-4):
            raise ValueError(f"Expected an RMSE of 6.6667 m, got {rmse_units:.4f}.")

        restored = np.expm1(predicted_log)
        if not np.allclose(restored, [106.6667, 206.6667, 306.6667]):
            raise ValueError("Restoring the transform did not return the predictions to metres.")

        return

    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
