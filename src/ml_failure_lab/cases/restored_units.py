"""A model trained on a transformed target reports an error in the wrong units."""

import numpy as np


def fixture() -> tuple[np.ndarray, np.ndarray]:
    """Targets in metres, predictions on the scaled target the model was trained on."""
    target_metres = np.array([100.0, 200.0, 300.0])
    predicted_scaled = np.array([-0.9, 0.1, 1.1])
    return target_metres, predicted_scaled


def scale(target_metres: np.ndarray) -> np.ndarray:
    """The affine transform the model was trained on: z = (y - 200) / 100."""
    return (np.asarray(target_metres, dtype=float) - 200.0) / 100.0


def restore(predicted_scaled: np.ndarray) -> np.ndarray:
    """Invert the transform: y_hat = 100 * z_hat + 200."""
    return 100.0 * np.asarray(predicted_scaled, dtype=float) + 200.0


def mse_from_transformed(target_metres: np.ndarray, predicted_scaled: np.ndarray) -> float:
    """MSE between a metre target and a scaled prediction, as if both were metres."""
    target_metres = np.asarray(target_metres)
    predicted_scaled = np.asarray(predicted_scaled)

    return float(np.mean((target_metres - predicted_scaled) ** 2))


def mse_and_rmse_in_units(
    target_metres: np.ndarray, predicted_scaled: np.ndarray
) -> tuple[float, float]:
    """Restore the predictions to metres first, then report MSE in m^2 and RMSE in m."""
    target_metres = np.asarray(target_metres)
    predicted_scaled = np.asarray(predicted_scaled)

    if target_metres.shape != predicted_scaled.shape:
        raise ValueError("Targets and predictions must describe the same records.")

    predicted_metres = restore(predicted_scaled)
    squared = (target_metres - predicted_metres) ** 2

    return float(np.mean(squared)), float(np.sqrt(np.mean(squared)))


def mse_in_scaled_units(target_metres: np.ndarray, predicted_scaled: np.ndarray) -> float:
    """MSE against the scaled target: a separate number, labelled as scaled units."""
    scaled_target = scale(target_metres)
    predicted_scaled = np.asarray(predicted_scaled, dtype=float)

    return float(np.mean((scaled_target - predicted_scaled) ** 2))


def check_units(target_metres: np.ndarray, predicted_scaled: np.ndarray) -> None:
    """Raise when the report is not in the units the target was declared in."""
    as_if_metres = mse_from_transformed(target_metres, predicted_scaled)
    mse_units, rmse_units = mse_and_rmse_in_units(target_metres, predicted_scaled)

    if np.isclose(as_if_metres, mse_units):
        return

    raise ValueError(
        "Incorrect approach reports an error in the wrong units: "
        f"{as_if_metres:.2f} from a scaled prediction, not the {mse_units:.1f} m^2 "
        f"({rmse_units:.1f} m) the target is declared in."
    )


def run() -> dict:
    target_metres, predicted_scaled = fixture()

    reported = mse_from_transformed(target_metres, predicted_scaled)
    mse_units, rmse_units = mse_and_rmse_in_units(target_metres, predicted_scaled)
    scaled_units = mse_in_scaled_units(target_metres, predicted_scaled)

    return {
        "case": "restored-units",
        "question": "Is the reported error in the units the target was declared in?",
        "measurements": [
            {"approach": "bad", "mse": reported, "predicted_scaled": predicted_scaled.tolist()},
            {
                "approach": "fixed",
                "mse_m2": mse_units,
                "rmse_m": rmse_units,
                "restored_m": restore(predicted_scaled).tolist(),
            },
            {"approach": "fixed", "mse_scaled": scaled_units},
        ],
        "requirement": (
            "An error against a target in metres must be reported in square metres and metres, "
            "after the prediction is restored to metres."
        ),
        "interpretation": (
            "The model was trained on the scaled target z = (y - 200) / 100, so its prediction "
            "of -0.9, 0.1 and 1.1 is on that scale. Comparing it with the metre targets gives "
            "an MSE of 46494.01 with no unit, which reads as a real error in metres. Restoring "
            "the predictions with y = 100 * z + 200 first gives 110, 210 and 310 m; every "
            "record misses by 10 m, so the MSE is 100 m^2 and the RMSE is 10 m. An MSE on the "
            "scaled target is a valid separate number (0.01 scaled units, which is 100 / 100^2) "
            "only when it is labelled as scaled units and compared across runs, never reported "
            "as an error in metres."
        ),
        "limitation": (
            "This shows the effect of one wrong-unit report on a small synthetic fixture. "
            "It does not cover a non-invertible transform, a skewed target where RMSE hides "
            "the shape, or a model that predicts a standardised target."
        ),
    }


def verify(approach: str) -> None:
    target_metres, predicted_scaled = fixture()

    if approach == "bad":
        check_units(target_metres, predicted_scaled)
        raise ValueError("The fixture no longer shows a unit effect.")

    elif approach == "fixed":
        mse_units, rmse_units = mse_and_rmse_in_units(target_metres, predicted_scaled)

        if not np.isclose(mse_units, 100.0):
            raise ValueError(f"Expected an MSE of 100 m^2, got {mse_units:.4f}.")
        if not np.isclose(rmse_units, 10.0):
            raise ValueError(f"Expected an RMSE of 10 m, got {rmse_units:.4f}.")

        restored = restore(predicted_scaled)
        if not np.allclose(restored, [110.0, 210.0, 310.0]):
            raise ValueError("Restoring the transform did not return the predictions to metres.")

        return

    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
