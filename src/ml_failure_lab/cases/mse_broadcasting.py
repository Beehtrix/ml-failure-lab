"""NumPy broadcasting can silently produce an incorrect MSE."""

import numpy as np


def fixture() -> tuple[np.ndarray, np.ndarray]:
    target = np.array([1, 2, 3])
    prediction = np.array([[0], [1], [2]])
    return target, prediction


def mse(target: np.ndarray, prediction: np.ndarray) -> float:
    target = np.asarray(target)
    prediction = np.asarray(prediction)

    if target.shape != prediction.shape:
        raise ValueError("Target and prediction must have matching shapes.")

    return float(np.mean((target - prediction) ** 2))


def run() -> dict:
    target, prediction = fixture()

    bad_mse = float(np.mean((target - prediction) ** 2))

    fixed_prediction = prediction.reshape(-1)
    fixed_mse = mse(target, fixed_prediction)

    return {
        "case": "mse-broadcasting",
        "question": "Does MSE compare corresponding target and prediction elements?",
        "measurements": [
            {"approach": "bad", "mse": bad_mse},
            {"approach": "fixed", "mse": fixed_mse},
        ],
        "requirement": ("MSE must reject target and prediction arrays whose shapes do not match."),
        "interpretation": (
            "NumPy broadcasts shapes (3,) and (3, 1) into (3, 3), "
            "producing an incorrect MSE of 2.3333 instead of 1.0. "
            "Matching shapes before subtraction prevents this."
        ),
        "limitation": (
            "This small example demonstrates shape-related broadcasting "
            "errors, not every possible source of incorrect MSE."
        ),
    }


def verify(approach: str) -> None:
    target, prediction = fixture()

    if approach == "bad":
        np.mean((target - prediction) ** 2)
        raise ValueError("Incorrect approach silently accepts mismatched shapes.")

    elif approach == "fixed":
        mse(target, prediction.reshape(-1))

        try:
            mse(target, prediction)
        except ValueError:
            return

        raise ValueError("MSE did not reject mismatched shapes.")

    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
