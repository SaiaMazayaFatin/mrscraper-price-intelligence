"""Post-prediction calibration helpers."""

import numpy as np


def calibrate_predictions(anchor_true, anchor_pred, target_pred):
    """Adjust target predictions using average bias from anchor data.

    Args:
        anchor_true: True values for anchor samples.
        anchor_pred: Predicted values for anchor samples.
        target_pred: Predictions to calibrate.

    Returns:
        Tuple of calibrated predictions and estimated global bias.
    """
    global_bias = np.mean(anchor_true - anchor_pred)
    calibrated_preds = target_pred + global_bias
    calibrated_preds = np.where(calibrated_preds < 0, 0, calibrated_preds)
    return calibrated_preds, global_bias
