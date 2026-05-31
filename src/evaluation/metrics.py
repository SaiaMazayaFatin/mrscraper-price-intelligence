"""Evaluation metrics used by the price prediction pipeline."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


def calculate_metrics(y_true, y_pred):
    """Calculate core regression metrics.

    Returns:
        A dictionary containing MAE, RMSE, and MAPE percentage.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE_pct": mape}
