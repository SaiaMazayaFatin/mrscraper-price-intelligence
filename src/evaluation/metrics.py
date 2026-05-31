# src/evaluation/metrics.py
# Impor NumPy untuk operasi akar kuadrat.
import numpy as np
# Impor metrik evaluasi dari scikit-learn.
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


# Hitung metrik evaluasi utama untuk regresi.
def calculate_metrics(y_true, y_pred):
    # Hitung mean absolute error.
    mae = mean_absolute_error(y_true, y_pred)
    # Hitung root mean squared error.
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # Hitung mean absolute percentage error dalam persen.
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    # Kembalikan semua metrik dalam bentuk dictionary.
    return {"MAE": mae, "RMSE": rmse, "MAPE_pct": mape}