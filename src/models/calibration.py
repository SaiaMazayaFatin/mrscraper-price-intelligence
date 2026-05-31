# src/models/calibration.py
# Impor NumPy untuk operasi rata-rata dan pembatasan nilai.
import numpy as np


# Kalibrasi prediksi target berdasarkan bias dari anchor.
def calibrate_predictions(anchor_true, anchor_pred, target_pred):
    # Hitung bias rata-rata antara nilai asli dan prediksi anchor.
    global_bias = np.mean(anchor_true - anchor_pred)
    # Tambahkan bias global ke seluruh prediksi target.
    calibrated_preds = target_pred + global_bias
    # Cegah hasil prediksi bernilai negatif.
    calibrated_preds = np.where(calibrated_preds < 0, 0, calibrated_preds)
    # Kembalikan prediksi yang sudah dikalibrasi dan nilai biasnya.
    return calibrated_preds, global_bias