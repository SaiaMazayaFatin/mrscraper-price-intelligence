# src/models/global_model.py
# Impor NumPy untuk mengubah hasil dari log ke skala asli.
import numpy as np
# Impor joblib untuk menyimpan model.
import joblib
# Impor Path untuk memastikan folder output ada.
from pathlib import Path
# Impor RandomForestRegressor sebagai model global.
from sklearn.ensemble import RandomForestRegressor
# Ambil parameter model dari konfigurasi pusat.
from src.config import RF_PARAMS


# Kelas model global untuk prediksi harga.
class GlobalPriceModel:
    # Inisialisasi model dasar.
    def __init__(self):
        # Buat model Random Forest dengan parameter yang sudah ditentukan.
        self.model = RandomForestRegressor(**RF_PARAMS)
        
    # Latih model pada data train.
    def train(self, X_train, y_train_log):
        # Fit model pada fitur dan target log.
        self.model.fit(X_train, y_train_log)
        
    # Lakukan prediksi dan kembalikan ke skala harga asli.
    def predict(self, X):
        # Dapatkan prediksi dalam skala log.
        y_pred_log = self.model.predict(X)
        # Ubah kembali ke skala harga asli.
        return np.expm1(y_pred_log)
        
    # Simpan model ke disk.
    def save_model(self, path):
        # Pastikan folder tujuan sudah ada.
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Simpan objek model dengan joblib.
        joblib.dump(self.model, path)