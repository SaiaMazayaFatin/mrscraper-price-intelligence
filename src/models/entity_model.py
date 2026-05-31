# src/models/entity_model.py
# Impor waktu untuk mengukur durasi training model lokal.
import time
# Impor Path untuk memastikan folder output tersedia.
from pathlib import Path

# Impor joblib untuk menyimpan seluruh objek model.
import joblib
# Impor NumPy untuk transformasi prediksi log ke harga asli.
import numpy as np
# Impor RandomForestRegressor sebagai model lokal per toko.
from sklearn.ensemble import RandomForestRegressor

# Ambil parameter model lokal dari konfigurasi pusat.
from src.config import LOCAL_MODEL_PARAMS


# Kelas model hybrid yang menggabungkan model global dan model lokal.
class HybridEntityModel:
    # Inisialisasi model hybrid.
    def __init__(self, min_samples=100, global_fallback_model=None):
        # Simpan ambang minimal jumlah sampel untuk toko.
        self.min_samples = min_samples
        # Siapkan wadah untuk model lokal tiap toko.
        self.local_models = {}
        # Simpan model global sebagai fallback.
        self.global_fallback_model = global_fallback_model
        
    # Latih model lokal untuk toko yang memenuhi ambang sampel.
    def train(self, X_train, y_train_log):
        # Tampilkan pesan bahwa proses pencarian toko dimulai.
        print(f"[Entity Model] Searching shops with at least {self.min_samples} records...")
        # Hitung jumlah data per toko.
        shop_counts = X_train['shopId'].value_counts()
        # Ambil daftar toko yang datanya cukup.
        eligible_shops = shop_counts[shop_counts >= self.min_samples].index.tolist()
        # Tampilkan jumlah toko yang layak.
        print(f"[Entity Model] Eligible shops for local models: {len(eligible_shops)}")
        # Siapkan dataframe gabungan agar target bisa difilter bersama fitur.
        train_combined = X_train.copy()
        # Tambahkan target log ke dataframe gabungan.
        train_combined['target'] = y_train_log
        # Catat waktu mulai training lokal.
        start_time = time.time()
        # Loop setiap toko yang layak.
        for shop in eligible_shops:
            # Ambil data khusus untuk satu toko.
            shop_data = train_combined[train_combined['shopId'] == shop]
            # Ambil target toko tersebut.
            y_shop = shop_data['target']
            # Buang kolom target dan shopId dari fitur lokal.
            X_shop = shop_data.drop(columns=['target', 'shopId'])
            # Buat model lokal Random Forest.
            model = RandomForestRegressor(**LOCAL_MODEL_PARAMS)
            # Latih model lokal pada data toko tersebut.
            model.fit(X_shop, y_shop)
            # Simpan model lokal ke dictionary.
            self.local_models[shop] = model
        # Tampilkan durasi training lokal.
        print(f"[Entity Model] Trained {len(self.local_models)} local models in {time.time() - start_time:.2f} seconds.")

    # Lakukan prediksi hybrid.
    def predict(self, X):
        # Jelaskan bahwa prediksi hybrid butuh fallback global.
        if self.global_fallback_model is None:
            # Lempar error jika fallback belum ada.
            raise ValueError("Global fallback model is required for hybrid prediction.")
        # Tampilkan pesan bahwa prediksi hybrid dimulai.
        print("[Entity Model] Starting hybrid prediction...")
        # Gunakan model global untuk semua baris terlebih dahulu.
        hybrid_preds_asli = self.global_fallback_model.predict(X)
        # Buang kolom shopId untuk input model lokal.
        X_drop_shop = X.drop(columns=['shopId'])
        # Hitung jumlah baris yang diganti oleh model lokal.
        count_local = 0
        # Loop semua model lokal yang sudah dilatih.
        for shop, model in self.local_models.items():
            # Buat mask untuk baris milik toko ini.
            shop_mask = (X['shopId'] == shop)
            # Jika ada baris untuk toko tersebut, lakukan prediksi lokal.
            if shop_mask.sum() > 0:
                # Ambil subset fitur untuk toko ini.
                X_shop_val = X_drop_shop[shop_mask]
                # Prediksi harga dalam skala log.
                local_preds_log = model.predict(X_shop_val)
                # Ubah prediksi lokal ke skala harga asli dan timpa prediksi global.
                hybrid_preds_asli[shop_mask] = np.expm1(local_preds_log)
                # Tambahkan jumlah baris yang diproses lokal.
                count_local += len(local_preds_log)
        # Tampilkan jumlah baris yang memakai model toko.
        print(f"[Entity Model] {count_local} rows used a shop-specific model.")
        # Kembalikan hasil prediksi akhir.
        return hybrid_preds_asli

    # Simpan seluruh model hybrid ke disk.
    def save_model(self, path):
        # Pastikan folder tujuan sudah ada.
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Simpan objek hybrid secara utuh.
        joblib.dump(self, path)
        # Konfirmasi lokasi penyimpanan.
        print(f"[Entity Model] Hybrid model saved to: {path}")