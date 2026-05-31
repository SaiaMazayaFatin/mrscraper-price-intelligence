# src/features/preprocessor.py
# Impor pandas untuk membuat kolom yang hilang.
import pandas as pd
# Impor SimpleImputer untuk mengisi nilai kosong.
from sklearn.impute import SimpleImputer
# Impor scaler dan encoder untuk transformasi fitur.
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
# Ambil daftar fitur dari konfigurasi pusat.
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES


# Kelas untuk preprocessing data sebelum modeling.
class DataPreprocessor:
    # Inisialisasi seluruh komponen preprocessing.
    def __init__(self):
        # Imputer numerik memakai median.
        self.num_imputer = SimpleImputer(strategy='median')
        # Imputer kategorikal memakai nilai yang paling sering muncul.
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        # Encoder kategorikal memakai ordinal encoding.
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        # Standard scaler dipakai untuk fitur numerik.
        self.scaler = StandardScaler()

    # Pastikan semua kolom yang dibutuhkan tersedia.
    def _ensure_expected_columns(self, df):
        # Buat salinan dataframe agar input asli tidak berubah.
        df_out = df.copy()
        # Loop semua kolom numerik dan kategorikal yang diharapkan.
        for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
            # Jika kolom belum ada, buat kolom tersebut.
            if column not in df_out.columns:
                # Isi kolom baru dengan nilai kosong.
                df_out[column] = pd.NA
        # Kembalikan dataframe yang sudah lengkap.
        return df_out
        
    # Fit seluruh komponen preprocessing pada data train.
    def fit_transform(self, df):
        # Siapkan dataframe agar memiliki semua kolom yang dibutuhkan.
        df_out = self._ensure_expected_columns(df)
        # Isi nilai kosong pada fitur numerik.
        df_out[NUMERIC_FEATURES] = self.num_imputer.fit_transform(df_out[NUMERIC_FEATURES])
        # Isi nilai kosong pada fitur kategorikal.
        df_out[CATEGORICAL_FEATURES] = self.cat_imputer.fit_transform(df_out[CATEGORICAL_FEATURES])
        # Ubah fitur kategorikal menjadi angka.
        df_out[CATEGORICAL_FEATURES] = self.encoder.fit_transform(df_out[CATEGORICAL_FEATURES])
        # Skala fitur numerik agar distribusinya lebih seragam.
        df_out[NUMERIC_FEATURES] = self.scaler.fit_transform(df_out[NUMERIC_FEATURES])
        # Kembalikan data hasil transformasi.
        return df_out
        
    # Transform data validasi atau test dengan komponen yang sudah di-fit.
    def transform(self, df):
        # Siapkan dataframe agar memiliki semua kolom yang dibutuhkan.
        df_out = self._ensure_expected_columns(df)
        # Isi nilai kosong pada fitur numerik.
        df_out[NUMERIC_FEATURES] = self.num_imputer.transform(df_out[NUMERIC_FEATURES])
        # Isi nilai kosong pada fitur kategorikal.
        df_out[CATEGORICAL_FEATURES] = self.cat_imputer.transform(df_out[CATEGORICAL_FEATURES])
        # Ubah fitur kategorikal menjadi angka.
        df_out[CATEGORICAL_FEATURES] = self.encoder.transform(df_out[CATEGORICAL_FEATURES])
        # Skala fitur numerik dengan scaler yang sama.
        df_out[NUMERIC_FEATURES] = self.scaler.transform(df_out[NUMERIC_FEATURES])
        # Kembalikan data hasil transformasi.
        return df_out