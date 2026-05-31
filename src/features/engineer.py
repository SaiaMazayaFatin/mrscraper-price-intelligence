# Impor pandas untuk manipulasi dataframe.
import pandas as pd
# Impor NumPy untuk operasi numerik.
import numpy as np
# Ambil daftar kolom yang perlu dibuang dari konfigurasi.
from src.config import COLS_TO_DROP


# Ekstrak fitur baru dari dataframe input.
def extract_features(df):
    # Buat salinan agar data asli tidak berubah.
    df_out = df.copy()
    # Cari kolom redundan yang benar-benar ada di dataframe.
    cols_to_drop_existing = [col for col in COLS_TO_DROP if col in df_out.columns]
    # Hapus kolom redundan dari dataframe.
    df_out = df_out.drop(columns=cols_to_drop_existing)
    # Jika kolom waktu tersedia, turunkan fitur waktu dari sana.
    if 'capturedAt' in df_out.columns:
        # Ubah capturedAt ke format datetime.
        df_out['capturedAt'] = pd.to_datetime(df_out['capturedAt'])
        # Ambil jam dari timestamp.
        df_out['hour'] = df_out['capturedAt'].dt.hour
        # Ambil hari dalam minggu dari timestamp.
        df_out['day_of_week'] = df_out['capturedAt'].dt.dayofweek
        # Tandai apakah hari tersebut akhir pekan.
        df_out['is_weekend'] = df_out['day_of_week'].isin([5, 6]).astype(int)
        # Hapus kolom waktu asli karena sudah dipecah menjadi fitur baru.
        df_out = df_out.drop(columns=['capturedAt'])
    else:
        # Jika kolom waktu tidak ada, isi fitur waktu dengan nilai kosong.
        df_out['hour'] = pd.NA
        # Jika kolom waktu tidak ada, isi fitur hari dengan nilai kosong.
        df_out['day_of_week'] = pd.NA
        # Jika kolom waktu tidak ada, isi fitur weekend dengan nilai kosong.
        df_out['is_weekend'] = pd.NA
    # Jika dua kolom harga tersedia, hitung kedalaman diskon.
    if 'priceBeforeDiscount' in df_out.columns and 'item_price_min' in df_out.columns:
        # Hitung persentase diskon dengan perlindungan pembagian nol.
        df_out['discount_depth'] = np.where(
            df_out['priceBeforeDiscount'] > 0,
            (df_out['priceBeforeDiscount'] - df_out['item_price_min']) / df_out['priceBeforeDiscount'],
            0
        )
    else:
        # Jika kolom tidak lengkap, isi fitur diskon dengan nilai kosong.
        df_out['discount_depth'] = pd.NA
    # Kembalikan dataframe hasil ekstraksi fitur.
    return df_out