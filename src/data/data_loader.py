# Impor pandas untuk membaca file CSV.
import pandas as pd


# Muat data dari file dan urutkan berdasarkan waktu jika itu data train.
def load_and_sort_data(filepath, is_train=True):
    # Baca file CSV dari path yang diberikan.
    df = pd.read_csv(filepath)
    # Jika data adalah train dan kolom waktu tersedia, lakukan parsing waktu.
    if is_train and 'capturedAt' in df.columns:
        # Ubah kolom capturedAt menjadi datetime.
        df['capturedAt'] = pd.to_datetime(df['capturedAt'])
        # Jika urutan waktu belum naik, lakukan sorting.
        if not df['capturedAt'].is_monotonic_increasing:
            # Urutkan berdasarkan capturedAt lalu reset index.
            df = df.sort_values(by='capturedAt').reset_index(drop=True)
    # Kembalikan dataframe hasil muatan.
    return df