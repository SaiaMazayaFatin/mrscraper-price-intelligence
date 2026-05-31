# Impor library untuk penyimpanan artefak model.
import joblib
# Impor NumPy untuk operasi numerik.
import numpy as np
# Impor waktu untuk menghitung durasi pipeline.
import time

# Ambil path dan parameter konfigurasi dari satu tempat pusat.
from src.config import (
    ENTITY_MODEL_SAVE_PATH,
    MODEL_SAVE_PATH,
    PREPROCESSOR_SAVE_PATH,
    SUBMISSION_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
# Impor fungsi pemuat data.
from src.data.data_loader import load_and_sort_data
# Impor fungsi feature engineering.
from src.features.engineer import extract_features
# Impor kelas preprocessing.
from src.features.preprocessor import DataPreprocessor
# Impor model global.
from src.models.global_model import GlobalPriceModel
# Impor model hybrid per toko.
from src.models.entity_model import HybridEntityModel
# Impor fungsi kalibrasi prediksi.
from src.models.calibration import calibrate_predictions
# Impor metrik evaluasi.
from src.evaluation.metrics import calculate_metrics


# Pisahkan data anchor dan target berdasarkan ada atau tidaknya harga.
def _split_anchor_and_target(test_raw):
    # Ambil baris test yang memiliki harga sebagai anchor.
    test_anchor_raw = test_raw[test_raw['price'].notnull()].copy()
    # Ambil baris test yang tidak memiliki harga sebagai target.
    test_target_raw = test_raw[test_raw['price'].isnull()].copy()
    # Kembalikan kedua subset data.
    return test_anchor_raw, test_target_raw


# Fungsi utama untuk menjalankan seluruh pipeline.
def main():
    # Tampilkan pemisah visual di terminal.
    print("=" * 50)
    # Tampilkan judul pipeline.
    print("Starting machine learning pipeline")
    # Tampilkan pemisah visual lagi.
    print("=" * 50)
    # Catat waktu mulai eksekusi.
    start_time_total = time.time()

    # Mulai tahap pemuatan data.
    print("\n=== STEP 1: DATA LOADING ===")
    # Muat data train dan urutkan jika perlu.
    train_raw = load_and_sort_data(TRAIN_DATA_PATH, is_train=True)
    # Muat data test tanpa asumsi urutan waktu.
    test_raw = load_and_sort_data(TEST_DATA_PATH, is_train=False)

    # Pisahkan anchor dan target dari data test.
    test_anchor_raw, test_target_raw = _split_anchor_and_target(test_raw)

    # Tampilkan ukuran data train.
    print(f"Train data: {train_raw.shape}")
    # Tampilkan ukuran data anchor test.
    print(f"Anchor test data: {test_anchor_raw.shape}")
    # Tampilkan ukuran data target test.
    print(f"Target test data: {test_target_raw.shape}")

    # Mulai tahap rekayasa fitur.
    print("\n=== STEP 2: FEATURE ENGINEERING ===")
    # Ekstrak fitur untuk data train.
    train_fe = extract_features(train_raw)
    # Ekstrak fitur untuk data anchor.
    test_anchor_fe = extract_features(test_anchor_raw)
    # Ekstrak fitur untuk data target.
    test_target_fe = extract_features(test_target_raw)
    # Beri pesan bahwa ekstraksi fitur selesai.
    print("Feature extraction completed.")

    # Mulai tahap pemisahan fitur dan target.
    print("\n=== STEP 3: SPLIT FEATURES AND TARGET ===")
    # Ubah harga train ke skala log agar model lebih stabil.
    y_train_log = np.log1p(train_fe['price'])
    # Buang kolom target dari fitur train.
    X_train = train_fe.drop(columns=['price'])

    # Simpan harga asli anchor untuk evaluasi.
    y_anchor_asli = test_anchor_fe['price'].values
    # Buang kolom harga dari anchor features.
    X_anchor = test_anchor_fe.drop(columns=['price'])

    # Buang kolom harga dari target features.
    X_target = test_target_fe.drop(columns=['price'])
    # Beri pesan bahwa pemisahan fitur dan target selesai.
    print("Feature-target split completed.")

    # Mulai tahap preprocessing.
    print("\n=== STEP 4: PREPROCESSING ===")
    # Inisialisasi preprocessor.
    preprocessor = DataPreprocessor()
    # Fit dan transform data train.
    X_train_proc = preprocessor.fit_transform(X_train)
    # Transform data anchor dengan parameter yang sama.
    X_anchor_proc = preprocessor.transform(X_anchor)
    # Transform data target dengan parameter yang sama.
    X_target_proc = preprocessor.transform(X_target)
    # Pastikan folder penyimpanan preprocessor tersedia.
    PREPROCESSOR_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Simpan preprocessor agar bisa dipakai ulang.
    joblib.dump(preprocessor, PREPROCESSOR_SAVE_PATH)
    # Tampilkan lokasi penyimpanan preprocessor.
    print(f"Preprocessor saved to {PREPROCESSOR_SAVE_PATH}")

    # Mulai tahap training model global.
    print("\n=== STEP 5: TRAIN GLOBAL MODEL ===")
    # Buat instance model global.
    global_model = GlobalPriceModel()
    # Latih model global pada data train yang sudah diproses.
    global_model.train(X_train_proc, y_train_log)
    # Simpan model global ke disk.
    global_model.save_model(MODEL_SAVE_PATH)
    # Konfirmasi bahwa model global sudah selesai.
    print("Global model trained and saved.")

    # Mulai tahap training model hybrid per toko.
    print("\n=== STEP 6: TRAIN HYBRID ENTITY MODEL ===")
    # Buat model hybrid dengan fallback ke model global.
    entity_model = HybridEntityModel(min_samples=100, global_fallback_model=global_model)
    # Latih model hybrid pada data train yang sudah diproses.
    entity_model.train(X_train_proc, y_train_log)
    # Simpan model hybrid ke disk.
    entity_model.save_model(ENTITY_MODEL_SAVE_PATH)

    # Mulai tahap prediksi, evaluasi, dan kalibrasi.
    print("\n=== STEP 7: PREDICTION, EVALUATION, AND CALIBRATION ===")
    # Prediksi harga anchor dengan model global.
    anchor_pred_asli = global_model.predict(X_anchor_proc)
    # Tampilkan header evaluasi anchor.
    print("\nAnchor evaluation:")
    # Hitung metrik evaluasi pada anchor.
    metrics = calculate_metrics(y_anchor_asli, anchor_pred_asli)
    # Tampilkan MAE.
    print(f"MAE  : Rp {metrics['MAE']:,.2f}")
    # Tampilkan RMSE.
    print(f"RMSE : Rp {metrics['RMSE']:,.2f}")
    # Tampilkan MAPE.
    print(f"MAPE : {metrics['MAPE_pct']:.2f}%")
    # Garis pemisah agar output lebih mudah dibaca.
    print("-" * 40)
    # Prediksi harga target tanpa kalibrasi terlebih dahulu.
    target_pred_uncalibrated = global_model.predict(X_target_proc)
    # Kalibrasi prediksi target menggunakan bias dari anchor.
    target_pred_calibrated, global_bias = calibrate_predictions(
        anchor_true=y_anchor_asli,
        anchor_pred=anchor_pred_asli,
        target_pred=target_pred_uncalibrated,
    )
    # Tampilkan besar bias global dari anchor.
    print(f"\nGlobal bias from anchor: Rp {global_bias:,.2f}")
    # Beri pesan bahwa kalibrasi sudah diterapkan.
    print("Calibration applied to all targets.")

    # Mulai tahap penyimpanan submission.
    print("\n=== STEP 8: SAVE SUBMISSION ===")
    # Ambil kolom identitas untuk file submission.
    submission = test_raw[test_raw['price'].isnull()][['shopId', 'itemId', 'modelId']].copy()
    # Tambahkan kolom hasil prediksi harga.
    submission['predicted_price'] = target_pred_calibrated
    # Pastikan folder output submission tersedia.
    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Simpan file submission ke CSV.
    submission.to_csv(SUBMISSION_PATH, index=False)
    # Tampilkan lokasi file hasil akhir.
    print(f"Final output saved to: {SUBMISSION_PATH}")
    # Tampilkan total durasi pipeline.
    print(f"Total pipeline time: {time.time() - start_time_total:.2f} seconds")
    # Tampilkan pemisah akhir pipeline.
    print("=" * 50)


# Jalankan fungsi utama jika file ini dieksekusi langsung.
if __name__ == "__main__":
    # Panggil pipeline utama.
    main()