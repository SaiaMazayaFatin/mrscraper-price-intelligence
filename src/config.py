"""Konfigurasi pusat untuk path, fitur, dan parameter model."""

# Impor Path agar path file lebih aman dan konsisten.
from pathlib import Path


# Ambil folder root project dari lokasi file config ini.
BASE_DIR = Path(__file__).resolve().parent.parent
# Tetapkan folder data utama.
DATA_DIR = BASE_DIR / "data"
# Tetapkan folder penyimpanan model.
MODEL_DIR = BASE_DIR / "models_saved"
# Tetapkan folder hasil olahan.
PROCESSED_DIR = DATA_DIR / "processed"

# Definisikan lokasi data train.
TRAIN_DATA_PATH = DATA_DIR / "raw" / "train.csv"
# Definisikan lokasi data test.
TEST_DATA_PATH = DATA_DIR / "raw" / "test_3_days.csv"
# Definisikan lokasi file model global.
MODEL_SAVE_PATH = MODEL_DIR / "global_rf_model.pkl"
# Definisikan lokasi file model entity.
ENTITY_MODEL_SAVE_PATH = MODEL_DIR / "entity_hybrid_model.pkl"
# Definisikan lokasi file preprocessor.
PREPROCESSOR_SAVE_PATH = MODEL_DIR / "preprocessor.pkl"
# Definisikan lokasi file submission akhir.
SUBMISSION_PATH = PROCESSED_DIR / "submission_tier1_global.csv"

# Daftar kolom yang dibuang karena tidak dipakai atau redundan.
COLS_TO_DROP = ["stock", "normal_stock", "raw_discount", "cmt_count", "is_preferred_plus_seller"]

# Daftar fitur numerik yang akan diproses sebagai angka.
NUMERIC_FEATURES = [
    "priceBeforeDiscount",
    "item_price_min",
    "item_price_max",
    "review_rating",
    "total_rating_count",
    "shop_rating",
    "shop_response_rate",
    "shop_follower_count",
    "discount_depth",
    "show_discount",
]

# Daftar fitur kategorikal yang akan diencode.
CATEGORICAL_FEATURES = [
    "shopId",
    "itemId",
    "modelId",
    "promotionId",
    "cat_id",
    "brand",
    "is_free_shipping",
    "is_pre_order",
    "is_official_shop",
    "is_verified",
    "hour",
    "day_of_week",
    "is_weekend",
]

# Parameter utama untuk model global berbasis Random Forest.
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "random_state": 42,
    "n_jobs": -1,
}

# Parameter untuk model lokal per toko.
LOCAL_MODEL_PARAMS = {
    "n_estimators": 80,
    "max_depth": 12,
    "random_state": 42,
    "n_jobs": -1,
}