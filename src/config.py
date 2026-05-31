"""Central configuration for paths, features, and model parameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models_saved"
PROCESSED_DIR = DATA_DIR / "processed"

TRAIN_DATA_PATH = DATA_DIR / "raw" / "train.csv"
TEST_DATA_PATH = DATA_DIR / "raw" / "test_3_days.csv"
MODEL_SAVE_PATH = MODEL_DIR / "global_rf_model.pkl"
ENTITY_MODEL_SAVE_PATH = MODEL_DIR / "entity_hybrid_model.pkl"
PREPROCESSOR_SAVE_PATH = MODEL_DIR / "preprocessor.pkl"
SUBMISSION_PATH = PROCESSED_DIR / "submission_tier1_global.csv"

COLS_TO_DROP = ["stock", "normal_stock", "raw_discount", "cmt_count", "is_preferred_plus_seller"]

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

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "random_state": 42,
    "n_jobs": -1,
}

LOCAL_MODEL_PARAMS = {
    "n_estimators": 80,
    "max_depth": 12,
    "random_state": 42,
    "n_jobs": -1,
}
