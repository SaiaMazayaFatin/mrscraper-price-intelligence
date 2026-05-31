"""End-to-end training and inference pipeline for price prediction."""

import joblib
import numpy as np
import time

from src.config import (
    ENTITY_MODEL_SAVE_PATH,
    MODEL_SAVE_PATH,
    PREPROCESSOR_SAVE_PATH,
    SUBMISSION_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.data.data_loader import load_and_sort_data
from src.features.engineer import extract_features
from src.features.preprocessor import DataPreprocessor
from src.models.global_model import GlobalPriceModel
from src.models.entity_model import HybridEntityModel
from src.models.calibration import calibrate_predictions
from src.evaluation.metrics import calculate_metrics


def _split_anchor_and_target(test_raw):
    """Split test data into anchor rows (known price) and target rows (missing price)."""
    test_anchor_raw = test_raw[test_raw['price'].notnull()].copy()
    test_target_raw = test_raw[test_raw['price'].isnull()].copy()
    return test_anchor_raw, test_target_raw


def main():
    """Run data loading, modeling, calibration, and submission export."""
    print("=" * 50)
    print("Starting machine learning pipeline")
    print("=" * 50)
    start_time_total = time.time()

    print("\n=== STEP 1: DATA LOADING ===")
    train_raw = load_and_sort_data(TRAIN_DATA_PATH, is_train=True)
    test_raw = load_and_sort_data(TEST_DATA_PATH, is_train=False)

    test_anchor_raw, test_target_raw = _split_anchor_and_target(test_raw)

    print(f"Train data: {train_raw.shape}")
    print(f"Anchor test data: {test_anchor_raw.shape}")
    print(f"Target test data: {test_target_raw.shape}")

    print("\n=== STEP 2: FEATURE ENGINEERING ===")
    train_fe = extract_features(train_raw)
    test_anchor_fe = extract_features(test_anchor_raw)
    test_target_fe = extract_features(test_target_raw)
    print("Feature extraction completed.")

    print("\n=== STEP 3: SPLIT FEATURES AND TARGET ===")
    y_train_log = np.log1p(train_fe['price'])
    X_train = train_fe.drop(columns=['price'])

    y_anchor_actual = test_anchor_fe['price'].values
    X_anchor = test_anchor_fe.drop(columns=['price'])

    X_target = test_target_fe.drop(columns=['price'])
    print("Feature-target split completed.")

    print("\n=== STEP 4: PREPROCESSING ===")
    preprocessor = DataPreprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_anchor_proc = preprocessor.transform(X_anchor)
    X_target_proc = preprocessor.transform(X_target)
    PREPROCESSOR_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_SAVE_PATH)
    print(f"Preprocessor saved to {PREPROCESSOR_SAVE_PATH}")

    print("\n=== STEP 5: TRAIN GLOBAL MODEL ===")
    global_model = GlobalPriceModel()
    global_model.train(X_train_proc, y_train_log)
    global_model.save_model(MODEL_SAVE_PATH)
    print("Global model trained and saved.")

    print("\n=== STEP 6: TRAIN HYBRID ENTITY MODEL ===")
    entity_model = HybridEntityModel(min_samples=100, global_fallback_model=global_model)
    entity_model.train(X_train_proc, y_train_log)
    entity_model.save_model(ENTITY_MODEL_SAVE_PATH)

    print("\n=== STEP 7: PREDICTION, EVALUATION, AND CALIBRATION ===")
    anchor_pred_actual_scale = global_model.predict(X_anchor_proc)
    print("\nAnchor evaluation:")
    metrics = calculate_metrics(y_anchor_actual, anchor_pred_actual_scale)
    print(f"MAE  : Rp {metrics['MAE']:,.2f}")
    print(f"RMSE : Rp {metrics['RMSE']:,.2f}")
    print(f"MAPE : {metrics['MAPE_pct']:.2f}%")
    print("-" * 40)
    target_pred_uncalibrated = global_model.predict(X_target_proc)
    target_pred_calibrated, global_bias = calibrate_predictions(
        anchor_true=y_anchor_actual,
        anchor_pred=anchor_pred_actual_scale,
        target_pred=target_pred_uncalibrated,
    )
    print(f"\nGlobal bias from anchor: Rp {global_bias:,.2f}")
    print("Calibration applied to all targets.")

    print("\n=== STEP 8: SAVE SUBMISSION ===")
    submission = test_raw[test_raw['price'].isnull()][['shopId', 'itemId', 'modelId']].copy()
    submission['predicted_price'] = target_pred_calibrated
    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Final output saved to: {SUBMISSION_PATH}")
    print(f"Total pipeline time: {time.time() - start_time_total:.2f} seconds")
    print("=" * 50)


if __name__ == "__main__":
    main()
