"""Hybrid entity-level model that combines global and shop-specific predictors."""

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.config import LOCAL_MODEL_PARAMS


class HybridEntityModel:
    """Train local models per shop and fallback to the global model."""

    def __init__(self, min_samples=100, global_fallback_model=None):
        """Initialize hybrid model settings.

        Args:
            min_samples: Minimum rows required to train a shop-specific model.
            global_fallback_model: Trained global model used for default predictions.
        """
        self.min_samples = min_samples
        self.local_models = {}
        self.global_fallback_model = global_fallback_model

    def train(self, X_train, y_train_log):
        """Train one local model per eligible shop."""
        print(f"[Entity Model] Searching shops with at least {self.min_samples} records...")
        shop_counts = X_train['shopId'].value_counts()
        eligible_shops = shop_counts[shop_counts >= self.min_samples].index.tolist()
        print(f"[Entity Model] Eligible shops for local models: {len(eligible_shops)}")
        train_combined = X_train.copy()
        train_combined['target'] = y_train_log
        start_time = time.time()

        for shop in eligible_shops:
            shop_data = train_combined[train_combined['shopId'] == shop]
            y_shop = shop_data['target']
            X_shop = shop_data.drop(columns=['target', 'shopId'])
            model = RandomForestRegressor(**LOCAL_MODEL_PARAMS)
            model.fit(X_shop, y_shop)
            self.local_models[shop] = model

        print(f"[Entity Model] Trained {len(self.local_models)} local models in {time.time() - start_time:.2f} seconds.")

    def predict(self, X):
        """Predict with global model, then overwrite rows with local models."""
        if self.global_fallback_model is None:
            raise ValueError("Global fallback model is required for hybrid prediction.")

        print("[Entity Model] Starting hybrid prediction...")
        hybrid_preds_actual_scale = self.global_fallback_model.predict(X)
        X_drop_shop = X.drop(columns=['shopId'])
        count_local = 0

        for shop, model in self.local_models.items():
            shop_mask = (X['shopId'] == shop)
            if shop_mask.sum() > 0:
                X_shop_val = X_drop_shop[shop_mask]
                local_preds_log = model.predict(X_shop_val)
                hybrid_preds_actual_scale[shop_mask] = np.expm1(local_preds_log)
                count_local += len(local_preds_log)

        print(f"[Entity Model] {count_local} rows used a shop-specific model.")
        return hybrid_preds_actual_scale

    def save_model(self, path):
        """Save the complete hybrid model object to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"[Entity Model] Hybrid model saved to: {path}")
