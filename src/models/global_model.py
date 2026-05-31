"""Global regression model used as baseline price predictor."""

import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from src.config import RF_PARAMS


class GlobalPriceModel:
    """Wrapper for a RandomForest-based global model."""

    def __init__(self):
        """Initialize the underlying regressor."""
        self.model = RandomForestRegressor(**RF_PARAMS)

    def train(self, X_train, y_train_log):
        """Train the global model on feature matrix and log-transformed target."""
        self.model.fit(X_train, y_train_log)

    def predict(self, X):
        """Predict prices and convert from log scale back to original scale."""
        y_pred_log = self.model.predict(X)
        return np.expm1(y_pred_log)

    def save_model(self, path):
        """Persist the trained model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
