"""Preprocessing utilities for feature imputation, encoding, and scaling."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES


class DataPreprocessor:
    """Apply the same preprocessing steps for train and inference data."""

    def __init__(self):
        """Initialize imputers, encoder, and scaler."""
        self.num_imputer = SimpleImputer(strategy='median')
        self.cat_imputer = SimpleImputer(strategy='constant', fill_value='Unknown')
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        self.scaler = StandardScaler()

    def _ensure_expected_columns(self, df):
        """Ensure the input contains all expected model features.

        Missing columns are added with null values so downstream transforms
        can run consistently.
        """
        df_out = df.copy()
        for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
            if column not in df_out.columns:
                df_out[column] = pd.NA
        return df_out

    def fit_transform(self, df):
        """Fit preprocessors on training data and return transformed features."""
        df_out = self._ensure_expected_columns(df)
        df_out[NUMERIC_FEATURES] = self.num_imputer.fit_transform(df_out[NUMERIC_FEATURES])
        df_out[CATEGORICAL_FEATURES] = self.cat_imputer.fit_transform(df_out[CATEGORICAL_FEATURES])
        df_out[CATEGORICAL_FEATURES] = self.encoder.fit_transform(df_out[CATEGORICAL_FEATURES])
        df_out[NUMERIC_FEATURES] = self.scaler.fit_transform(df_out[NUMERIC_FEATURES])
        return df_out

    def transform(self, df):
        """Transform validation/test data using already-fitted preprocessors."""
        df_out = self._ensure_expected_columns(df)
        df_out[NUMERIC_FEATURES] = self.num_imputer.transform(df_out[NUMERIC_FEATURES])
        df_out[CATEGORICAL_FEATURES] = self.cat_imputer.transform(df_out[CATEGORICAL_FEATURES])
        df_out[CATEGORICAL_FEATURES] = self.encoder.transform(df_out[CATEGORICAL_FEATURES])
        df_out[NUMERIC_FEATURES] = self.scaler.transform(df_out[NUMERIC_FEATURES])
        return df_out
