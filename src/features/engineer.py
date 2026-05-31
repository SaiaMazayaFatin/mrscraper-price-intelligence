"""Feature engineering helpers used by training and inference pipelines."""

import pandas as pd
import numpy as np
from src.config import COLS_TO_DROP


def extract_features(df):
    """Create model-ready features from the raw input DataFrame.

    The function removes redundant columns, derives time-based signals,
    and computes discount depth when required price columns are available.

    Args:
        df: Raw input DataFrame.

    Returns:
        A transformed DataFrame with engineered features.
    """
    df_out = df.copy()
    cols_to_drop_existing = [col for col in COLS_TO_DROP if col in df_out.columns]
    df_out = df_out.drop(columns=cols_to_drop_existing)

    if 'capturedAt' in df_out.columns:
        df_out['capturedAt'] = pd.to_datetime(df_out['capturedAt'])
        df_out['hour'] = df_out['capturedAt'].dt.hour
        df_out['day_of_week'] = df_out['capturedAt'].dt.dayofweek
        df_out['is_weekend'] = df_out['day_of_week'].isin([5, 6]).astype(int)
        df_out = df_out.drop(columns=['capturedAt'])
    else:
        df_out['hour'] = pd.NA
        df_out['day_of_week'] = pd.NA
        df_out['is_weekend'] = pd.NA

    if 'priceBeforeDiscount' in df_out.columns and 'item_price_min' in df_out.columns:
        df_out['discount_depth'] = np.where(
            df_out['priceBeforeDiscount'] > 0,
            (df_out['priceBeforeDiscount'] - df_out['item_price_min']) / df_out['priceBeforeDiscount'],
            0
        )
    else:
        df_out['discount_depth'] = pd.NA

    return df_out
