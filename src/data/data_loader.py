"""Utilities for loading and ordering raw datasets."""

import pandas as pd


def load_and_sort_data(filepath, is_train=True):
    """Load a CSV file and sort by capture time for training data.

    Args:
        filepath: CSV file location.
        is_train: Whether the file is a training dataset.

    Returns:
        A pandas DataFrame, sorted by ``capturedAt`` when applicable.
    """
    df = pd.read_csv(filepath)
    if is_train and 'capturedAt' in df.columns:
        df['capturedAt'] = pd.to_datetime(df['capturedAt'])
        if not df['capturedAt'].is_monotonic_increasing:
            df = df.sort_values(by='capturedAt').reset_index(drop=True)
    return df
