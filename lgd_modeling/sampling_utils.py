"""
Sampling and Data Splitting Utilities
Supports time-based and categorical stratified sampling
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def flexible_sample(
    df,
    sample_column,
    is_date=True,
    train_ratio=0.60,
    test_ratio=0.20,
    oot_ratio=0.20,
    date_split_points=None,
    stratify_column=None,
    random_state=42
):
    """
    Flexible sampling function supporting time-based or categorical sampling.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    sample_column : str
        Column name to use for sampling (date column or categorical)
    is_date : bool
        If True, perform time-based sampling; otherwise categorical sampling
    train_ratio : float
        Proportion for training set
    test_ratio : float
        Proportion for test set
    oot_ratio : float
        Proportion for out-of-time/validation set
    date_split_points : tuple of str, optional
        Custom date split points (train_end, test_end) for time-based sampling
    stratify_column : str, optional
        Column to stratify by for categorical sampling
    random_state : int
        Random seed for reproducibility
        
    Returns
    -------
    dict
        Dictionary with keys 'train', 'test', 'oot' containing DataFrames
    """
    if is_date:
        return _time_based_split(
            df, sample_column, train_ratio, test_ratio, oot_ratio, date_split_points
        )
    else:
        return _categorical_split(
            df, train_ratio, test_ratio, oot_ratio, stratify_column, random_state
        )


def _time_based_split(df, date_column, train_ratio, test_ratio, oot_ratio, split_points=None):
    """Time-based splitting (chronological)."""
    df_sorted = df.sort_values(date_column).reset_index(drop=True)
    n = len(df_sorted)
    
    if split_points:
        # Custom date split points
        train_end, test_end = pd.to_datetime(split_points)
        train_df = df_sorted[df_sorted[date_column] <= train_end]
        test_df = df_sorted[
            (df_sorted[date_column] > train_end) & (df_sorted[date_column] <= test_end)
        ]
        oot_df = df_sorted[df_sorted[date_column] > test_end]
    else:
        # Ratio-based split
        train_end_idx = int(n * train_ratio)
        test_end_idx = int(n * (train_ratio + test_ratio))
        
        train_df = df_sorted.iloc[:train_end_idx]
        test_df = df_sorted.iloc[train_end_idx:test_end_idx]
        oot_df = df_sorted.iloc[test_end_idx:]
    
    return {
        'train': train_df.reset_index(drop=True),
        'test': test_df.reset_index(drop=True),
        'oot': oot_df.reset_index(drop=True)
    }


def _categorical_split(df, train_ratio, test_ratio, oot_ratio, stratify_column, random_state):
    """Categorical stratified splitting."""
    # First split: train vs (test + oot)
    test_oot_ratio = test_ratio + oot_ratio
    
    stratify = df[stratify_column] if stratify_column else None
    
    train_df, test_oot_df = train_test_split(
        df,
        test_size=test_oot_ratio,
        stratify=stratify,
        random_state=random_state
    )
    
    # Second split: test vs oot
    oot_relative_ratio = oot_ratio / test_oot_ratio
    
    stratify_test = test_oot_df[stratify_column] if stratify_column else None
    
    test_df, oot_df = train_test_split(
        test_oot_df,
        test_size=oot_relative_ratio,
        stratify=stratify_test,
        random_state=random_state
    )
    
    return {
        'train': train_df.reset_index(drop=True),
        'test': test_df.reset_index(drop=True),
        'oot': oot_df.reset_index(drop=True)
    }


def get_sample_summary(data_dict):
    """
    Generate summary statistics for sampled datasets.
    
    Parameters
    ----------
    data_dict : dict
        Dictionary with 'train', 'test', 'oot' DataFrames
        
    Returns
    -------
    pd.DataFrame
        Summary table with sample sizes and proportions
    """
    summary = []
    total = sum(len(df) for df in data_dict.values())
    
    for split_name, df in data_dict.items():
        summary.append({
            'Split': split_name.capitalize(),
            'N': len(df),
            'Proportion': f"{len(df)/total:.1%}"
        })
    
    return pd.DataFrame(summary)
