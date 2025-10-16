"""
Sampling and Data Splitting Utilities
Supports time-based (by date ranges) and categorical stratified sampling (by ratios)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split


def time_based_split(
    df: pd.DataFrame,
    date_column: str,
    split_dates: List[str]
) -> List[pd.DataFrame]:
    """
    Time-based splitting using explicit date boundaries.
    
    Returns list of DataFrames in chronological order.
    - For 2 splits: ['2023-12-31'] → [df1 (≤2023-12-31), df2 (>2023-12-31)]
    - For 3 splits: ['2023-12-31', '2024-06-30'] → [df1, df2, df3]
    - For N+1 splits: provide N dates
        
    Examples
    --------
    >>> # Binary split
    >>> train, test = time_based_split(df, 'date', ['2023-12-31'])
    >>> # train: ≤2023-12-31, test: >2023-12-31
    
    >>> # Three-way split
    >>> train, test, oot = time_based_split(df, 'date', ['2023-12-31', '2024-06-30'])
    >>> # train: ≤2023-12-31, test: 2024-01-01 to 2024-06-30, oot: >2024-06-30
    
    >>> # Custom unpacking with your own names
    >>> development, validation = time_based_split(df, 'date', ['2023-12-31'])
    """
    # Validate inputs
    if not isinstance(split_dates, (list, tuple)):
        raise TypeError("split_dates must be a list or tuple of date strings")
    
    if len(split_dates) < 1:
        raise ValueError("split_dates must contain at least 1 date for a binary split")
    
    # Sort by date
    df_sorted = df.sort_values(date_column).reset_index(drop=True)
    
    # Convert split dates to datetime
    split_date_objs = [pd.to_datetime(sp) for sp in split_dates]
    
    # Create splits based on date boundaries
    splits = []
    n_splits = len(split_dates) + 1
    
    for i in range(n_splits):
        if i == 0:
            # First split: up to first boundary
            mask = df_sorted[date_column] <= split_date_objs[0]
        elif i == n_splits - 1:
            # Last split: after last boundary
            mask = df_sorted[date_column] > split_date_objs[-1]
        else:
            # Middle splits: between boundaries
            mask = (df_sorted[date_column] > split_date_objs[i-1]) & \
                   (df_sorted[date_column] <= split_date_objs[i])
        
        splits.append(df_sorted[mask].reset_index(drop=True))
    
    return splits


def categorical_split(
    df: pd.DataFrame,
    ratios: List[float],
    stratify_column: Optional[str] = None,
    random_state: int = 42
) -> List[pd.DataFrame]:
    """
    Categorical stratified splitting using ratio-based splits.
    
    Returns list of DataFrames in order of ratios. Ratios must sum to 1.0.
    - 2 ratios: binary split (e.g., [0.8, 0.2])
    - 3 ratios: three-way split (e.g., [0.6, 0.2, 0.2])
    - 4+ ratios: custom N-way split
        
    Examples
    --------
    >>> # Binary stratified split
    >>> train, test = categorical_split(df, ratios=[0.8, 0.2], stratify_column='region')
    >>> # train: 80%, test: 20%
    
    >>> # Three-way stratified split
    >>> train, test, oot = categorical_split(df, ratios=[0.6, 0.2, 0.2], stratify_column='product_type')
    >>> # train: 60%, test: 20%, oot: 20%
    
    >>> # Random split (no stratification)
    >>> train, test = categorical_split(df, ratios=[0.7, 0.3])
    
    >>> # Custom unpacking
    >>> development, validation, test = categorical_split(
    ...     df, ratios=[0.5, 0.25, 0.25], stratify_column='target_class'
    ... )
    """
    # Validate ratios
    if not isinstance(ratios, (list, tuple)):
        raise TypeError("ratios must be a list or tuple of floats")
    
    if len(ratios) < 2:
        raise ValueError("ratios must contain at least 2 values for a split")
    
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios must sum to 1.0, got {sum(ratios):.4f}")
    
    if any(r <= 0 for r in ratios):
        raise ValueError("all ratios must be positive")
    
    splits = []
    remaining_df = df.copy()
    remaining_ratio = 1.0
    
    # Iteratively split off each portion
    for i, ratio in enumerate(ratios[:-1]):
        # Calculate the proportion of remaining data for this split
        split_size = ratio / remaining_ratio
        
        # Prepare stratification for current split
        current_stratify = remaining_df[stratify_column] if stratify_column else None
        
        # Split off current portion
        keep_df, split_df = train_test_split(
            remaining_df,
            test_size=split_size,
            stratify=current_stratify,
            random_state=random_state + i  # Vary seed for each split
        )
        
        splits.append(split_df.reset_index(drop=True))
        remaining_df = keep_df
        remaining_ratio -= ratio
    
    # Last split gets all remaining data
    splits.append(remaining_df.reset_index(drop=True))
    
    return splits


