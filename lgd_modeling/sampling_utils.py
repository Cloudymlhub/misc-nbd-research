"""
Sampling and Data Splitting Utilities
Supports time-based and categorical stratified sampling with flexible split ratios
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split


def sample(
    df: pd.DataFrame,
    ratios: List[float] = [0.6, 0.2, 0.2],
    sample_column: Optional[str] = None,
    is_date: bool = True,
    split_names: Optional[List[str]] = None,
    date_split_points: Optional[List[str]] = None,
    random_state: int = 42
) -> Dict[str, pd.DataFrame]:
    """
    Flexible sampling function supporting time-based or categorical sampling with N-way splits.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    ratios : list of float, default=[0.6, 0.2, 0.2]
        Proportions for each split. Must sum to 1.0.
        - 2 ratios: binary split (e.g., [0.8, 0.2] for train/test)
        - 3 ratios: three-way split (e.g., [0.6, 0.2, 0.2] for train/test/oot)
        - 4+ ratios: custom N-way split
    sample_column : str, optional
        Column name to use for sampling.
        - If is_date=True: date column for chronological split
        - If is_date=False: categorical column for stratified split
        - If None and is_date=False: random split without stratification
    is_date : bool, default=True
        If True, perform time-based sampling; otherwise categorical sampling
    split_names : list of str, optional
        Names for each split. If None, defaults to:
        - 2 splits: ['train', 'test']
        - 3 splits: ['train', 'test', 'oot']
        - 4+ splits: ['split_0', 'split_1', ...]
    date_split_points : list of str, optional
        Custom date split points for time-based sampling.
        Length must be len(ratios) - 1.
        E.g., ['2023-12-31', '2024-06-30'] for 3 splits
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    dict of str -> pd.DataFrame
        Dictionary with split names as keys and DataFrames as values
        
    Examples
    --------
    >>> # Classic 3-way time-based split
    >>> splits = sample(df, ratios=[0.6, 0.2, 0.2], sample_column='date', is_date=True)
    >>> # Returns: {'train': df1, 'test': df2, 'oot': df3}
    
    >>> # Binary stratified split
    >>> splits = sample(df, ratios=[0.8, 0.2], sample_column='region', is_date=False)
    >>> # Returns: {'train': df1, 'test': df2}
    
    >>> # 4-way custom split
    >>> splits = sample(df, ratios=[0.5, 0.2, 0.2, 0.1], 
    ...                 split_names=['train', 'val', 'test', 'holdout'],
    ...                 sample_column='date', is_date=True)
    
    >>> # Random split (no stratification)
    >>> splits = sample(df, ratios=[0.7, 0.3], sample_column=None, is_date=False)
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
    
    # Generate default split names if not provided
    if split_names is None:
        if len(ratios) == 2:
            split_names = ['train', 'test']
        elif len(ratios) == 3:
            split_names = ['train', 'test', 'oot']
        else:
            split_names = [f'split_{i}' for i in range(len(ratios))]
    
    if len(split_names) != len(ratios):
        raise ValueError(f"split_names length ({len(split_names)}) must match ratios length ({len(ratios)})")
    
    # Validate date_split_points if provided
    if date_split_points is not None:
        if len(date_split_points) != len(ratios) - 1:
            raise ValueError(
                f"date_split_points length ({len(date_split_points)}) must be "
                f"len(ratios) - 1 = {len(ratios) - 1}"
            )
    
    # Perform split based on is_date flag
    if is_date:
        if sample_column is None:
            raise ValueError("sample_column is required for time-based sampling (is_date=True)")
        return _time_based_split(
            df, sample_column, ratios, split_names, date_split_points
        )
    else:
        return _categorical_split(
            df, sample_column, ratios, split_names, random_state
        )


def _time_based_split(
    df: pd.DataFrame,
    date_column: str,
    ratios: List[float],
    split_names: List[str],
    split_points: Optional[List[str]] = None
) -> Dict[str, pd.DataFrame]:
    """
    Time-based splitting (chronological) with flexible N-way splits.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    date_column : str
        Name of the date column
    ratios : list of float
        Proportions for each split (must sum to 1.0)
    split_names : list of str
        Names for each split
    split_points : list of str, optional
        Custom date boundaries (length must be len(ratios) - 1)
        E.g., ['2023-12-31', '2024-06-30'] for 3 splits
        
    Returns
    -------
    dict of str -> pd.DataFrame
        Dictionary with split names as keys
    """
    df_sorted = df.sort_values(date_column).reset_index(drop=True)
    n = len(df_sorted)
    
    if split_points:
        # Custom date split points
        split_dates = [pd.to_datetime(sp) for sp in split_points]
        
        # Create splits based on date boundaries
        splits = {}
        for i, name in enumerate(split_names):
            if i == 0:
                # First split: up to first boundary
                mask = df_sorted[date_column] <= split_dates[0]
            elif i == len(split_names) - 1:
                # Last split: after last boundary
                mask = df_sorted[date_column] > split_dates[-1]
            else:
                # Middle splits: between boundaries
                mask = (df_sorted[date_column] > split_dates[i-1]) & \
                       (df_sorted[date_column] <= split_dates[i])
            
            splits[name] = df_sorted[mask].reset_index(drop=True)
    else:
        # Ratio-based split
        cumulative_ratios = np.cumsum(ratios)
        split_indices = [int(n * cr) for cr in cumulative_ratios[:-1]]
        
        # Create splits based on indices
        splits = {}
        start_idx = 0
        for i, (name, end_idx) in enumerate(zip(split_names[:-1], split_indices)):
            splits[name] = df_sorted.iloc[start_idx:end_idx].reset_index(drop=True)
            start_idx = end_idx
        
        # Last split gets remaining rows
        splits[split_names[-1]] = df_sorted.iloc[start_idx:].reset_index(drop=True)
    
    return splits


def _categorical_split(
    df: pd.DataFrame,
    stratify_column: Optional[str],
    ratios: List[float],
    split_names: List[str],
    random_state: int
) -> Dict[str, pd.DataFrame]:
    """
    Categorical stratified splitting with flexible N-way splits.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    stratify_column : str, optional
        Column to stratify by. If None, performs random split.
    ratios : list of float
        Proportions for each split (must sum to 1.0)
    split_names : list of str
        Names for each split
    random_state : int
        Random seed
        
    Returns
    -------
    dict of str -> pd.DataFrame
        Dictionary with split names as keys
    """
    splits = {}
    remaining_df = df.copy()
    remaining_ratio = 1.0
    
    stratify = df[stratify_column] if stratify_column else None
    
    # Iteratively split off each portion
    for i, (name, ratio) in enumerate(zip(split_names[:-1], ratios[:-1])):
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
        
        splits[name] = split_df.reset_index(drop=True)
        remaining_df = keep_df
        remaining_ratio -= ratio
    
    # Last split gets all remaining data
    splits[split_names[-1]] = remaining_df.reset_index(drop=True)
    
    return splits


def get_sample_summary(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Generate summary statistics for sampled datasets.
    
    Parameters
    ----------
    data_dict : dict of str -> pd.DataFrame
        Dictionary with split DataFrames (any number of splits)
        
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
