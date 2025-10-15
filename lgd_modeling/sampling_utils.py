"""
Sampling and Data Splitting Utilities
Supports time-based and categorical stratified sampling
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from sklearn.model_selection import train_test_split


def flexible_sample(
    df: pd.DataFrame,
    sample_column: Optional[str] = None,
    is_date: bool = True,
    train_ratio: float = 0.60,
    test_ratio: float = 0.20,
    oot_ratio: float = 0.20,
    date_split_points: Optional[Tuple[str, str]] = None,
    random_state: int = 42
) -> Dict[str, pd.DataFrame]:
    """
    Flexible sampling function supporting time-based or categorical sampling.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    sample_column : str, optional
        Column name to use for sampling.
        - If is_date=True: date column for chronological split
        - If is_date=False: categorical column for stratified split
        - If None and is_date=False: random split without stratification
    is_date : bool, default=True
        If True, perform time-based sampling; otherwise categorical sampling
    train_ratio : float, default=0.60
        Proportion for training set
    test_ratio : float, default=0.20
        Proportion for test set
    oot_ratio : float, default=0.20
        Proportion for out-of-time/validation set
    date_split_points : tuple of str, optional
        Custom date split points (train_end, test_end) for time-based sampling
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    dict of str -> pd.DataFrame
        Dictionary with keys 'train', 'test', 'oot' containing DataFrames
        
    Examples
    --------
    >>> # Time-based sampling
    >>> splits = flexible_sample(df, sample_column='date', is_date=True)
    
    >>> # Stratified categorical sampling
    >>> splits = flexible_sample(df, sample_column='region', is_date=False)
    
    >>> # Random sampling (no stratification)
    >>> splits = flexible_sample(df, sample_column=None, is_date=False)
    """
    if is_date:
        if sample_column is None:
            raise ValueError("sample_column is required for time-based sampling (is_date=True)")
        return _time_based_split(
            df, sample_column, train_ratio, test_ratio, oot_ratio, date_split_points
        )
    else:
        return _categorical_split(
            df, sample_column, train_ratio, test_ratio, oot_ratio, random_state
        )


def _time_based_split(
    df: pd.DataFrame,
    date_column: str,
    train_ratio: float,
    test_ratio: float,
    oot_ratio: float,
    split_points: Optional[Tuple[str, str]] = None
) -> Dict[str, pd.DataFrame]:
    """
    Time-based splitting (chronological).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    date_column : str
        Name of the date column
    train_ratio : float
        Training set proportion
    test_ratio : float
        Test set proportion
    oot_ratio : float
        OOT set proportion
    split_points : tuple of str, optional
        Custom (train_end_date, test_end_date)
        
    Returns
    -------
    dict of str -> pd.DataFrame
        Dictionary with 'train', 'test', 'oot' splits
    """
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


def _categorical_split(
    df: pd.DataFrame,
    stratify_column: Optional[str],
    train_ratio: float,
    test_ratio: float,
    oot_ratio: float,
    random_state: int
) -> Dict[str, pd.DataFrame]:
    """
    Categorical stratified splitting.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    stratify_column : str, optional
        Column to stratify by. If None, performs random split.
    train_ratio : float
        Training set proportion
    test_ratio : float
        Test set proportion
    oot_ratio : float
        OOT set proportion
    random_state : int
        Random seed
        
    Returns
    -------
    dict of str -> pd.DataFrame
        Dictionary with 'train', 'test', 'oot' splits
    """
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


def get_sample_summary(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Generate summary statistics for sampled datasets.
    
    Parameters
    ----------
    data_dict : dict of str -> pd.DataFrame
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
