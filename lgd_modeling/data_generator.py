"""
Data Generation Module for Stage 3 LGD Modeling
Generates synthetic LGD data with configurable parameters
"""

import numpy as np
import pandas as pd
from typing import Optional
from scipy.stats import beta


def generate_lgd_data(
    n_rows: int = 5000,
    lgd_mean: float = 0.45,
    lgd_concentration: float = 10,
    censored_prob: float = 0.15,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic Stage 3 LGD dataset.
    
    Parameters
    ----------
    n_rows : int, default=5000
        Number of observations to generate
    lgd_mean : float, default=0.45
        Target mean for LGD (between 0 and 1)
    lgd_concentration : float, default=10
        Concentration parameter for beta distribution (higher = less variance)
    censored_prob : float, default=0.15
        Probability of censored values (0 or 1)
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    pd.DataFrame
        Synthetic LGD dataset with 7 columns:
        - exposure_amount, collateral_value (numeric)
        - region, product_type (categorical)
        - collateral_secured, recovery_initiated (binary)
        - lgd (target)
    """
    np.random.seed(random_state)
    
    # Generate numeric features
    exposure_amount = np.random.lognormal(mean=10, sigma=1.5, size=n_rows)
    collateral_value = exposure_amount * np.random.uniform(0.3, 0.9, size=n_rows)
    
    # Generate categorical features
    regions = np.random.choice(
        ['North', 'South', 'East', 'West', 'Central'],
        size=n_rows,
        p=[0.25, 0.20, 0.20, 0.20, 0.15]
    )
    
    product_types = np.random.choice(
        ['Mortgage', 'Personal Loan', 'Corporate', 'SME', 'Auto Loan'],
        size=n_rows,
        p=[0.30, 0.25, 0.20, 0.15, 0.10]
    )
    
    # Generate binary features
    collateral_secured = np.random.choice([0, 1], size=n_rows, p=[0.35, 0.65])
    recovery_initiated = np.random.choice([0, 1], size=n_rows, p=[0.40, 0.60])
    
    # Generate LGD target with beta distribution
    # Beta parameters: a and b derived from mean and concentration
    a = lgd_mean * lgd_concentration
    b = (1 - lgd_mean) * lgd_concentration
    
    lgd = beta.rvs(a, b, size=n_rows, random_state=random_state)
    
    # Add censored observations (exact 0s and 1s)
    n_censored = int(n_rows * censored_prob)
    censored_idx = np.random.choice(n_rows, size=n_censored, replace=False)
    lgd[censored_idx[:n_censored//2]] = 0.0  # Full recovery
    lgd[censored_idx[n_censored//2:]] = 1.0  # Total loss
    
    # Introduce correlations with features
    # Higher exposure with lower collateral ratio tends to higher LGD
    collateral_ratio = collateral_value / exposure_amount
    lgd = lgd * (1 + 0.2 * (1 - collateral_ratio))
    
    # Secured collateral reduces LGD
    lgd = lgd * (1 - 0.15 * collateral_secured)
    
    # Recovery initiated reduces LGD
    lgd = lgd * (1 - 0.10 * recovery_initiated)
    
    # Ensure bounds [0, 1]
    lgd = np.clip(lgd, 0, 1)
    
    # Create DataFrame
    df = pd.DataFrame({
        'exposure_amount': exposure_amount,
        'collateral_value': collateral_value,
        'region': regions,
        'product_type': product_types,
        'collateral_secured': collateral_secured,
        'recovery_initiated': recovery_initiated,
        'lgd': lgd
    })
    
    return df


def add_time_dimension(
    df: pd.DataFrame,
    start_date: str = '2020-01-01',
    end_date: str = '2024-12-31'
) -> pd.DataFrame:
    """
    Add a time dimension to the dataset for time-based sampling.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    start_date : str, default='2020-01-01'
        Start date for the time range (YYYY-MM-DD format)
    end_date : str, default='2024-12-31'
        End date for the time range (YYYY-MM-DD format)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with added 'date' column
    """
    dates = pd.date_range(start=start_date, end=end_date, periods=len(df))
    df_copy = df.copy()
    df_copy['date'] = dates
    return df_copy
