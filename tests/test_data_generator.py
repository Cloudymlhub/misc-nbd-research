"""
Tests for data generation module
"""
import pandas as pd
import numpy as np
from lgd_modeling.data_generator import generate_lgd_data, add_time_dimension


def test_generate_lgd_data():
    """Test basic data generation"""
    df = generate_lgd_data(n_rows=1000, random_state=42)
    
    assert len(df) == 1000
    assert 'lgd' in df.columns
    assert 'exposure_amount' in df.columns
    assert 'collateral_value' in df.columns
    assert 'region' in df.columns
    assert 'product_type' in df.columns
    assert 'collateral_secured' in df.columns
    assert 'recovery_initiated' in df.columns
    
    # Check LGD bounds
    assert df['lgd'].min() >= 0
    assert df['lgd'].max() <= 1
    
    # Check binary features
    assert set(df['collateral_secured'].unique()).issubset({0, 1})
    assert set(df['recovery_initiated'].unique()).issubset({0, 1})


def test_lgd_mean():
    """Test that LGD mean is close to target"""
    df = generate_lgd_data(n_rows=5000, lgd_mean=0.45, random_state=42)
    assert abs(df['lgd'].mean() - 0.45) < 0.05  # Within 5% tolerance


def test_censored_observations():
    """Test that censored observations exist"""
    df = generate_lgd_data(n_rows=1000, censored_prob=0.2, random_state=42)
    censored = ((df['lgd'] == 0) | (df['lgd'] == 1)).sum()
    # Should have roughly 20% censored (with some tolerance)
    assert censored > 100  # At least some censored observations


def test_add_time_dimension():
    """Test adding time dimension"""
    df = generate_lgd_data(n_rows=100, random_state=42)
    df_time = add_time_dimension(df)
    
    assert 'date' in df_time.columns
    assert len(df_time) == len(df)
    assert pd.api.types.is_datetime64_any_dtype(df_time['date'])


def test_reproducibility():
    """Test that random state ensures reproducibility"""
    df1 = generate_lgd_data(n_rows=100, random_state=42)
    df2 = generate_lgd_data(n_rows=100, random_state=42)
    
    pd.testing.assert_frame_equal(df1, df2)
