"""
Utility functions for data preparation and model diagnostics
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from statsmodels.stats.outliers_influence import variance_inflation_factor


def prepare_features(
    df: pd.DataFrame,
    target_col: str = 'lgd',
    categorical_cols: Optional[List[str]] = None,
    drop_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Prepare feature matrix for modeling with one-hot encoding and intercept.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing features and target.
    target_col : str, default='lgd'
        Name of the target variable column.
    categorical_cols : list of str, optional
        List of categorical columns to one-hot encode.
    drop_cols : list of str, optional
        Additional columns to drop (besides target_col).
    
    Returns
    -------
    X : pd.DataFrame
        Feature matrix with intercept and one-hot encoded categoricals.
    y : pd.Series
        Target variable.
    feature_names : list of str
        List of feature column names in X.
    """
    df_copy = df.copy()
    
    # Separate target
    y = df_copy[target_col]
    
    # Drop target and any additional columns
    cols_to_drop = [target_col]
    if drop_cols:
        cols_to_drop.extend(drop_cols)
    
    X = df_copy.drop(columns=cols_to_drop, errors='ignore')
    
    # One-hot encode categorical variables
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Add intercept
    X.insert(0, 'intercept', 1)
    
    feature_names = X.columns.tolist()
    
    return X, y, feature_names


def calculate_model_vif(X: pd.DataFrame, exclude_intercept: bool = True) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factor (VIF) for model features.
    
    VIF quantifies multicollinearity. VIF > 10 indicates high multicollinearity.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (should include all model features).
    exclude_intercept : bool, default=True
        Whether to exclude the intercept column from VIF calculation.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['feature', 'VIF'] sorted by VIF descending.
    """
    X_vif = X.copy()
    
    # Exclude intercept if requested
    if exclude_intercept and 'intercept' in X_vif.columns:
        X_vif = X_vif.drop(columns=['intercept'])
    
    # Calculate VIF for each feature
    vif_data = []
    for i, col in enumerate(X_vif.columns):
        vif = variance_inflation_factor(X_vif.values, i)
        vif_data.append({'feature': col, 'VIF': vif})
    
    vif_df = pd.DataFrame(vif_data)
    vif_df = vif_df.sort_values('VIF', ascending=False).reset_index(drop=True)
    
    return vif_df


def check_coefficient_signs(
    model_summary: pd.DataFrame,
    expected_signs: Dict[str, int]
) -> pd.DataFrame:
    """
    Check if model coefficient signs match business expectations.
    
    Parameters
    ----------
    model_summary : pd.DataFrame
        Model summary from TobitModel.summary() with columns including
        'variable' and 'coefficient'.
    expected_signs : dict of str -> int
        Dictionary mapping variable names to expected signs:
        - 1 for positive expected
        - -1 for negative expected
        - 0 for no expectation
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['variable', 'coefficient', 'actual_sign',
        'expected_sign', 'status'] where status is 'PASS', 'FAIL', or 'NO EXPECTATION'.
    """
    results = []
    
    for _, row in model_summary.iterrows():
        var = row['variable']
        coef = row['coefficient']
        
        # Skip intercept
        if var == 'intercept':
            continue
        
        actual_sign = 1 if coef > 0 else -1 if coef < 0 else 0
        expected_sign = expected_signs.get(var, 0)
        
        # Determine status
        if expected_sign == 0:
            status = 'NO EXPECTATION'
        elif actual_sign == expected_sign:
            status = 'PASS ✓'
        else:
            status = 'FAIL ✗'
        
        results.append({
            'variable': var,
            'coefficient': coef,
            'actual_sign': '+' if actual_sign > 0 else '-' if actual_sign < 0 else '0',
            'expected_sign': '+' if expected_sign > 0 else '-' if expected_sign < 0 else 'None',
            'status': status
        })
    
    return pd.DataFrame(results)


def create_expected_signs_template(
    feature_names: List[str],
    target_type: str = 'lgd'
) -> Dict[str, int]:
    """
    Create a template dictionary for expected coefficient signs.
    
    Useful for quickly setting up sign expectations for common LGD features.
    
    Parameters
    ----------
    feature_names : list of str
        List of feature names in the model.
    target_type : str, default='lgd'
        Type of target variable. Currently only supports 'lgd'.
    
    Returns
    -------
    dict of str -> int
        Dictionary mapping feature names to expected signs (0 = no expectation).
        User should modify this template based on business logic.
    
    Examples
    --------
    >>> feature_names = ['exposure_amount', 'collateral_value', 'region_North']
    >>> template = create_expected_signs_template(feature_names)
    >>> template['collateral_value'] = -1  # Higher collateral → lower LGD
    >>> template['exposure_amount'] = 0    # No clear expectation
    """
    if target_type.lower() != 'lgd':
        raise ValueError("Currently only 'lgd' target type is supported")
    
    # Common LGD feature expectations
    common_expectations = {
        'collateral_value': -1,      # Higher collateral → lower LGD
        'collateral_secured': -1,    # Secured → lower LGD
        'recovery_initiated': -1,    # Recovery actions → lower LGD
        'exposure_amount': 0,        # Unclear direction
        'time_to_default': 0,        # Unclear direction
    }
    
    # Initialize all features with no expectation
    template = {feature: 0 for feature in feature_names if feature != 'intercept'}
    
    # Apply common expectations where applicable
    for feature in template.keys():
        for key, sign in common_expectations.items():
            if key in feature.lower():
                template[feature] = sign
                break
    
    return template
