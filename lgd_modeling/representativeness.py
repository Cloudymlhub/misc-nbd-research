"""
Data Representativeness Analysis
PSI (Population Stability Index) and PAI (Population Attribute Index) calculations
"""

import pandas as pd
import numpy as np


def calculate_psi(expected, actual, buckets=10, epsilon=1e-10):
    """
    Calculate Population Stability Index (PSI) between two distributions.
    
    Parameters
    ----------
    expected : array-like
        Expected (baseline) distribution values
    actual : array-like
        Actual (comparison) distribution values
    buckets : int
        Number of buckets for binning (for continuous variables)
    epsilon : float
        Small value to avoid division by zero
        
    Returns
    -------
    float
        PSI value
    """
    # Create bins based on expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)  # Remove duplicates
    
    # Count observations in each bucket
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]
    
    # Calculate proportions
    expected_prop = expected_counts / len(expected) + epsilon
    actual_prop = actual_counts / len(actual) + epsilon
    
    # PSI formula
    psi = np.sum((actual_prop - expected_prop) * np.log(actual_prop / expected_prop))
    
    return psi


def calculate_psi_categorical(expected, actual, epsilon=1e-10):
    """
    Calculate PSI for categorical variables.
    
    Parameters
    ----------
    expected : array-like
        Expected (baseline) categorical values
    actual : array-like
        Actual (comparison) categorical values
    epsilon : float
        Small value to avoid division by zero
        
    Returns
    -------
    float
        PSI value
    """
    # Get value counts as proportions
    expected_prop = pd.Series(expected).value_counts(normalize=True).sort_index()
    actual_prop = pd.Series(actual).value_counts(normalize=True).sort_index()
    
    # Align indices (ensure both have same categories)
    all_categories = expected_prop.index.union(actual_prop.index)
    expected_prop = expected_prop.reindex(all_categories, fill_value=epsilon)
    actual_prop = actual_prop.reindex(all_categories, fill_value=epsilon)
    
    # PSI formula
    psi = np.sum((actual_prop - expected_prop) * np.log(actual_prop / expected_prop))
    
    return psi


def get_rag_status(psi_value):
    """
    Get RAG (Red/Amber/Green) status based on PSI value.
    
    Parameters
    ----------
    psi_value : float
        PSI value
        
    Returns
    -------
    str
        RAG status with emoji
    """
    if psi_value < 0.1:
        return "🟢 Green"
    elif psi_value < 0.25:
        return "🟡 Amber"
    else:
        return "🔴 Red"


def psi_analysis(reference_df, comparison_df, columns, categorical_cols=None):
    """
    Perform PSI analysis for multiple columns.
    
    Parameters
    ----------
    reference_df : pd.DataFrame
        Reference (expected) dataset
    comparison_df : pd.DataFrame
        Comparison (actual) dataset
    columns : list
        List of column names to analyze
    categorical_cols : list, optional
        List of categorical columns (uses different PSI calculation)
        
    Returns
    -------
    pd.DataFrame
        PSI results with RAG status
    """
    if categorical_cols is None:
        categorical_cols = []
    
    results = []
    
    for col in columns:
        if col in categorical_cols:
            psi = calculate_psi_categorical(reference_df[col], comparison_df[col])
        else:
            psi = calculate_psi(reference_df[col], comparison_df[col])
        
        results.append({
            'Variable': col,
            'PSI': psi,
            'RAG Status': get_rag_status(psi)
        })
    
    return pd.DataFrame(results)


def calculate_pai(reference_df, comparison_df, attribute_col):
    """
    Calculate Population Attribute Index (PAI) for a categorical attribute.
    
    PAI measures the difference in distribution of a categorical variable.
    
    Parameters
    ----------
    reference_df : pd.DataFrame
        Reference dataset
    comparison_df : pd.DataFrame
        Comparison dataset
    attribute_col : str
        Categorical column name
        
    Returns
    -------
    pd.DataFrame
        PAI analysis by category
    """
    ref_dist = reference_df[attribute_col].value_counts(normalize=True).sort_index()
    comp_dist = comparison_df[attribute_col].value_counts(normalize=True).sort_index()
    
    # Align categories
    all_categories = ref_dist.index.union(comp_dist.index)
    ref_dist = ref_dist.reindex(all_categories, fill_value=0)
    comp_dist = comp_dist.reindex(all_categories, fill_value=0)
    
    pai_df = pd.DataFrame({
        'Category': all_categories,
        'Reference %': (ref_dist.values * 100).round(2),
        'Comparison %': (comp_dist.values * 100).round(2),
        'Difference (pp)': ((comp_dist.values - ref_dist.values) * 100).round(2)
    })
    
    return pai_df
