"""
Data Representativeness Analysis
PSI (Population Stability Index) and PAI (Population Attribute Index) calculations
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Union


def calculate_psi(
    expected: Union[np.ndarray, pd.Series, List],
    actual: Union[np.ndarray, pd.Series, List],
    buckets: int = 10,
    epsilon: float = 1e-10
) -> float:
    """
    Calculate Population Stability Index (PSI) between two distributions.
    
    PSI measures distribution stability. Lower values indicate more stability.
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


def calculate_psi_categorical(
    expected: Union[np.ndarray, pd.Series, List],
    actual: Union[np.ndarray, pd.Series, List],
    epsilon: float = 1e-10
) -> float:
    """
    Calculate PSI for categorical variables.
    
    Returns PSI value measuring distribution difference between categories.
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


def get_rag_status(
    psi_value: float,
    green_threshold: float,
    amber_threshold: float
) -> str:
    """
    Get RAG (Red/Amber/Green) status based on PSI value.
    
    Returns status string with emoji (🟢 Green, 🟡 Amber, or 🔴 Red).
    """
    if psi_value < green_threshold:
        return "🟢 Green"
    elif psi_value < amber_threshold:
        return "🟡 Amber"
    else:
        return "🔴 Red"


def psi_analysis(
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    columns: List[str],
    green_threshold: float = 0.1,
    amber_threshold: float = 0.25,
    categorical_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Perform PSI analysis for multiple columns.
    
    Returns DataFrame with PSI results and RAG status for each column.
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
            'RAG Status': get_rag_status(psi, green_threshold=green_threshold, amber_threshold=amber_threshold)
        })
    
    return pd.DataFrame(results)


def calculate_pai(
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    attribute_col: str
) -> pd.DataFrame:
    """
    Calculate Population Attribute Index (PAI) for a categorical attribute.
    
    PAI measures the difference in distribution of a categorical variable.
    Returns DataFrame with category distributions and differences.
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

    # Calculate overall Population Attribute Index
    abs_diff = np.abs(ref_dist.values - comp_dist.values)
    pai_score = 1 - 0.5 * np.sum(abs_diff)

    pai_df.attrs["PAI"] = round(pai_score, 4)
    
    return pai_df


def get_pai_rag_status(
    pai_value: float,
    green_threshold: float,
    amber_threshold: float
) -> str:
    """
    Get RAG (Red/Amber/Green) status based on PAI value.
    
    Returns status string with emoji (🟢 Green, 🟡 Amber, or 🔴 Red).
    """
    if pai_value >= green_threshold:
        return "🟢 Green"
    elif pai_value >= amber_threshold:
        return "🟡 Amber"
    else:
        return "🔴 Red"
