"""
Exploratory Data Analysis Utilities
Univariate and bivariate analysis functions
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, chi2_contingency
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor


def univariate_summary(df, target_col='lgd'):
    """
    Generate comprehensive univariate summary statistics.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    target_col : str
        Name of the target column
        
    Returns
    -------
    dict
        Dictionary with 'numeric' and 'categorical' summaries
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Numeric summary
    numeric_summary = df[numeric_cols].describe().T
    numeric_summary['missing'] = df[numeric_cols].isnull().sum()
    numeric_summary['missing_pct'] = (numeric_summary['missing'] / len(df) * 100).round(2)
    
    # Add correlation with target
    if target_col in numeric_cols:
        correlations = df[numeric_cols].corr()[target_col].drop(target_col)
        numeric_summary['corr_with_target'] = correlations
    
    # Categorical summary
    cat_summary = []
    for col in categorical_cols:
        cat_summary.append({
            'variable': col,
            'n_unique': df[col].nunique(),
            'missing': df[col].isnull().sum(),
            'missing_pct': (df[col].isnull().sum() / len(df) * 100).round(2),
            'top_value': df[col].mode()[0] if len(df[col].mode()) > 0 else None,
            'top_freq': df[col].value_counts().iloc[0] if len(df) > 0 else 0
        })
    
    return {
        'numeric': numeric_summary,
        'categorical': pd.DataFrame(cat_summary) if cat_summary else None
    }


def correlation_with_target(df, target_col='lgd', method='spearman'):
    """
    Calculate correlation of all features with target variable.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    target_col : str
        Target column name
    method : str
        Correlation method ('spearman' or 'pearson')
        
    Returns
    -------
    pd.DataFrame
        Correlations sorted by absolute value
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if target_col not in numeric_cols:
        raise ValueError(f"Target column '{target_col}' must be numeric")
    
    correlations = []
    
    for col in numeric_cols:
        if col != target_col:
            if method == 'spearman':
                corr, pval = spearmanr(df[col], df[target_col], nan_policy='omit')
            else:
                corr = df[[col, target_col]].corr().iloc[0, 1]
                pval = np.nan
            
            correlations.append({
                'variable': col,
                'correlation': corr,
                'abs_correlation': abs(corr),
                'p_value': pval
            })
    
    corr_df = pd.DataFrame(correlations).sort_values('abs_correlation', ascending=False)
    return corr_df


def calculate_vif(df, feature_cols):
    """
    Calculate Variance Inflation Factor (VIF) for multicollinearity detection.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    feature_cols : list
        List of feature column names to analyze
        
    Returns
    -------
    pd.DataFrame
        VIF values for each feature
    """
    # Prepare data
    X = df[feature_cols].copy()
    
    # Handle categorical variables (one-hot encode)
    X = pd.get_dummies(X, drop_first=True)
    
    # Remove any NaN values
    X = X.dropna()
    
    # Calculate VIF
    vif_data = []
    for i in range(len(X.columns)):
        vif = variance_inflation_factor(X.values, i)
        vif_data.append({
            'variable': X.columns[i],
            'VIF': vif
        })
    
    vif_df = pd.DataFrame(vif_data).sort_values('VIF', ascending=False)
    return vif_df


def crosstab_analysis(df, col1, col2, normalize=True):
    """
    Create cross-tabulation for two categorical variables.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    col1 : str
        First categorical column
    col2 : str
        Second categorical column
    normalize : bool
        If True, show proportions; otherwise show counts
        
    Returns
    -------
    pd.DataFrame
        Cross-tabulation with chi-square test results
    """
    # Create crosstab
    crosstab = pd.crosstab(
        df[col1], 
        df[col2], 
        normalize='all' if normalize else False,
        margins=True
    )
    
    # Chi-square test
    contingency = pd.crosstab(df[col1], df[col2])
    chi2, pval, dof, expected = chi2_contingency(contingency)
    
    # Return results
    return {
        'crosstab': crosstab,
        'chi2': chi2,
        'p_value': pval,
        'dof': dof
    }


def binary_association(df, bin_col1, bin_col2):
    """
    Analyze association between two binary variables.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    bin_col1 : str
        First binary column
    bin_col2 : str
        Second binary column
        
    Returns
    -------
    dict
        Association metrics including odds ratio and chi-square
    """
    crosstab = pd.crosstab(df[bin_col1], df[bin_col2])
    
    # Calculate odds ratio
    if crosstab.shape == (2, 2):
        a, b = crosstab.iloc[0, 0], crosstab.iloc[0, 1]
        c, d = crosstab.iloc[1, 0], crosstab.iloc[1, 1]
        odds_ratio = (a * d) / (b * c) if (b * c) > 0 else np.inf
    else:
        odds_ratio = np.nan
    
    # Chi-square test
    chi2, pval, dof, expected = chi2_contingency(crosstab)
    
    return {
        'crosstab': crosstab,
        'odds_ratio': odds_ratio,
        'chi2': chi2,
        'p_value': pval
    }


def target_rate_by_category(df, categorical_col, target_col='lgd'):
    """
    Calculate mean target value by categorical variable levels.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    categorical_col : str
        Categorical column name
    target_col : str
        Target column name
        
    Returns
    -------
    pd.DataFrame
        Mean, median, and std of target by category
    """
    summary = df.groupby(categorical_col)[target_col].agg([
        ('count', 'count'),
        ('mean', 'mean'),
        ('median', 'median'),
        ('std', 'std')
    ]).reset_index()
    
    summary = summary.sort_values('mean', ascending=False)
    return summary
