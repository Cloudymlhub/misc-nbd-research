"""
Visualization Module
All plotting functions for LGD EDA and modeling
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

def mprint(msg):
    """Helper to print as Markdown in notebooks"""
    display(Markdown(msg))

def plot_distribution(data, column, title=None, bins=50, kde=True):
    """
    Plot distribution of a variable.
    
    Parameters
    ----------
    data : pd.DataFrame or pd.Series
        Input data
    column : str, optional
        Column name (if data is DataFrame)
    title : str, optional
        Plot title
    bins : int
        Number of bins for histogram
    kde : bool
        Whether to overlay KDE
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    values = data[column] if isinstance(data, pd.DataFrame) else data
    
    ax.hist(values, bins=bins, alpha=0.6, edgecolor='black', density=True, label='Histogram')
    
    if kde:
        values_clean = values.dropna()
        if len(values_clean) > 0:
            from scipy.stats import gaussian_kde
            kde_obj = gaussian_kde(values_clean)
            x_range = np.linspace(values_clean.min(), values_clean.max(), 200)
            ax.plot(x_range, kde_obj(x_range), 'r-', linewidth=2, label='KDE')
    
    ax.set_xlabel(column if isinstance(data, pd.DataFrame) else 'Value')
    ax.set_ylabel('Density')
    ax.set_title(title or f'Distribution of {column}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df, columns=None, annot=True, cmap='coolwarm'):
    """
    Plot correlation heatmap.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    columns : list, optional
        Specific columns to include
    annot : bool
        Whether to annotate cells with values
    cmap : str
        Color map
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    data = df[columns] if columns else df.select_dtypes(include=[np.number])
    corr = data.corr()
    
    sns.heatmap(
        corr, 
        annot=annot, 
        fmt='.2f', 
        cmap=cmap, 
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    
    ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_scatter_with_regression(df, x_col, y_col, hue=None):
    """
    Scatter plot with regression line.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    x_col : str
        X-axis column
    y_col : str
        Y-axis column
    hue : str, optional
        Column for color coding
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if hue:
        for category in df[hue].unique():
            subset = df[df[hue] == category]
            ax.scatter(subset[x_col], subset[y_col], alpha=0.5, label=category)
    else:
        ax.scatter(df[x_col], df[y_col], alpha=0.5)
    
    # Add regression line
    z = np.polyfit(df[x_col].dropna(), df[y_col].dropna(), 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[x_col].min(), df[x_col].max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=2, label='Trend')
    
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'{y_col} vs {x_col}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_boxplot_by_category(df, categorical_col, numeric_col, title=None):
    """
    Box plot of numeric variable by categorical groups.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    categorical_col : str
        Categorical column
    numeric_col : str
        Numeric column
    title : str, optional
        Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    df_sorted = df.sort_values(by=[categorical_col, numeric_col])
    
    sns.boxplot(
        data=df_sorted,
        x=categorical_col,
        y=numeric_col,
        ax=ax,
        palette='Set2'
    )
    
    ax.set_title(title or f'{numeric_col} by {categorical_col}', fontsize=14, fontweight='bold')
    ax.set_xlabel(categorical_col)
    ax.set_ylabel(numeric_col)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


def plot_residuals(y_true, y_pred, title='Residual Plot'):
    """
    Plot residuals vs fitted values.
    
    Parameters
    ----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    title : str
        Plot title
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residuals vs Fitted
    axes[0].scatter(y_pred, residuals, alpha=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Fitted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Fitted')
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title('Normal Q-Q Plot')
    axes[1].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def plot_sensitivity_tornado(sensitivity_df, metric_name='Change in R²'):
    """
    Create tornado chart for sensitivity analysis.
    
    Parameters
    ----------
    sensitivity_df : pd.DataFrame
        Dataframe with 'variable' and 'impact' columns
    metric_name : str
        Name of the metric being analyzed
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Sort by absolute impact
    df_sorted = sensitivity_df.sort_values('impact', key=abs)
    
    colors = ['red' if x < 0 else 'green' for x in df_sorted['impact']]
    
    ax.barh(df_sorted['variable'], df_sorted['impact'], color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel(metric_name)
    ax.set_title('Sensitivity Analysis - Tornado Chart', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    return fig


def plot_coefficient_importance(coef_df, top_n=10):
    """
    Plot model coefficient importance.
    
    Parameters
    ----------
    coef_df : pd.DataFrame
        Dataframe with 'variable' and 'coefficient' columns
    top_n : int
        Number of top features to show
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Get top N by absolute coefficient
    df_sorted = coef_df.sort_values('abs_coefficient', ascending=False).head(top_n)
    
    colors = ['red' if x < 0 else 'green' for x in df_sorted['coefficient']]
    
    ax.barh(df_sorted['variable'], df_sorted['coefficient'], color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel('Coefficient Value')
    ax.set_title(f'Top {top_n} Model Coefficients', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(y_true, y_pred, title='Actual vs Predicted'):
    """
    Scatter plot of actual vs predicted values.
    
    Parameters
    ----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    title : str
        Plot title
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.scatter(y_true, y_pred, alpha=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual LGD')
    ax.set_ylabel('Predicted LGD')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_model_comparison(y_true, y_pred_model1, y_pred_model2, 
                          r2_model1, r2_model2,
                          model1_name='Model 1', model2_name='Model 2',
                          highlight_bounds=None):
    """
    Side-by-side comparison of two models' predictions.
    
    Parameters
    ----------
    y_true : array-like
        True values
    y_pred_model1 : array-like
        Predictions from model 1
    y_pred_model2 : array-like
        Predictions from model 2
    r2_model1 : float
        R² score for model 1
    r2_model2 : float
        R² score for model 2
    model1_name : str
        Name of model 1
    model2_name : str
        Name of model 2
    highlight_bounds : tuple, optional
        (lower, upper) bounds to highlight violations in model 2 (e.g., (0, 1))
        
    Returns
    -------
    matplotlib.figure.Figure
        Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Model 1 predictions (subplot 1)
    axes[0].scatter(y_true, y_pred_model1, alpha=0.5, s=30, 
                    color='steelblue', edgecolors='navy', linewidth=0.5)
    axes[0].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual LGD', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Predicted LGD', fontsize=11, fontweight='bold')
    axes[0].set_title(f'{model1_name} (R²={r2_model1:.4f})', fontsize=12, fontweight='bold')
    axes[0].set_xlim(-0.05, 1.05)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    
    # Model 2 predictions (subplot 2)
    axes[1].scatter(y_true, y_pred_model2, alpha=0.5, s=30, 
                    color='coral', edgecolors='darkred', linewidth=0.5)
    axes[1].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
    axes[1].set_xlabel('Actual LGD', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Predicted LGD', fontsize=11, fontweight='bold')
    axes[1].set_title(f'{model2_name} (R²={r2_model2:.4f})', fontsize=12, fontweight='bold')
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    
    # Highlight predictions outside bounds if specified
    if highlight_bounds is not None:
        lower, upper = highlight_bounds
        outside_bounds = (y_pred_model2 < lower) | (y_pred_model2 > upper)
        if outside_bounds.sum() > 0:
            axes[1].scatter(y_true[outside_bounds], y_pred_model2[outside_bounds], 
                           alpha=0.8, s=50, color='red', marker='x', linewidth=2, 
                           label=f'Outside [{lower},{upper}] ({outside_bounds.sum()} obs)')
    axes[1].legend()
    
    plt.tight_layout()
    return fig


def plot_metrics_comparison_bars(comparison_df, 
                                  model1_col_suffix='_Tobit', 
                                  model2_col_suffix='_OLS',
                                  model1_name='Tobit', 
                                  model2_name='OLS',
                                  dataset_col='dataset'):
    """
    Create side-by-side bar charts comparing model metrics.
    
    Parameters
    ----------
    comparison_df : pd.DataFrame
        DataFrame with merged metrics from both models
    model1_col_suffix : str
        Suffix for model 1 columns (e.g., '_Tobit')
    model2_col_suffix : str
        Suffix for model 2 columns (e.g., '_OLS')
    model1_name : str
        Display name for model 1
    model2_name : str
        Display name for model 2
    dataset_col : str
        Name of the dataset column
        
    Returns
    -------
    matplotlib.figure.Figure
        Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Prepare data
    datasets = comparison_df[dataset_col].str.capitalize().tolist()
    r2_model1 = comparison_df[f'R2{model1_col_suffix}'].tolist()
    r2_model2 = comparison_df[f'R2{model2_col_suffix}'].tolist()
    rmse_model1 = comparison_df[f'RMSE{model1_col_suffix}'].tolist()
    rmse_model2 = comparison_df[f'RMSE{model2_col_suffix}'].tolist()
    
    x = np.arange(len(datasets))
    width = 0.35
    
    # R² comparison
    axes[0].bar(x - width/2, r2_model1, width, label=model1_name, color='steelblue', alpha=0.8)
    axes[0].bar(x + width/2, r2_model2, width, label=model2_name, color='coral', alpha=0.8)
    axes[0].set_xlabel('Dataset', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('R² Score', fontsize=11, fontweight='bold')
    axes[0].set_title(f'R² Comparison: {model1_name} vs {model2_name}', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # RMSE comparison
    axes[1].bar(x - width/2, rmse_model1, width, label=model1_name, color='steelblue', alpha=0.8)
    axes[1].bar(x + width/2, rmse_model2, width, label=model2_name, color='coral', alpha=0.8)
    axes[1].set_xlabel('Dataset', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('RMSE', fontsize=11, fontweight='bold')
    axes[1].set_title(f'RMSE Comparison: {model1_name} vs {model2_name} (Lower is Better)', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig
