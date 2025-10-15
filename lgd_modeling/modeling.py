"""
Modeling Module - Tobit Regression and Diagnostics
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from numdifftools import Hessian


class TobitModel:
    """
    Tobit Regression Model (Censored Regression).
    
    Suitable for continuous dependent variables censored at lower and/or upper bounds.
    """
    
    def __init__(self, lower_bound=0, upper_bound=1):
        """
        Initialize Tobit model.
        
        Parameters
        ----------
        lower_bound : float
            Lower censoring bound
        upper_bound : float
            Upper censoring bound
        """
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.params = None
        self.sigma = None
        self.convergence = None
        self.log_likelihood = None
        self.n_obs = None
        self.n_params = None
        self.std_errors = None
        self.hessian_matrix = None
        self.X_fit = None
        self.y_fit = None
        
    def _negative_log_likelihood(self, params, X, y):
        """Calculate negative log-likelihood for optimization."""
        beta = params[:-1]
        sigma = np.exp(params[-1])  # Ensure sigma > 0
        
        # Linear prediction
        y_pred = X @ beta
        
        # Identify censored observations
        lower_censored = y <= self.lower_bound
        upper_censored = y >= self.upper_bound
        uncensored = ~(lower_censored | upper_censored)
        
        log_lik = 0
        
        # Uncensored observations (normal density)
        if uncensored.sum() > 0:
            residuals = y[uncensored] - y_pred[uncensored]
            log_lik += np.sum(stats.norm.logpdf(residuals, loc=0, scale=sigma))
        
        # Lower censored observations
        if lower_censored.sum() > 0:
            z_lower = (self.lower_bound - y_pred[lower_censored]) / sigma
            log_lik += np.sum(stats.norm.logcdf(z_lower))
        
        # Upper censored observations
        if upper_censored.sum() > 0:
            z_upper = (self.upper_bound - y_pred[upper_censored]) / sigma
            log_lik += np.sum(stats.norm.logcdf(-z_upper))
        
        return -log_lik
    
    def fit(self, X, y):
        """
        Fit Tobit model.
        
        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Feature matrix (with intercept if needed)
        y : pd.Series or np.ndarray
            Target variable
        """
        # Convert to numpy
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        else:
            self.feature_names = [f'X{i}' for i in range(X.shape[1])]
        
        if isinstance(y, pd.Series):
            y = y.values
        
        self.n_obs = len(y)
        self.n_params = X.shape[1] + 1  # betas + sigma
        
        # Initial parameter values
        # Use OLS estimates as starting point
        beta_init = np.linalg.lstsq(X, y, rcond=None)[0]
        sigma_init = np.log(np.std(y - X @ beta_init))
        params_init = np.append(beta_init, sigma_init)
        
        # Optimize
        result = minimize(
            self._negative_log_likelihood,
            params_init,
            args=(X, y),
            method='BFGS',
            options={'maxiter': 1000}
        )
        
        self.params = result.x[:-1]
        self.sigma = np.exp(result.x[-1])
        self.convergence = result.success
        self.log_likelihood = -result.fun
        
        # Store data for diagnostics
        self.X_fit = X
        self.y_fit = y
        
        # Calculate Hessian and standard errors
        try:
            self._calculate_standard_errors(result.x, X, y)
        except:
            # If Hessian calculation fails, set to None
            self.std_errors = None
            self.hessian_matrix = None
        
        return self
    
    def _calculate_standard_errors(self, params_all, X, y):
        """Calculate standard errors using the Hessian matrix."""
        # Compute Hessian
        hess_func = Hessian(lambda p: self._negative_log_likelihood(p, X, y))
        self.hessian_matrix = hess_func(params_all)
        
        # Standard errors from inverse Hessian (Fisher Information)
        try:
            cov_matrix = np.linalg.inv(self.hessian_matrix)
            # Standard errors are sqrt of diagonal elements
            std_errors_all = np.sqrt(np.diag(cov_matrix))
            # Exclude sigma (last parameter)
            self.std_errors = std_errors_all[:-1]
        except:
            self.std_errors = None
    
    def predict(self, X):
        """
        Predict using Tobit model.
        
        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Feature matrix
            
        Returns
        -------
        np.ndarray
            Predictions clipped to bounds
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        y_pred = X @ self.params
        return np.clip(y_pred, self.lower_bound, self.upper_bound)
    
    def summary(self, include_pvalues=True):
        """
        Generate model summary statistics.
        
        Parameters
        ----------
        include_pvalues : bool
            Whether to calculate p-values (requires standard errors)
        
        Returns
        -------
        pd.DataFrame
            Summary with coefficients, std errors, p-values, significance
        """
        summary_data = []
        
        for i, (name, coef) in enumerate(zip(self.feature_names, self.params)):
            row = {
                'variable': name,
                'coefficient': coef,
                'abs_coefficient': abs(coef)
            }
            
            # Add standard errors and p-values if available
            if self.std_errors is not None and include_pvalues:
                std_err = self.std_errors[i]
                t_stat = coef / std_err if std_err > 0 else np.nan
                # Two-tailed test
                p_value = 2 * (1 - stats.t.cdf(abs(t_stat), self.n_obs - self.n_params))
                
                row['std_error'] = std_err
                row['t_statistic'] = t_stat
                row['p_value'] = p_value
                row['significant'] = '***' if p_value < 0.001 else ('**' if p_value < 0.01 else ('*' if p_value < 0.05 else ''))
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Add model statistics
        aic = 2 * self.n_params - 2 * self.log_likelihood
        bic = np.log(self.n_obs) * self.n_params - 2 * self.log_likelihood
        
        summary_df.attrs['aic'] = aic
        summary_df.attrs['bic'] = bic
        summary_df.attrs['log_likelihood'] = self.log_likelihood
        summary_df.attrs['sigma'] = self.sigma
        summary_df.attrs['n_obs'] = self.n_obs
        
        return summary_df
    
    def get_metrics(self, X, y):
        """
        Calculate performance metrics.
        
        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Feature matrix
        y : pd.Series or np.ndarray
            True target values
            
        Returns
        -------
        dict
            Dictionary with R², RMSE, MAE
        """
        y_pred = self.predict(X)
        
        if isinstance(y, pd.Series):
            y = y.values
        
        return {
            'R2': r2_score(y, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y, y_pred)),
            'MAE': mean_absolute_error(y, y_pred),
            'AIC': 2 * self.n_params - 2 * self.log_likelihood,
            'BIC': np.log(self.n_obs) * self.n_params - 2 * self.log_likelihood
        }


def prepare_features(df, target_col, categorical_cols=None):
    """
    Prepare feature matrix with one-hot encoding and intercept.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    target_col : str
        Target column name
    categorical_cols : list, optional
        Categorical columns to encode
        
    Returns
    -------
    tuple
        (X, y, feature_names) where X includes intercept
    """
    df_copy = df.copy()
    
    # Separate target
    y = df_copy[target_col]
    X = df_copy.drop(columns=[target_col])
    
    # One-hot encode categorical variables
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Add intercept
    X.insert(0, 'intercept', 1)
    
    return X, y, X.columns.tolist()


def calculate_model_vif(X):
    """
    Calculate VIF for model features.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (without intercept)
        
    Returns
    -------
    pd.DataFrame
        VIF values
    """
    # Remove intercept if present
    X_no_int = X.loc[:, X.columns != 'intercept']
    
    vif_data = []
    for i in range(len(X_no_int.columns)):
        vif = variance_inflation_factor(X_no_int.values, i)
        vif_data.append({
            'variable': X_no_int.columns[i],
            'VIF': vif
        })
    
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)


def check_coefficient_signs(model_summary, expected_signs):
    """
    Verify that coefficient signs match business expectations.
    
    Parameters
    ----------
    model_summary : pd.DataFrame
        Model summary from TobitModel.summary()
    expected_signs : dict
        Dictionary mapping variable names to expected signs (+1, -1, or 0 for no expectation)
        Example: {'exposure_amount': 1, 'collateral_value': -1, 'collateral_secured': -1}
        
    Returns
    -------
    pd.DataFrame
        Comparison of actual vs expected signs with pass/fail status
    """
    results = []
    
    for _, row in model_summary.iterrows():
        variable = row['variable']
        coefficient = row['coefficient']
        actual_sign = '+' if coefficient > 0 else ('-' if coefficient < 0 else '0')
        
        if variable in expected_signs:
            expected = expected_signs[variable]
            expected_sign = '+' if expected > 0 else ('-' if expected < 0 else '0')
            
            # Check if signs match
            if expected == 0:
                status = '✓ No expectation'
            elif (expected > 0 and coefficient > 0) or (expected < 0 and coefficient < 0):
                status = '✓ Pass'
            else:
                status = '✗ FAIL'
            
            results.append({
                'variable': variable,
                'coefficient': coefficient,
                'actual_sign': actual_sign,
                'expected_sign': expected_sign,
                'status': status
            })
    
    return pd.DataFrame(results)


def create_expected_signs_template(feature_names):
    """
    Create a template dictionary for expected coefficient signs.
    
    Parameters
    ----------
    feature_names : list
        List of feature names from the model
        
    Returns
    -------
    dict
        Template dictionary with all features set to 0 (no expectation)
    """
    return {name: 0 for name in feature_names if name != 'intercept'}

