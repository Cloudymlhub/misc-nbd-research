"""
Tobit Regression Model (Censored Regression)

Implements a censored normal regression suitable for continuous dependent
variables that are bounded at lower and/or upper limits.
Example use case: Loss Given Default (LGD) between 0 and 1.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import log_ndtr  # numerically stable log(CDF)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from numdifftools import Hessian


class TobitModel:
    """
    Tobit Regression Model (Censored Regression).

    Implements a censored normal regression suitable for continuous dependent
    variables that are bounded at lower and/or upper limits.
    Example use case: Loss Given Default (LGD) between 0 and 1.

    Uses maximum likelihood estimation (MLE) to fit parameters and derives
    standard errors from the inverse of the Hessian (observed information matrix).
    """

    def __init__(self, lower_bound=0, upper_bound=1):
        """
        Initialize the Tobit model.

        Parameters
        ----------
        lower_bound : float
            Lower censoring threshold.
        upper_bound : float
            Upper censoring threshold.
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
        self.std_errors_full = None
        self.hessian_matrix = None
        self.X_fit = None
        self.y_fit = None
        self.feature_names = None

    # ---------------------------------------------------------------------- #
    # Negative Log-Likelihood
    # ---------------------------------------------------------------------- #
    def _negative_log_likelihood(self, params, X, y):
        """
        Compute the negative log-likelihood of the Tobit model.

        Parameters
        ----------
        params : np.ndarray
            Parameter vector (beta coefficients + log(sigma)).
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target vector.

        Returns
        -------
        float
            Negative log-likelihood value (for minimization).

        Notes
        -----
        - The Tobit model assumes an underlying latent variable y* = Xβ + ε,
          where ε ~ N(0, σ²). We observe y = y* when within bounds, otherwise
          y = bound if censored.
        - log_ndtr is used instead of np.log(norm.cdf(z)) for numerical
          stability. For large |z|, norm.cdf(z) can underflow to 0, while
          log_ndtr(z) computes log(CDF) accurately even in the tails.
        - sigma is exponentiated to ensure positivity (σ > 0).
        """
        beta = params[:-1]
        sigma = np.exp(params[-1])  # enforce σ > 0

        y_pred = X @ beta

        # Identify censored and uncensored observations
        lower_censored = y <= self.lower_bound
        upper_censored = y >= self.upper_bound
        uncensored = ~(lower_censored | upper_censored)

        log_lik = 0.0

        # (1) Uncensored observations: standard normal PDF
        if uncensored.sum() > 0:
            residuals = y[uncensored] - y_pred[uncensored]
            log_lik += np.sum(stats.norm.logpdf(residuals, loc=0, scale=sigma))

        # (2) Lower-censored observations: log CDF for lower tail
        if lower_censored.sum() > 0:
            z_lower = (self.lower_bound - y_pred[lower_censored]) / sigma
            log_lik += np.sum(log_ndtr(z_lower))  # stable log Φ(z_lower)

        # (3) Upper-censored observations: log CDF for upper tail
        if upper_censored.sum() > 0:
            z_upper = (self.upper_bound - y_pred[upper_censored]) / sigma
            log_lik += np.sum(log_ndtr(-z_upper))  # log(1 - Φ(z_upper))

        # Return negative because optimizers minimize by default
        return -log_lik

    # ---------------------------------------------------------------------- #
    # Fit
    # ---------------------------------------------------------------------- #
    def fit(self, X, y, max_iter=1000):
        """
        Fit the Tobit model via maximum likelihood estimation.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Feature matrix (must include intercept if desired).
        y : pd.Series or np.ndarray
            Target variable.
        max_iter : int
            Maximum number of iterations for the optimizer.
        Returns
        -------
        TobitModel
            Fitted instance.
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        else:
            self.feature_names = [f"X{i}" for i in range(X.shape[1])]

        if isinstance(y, pd.Series):
            y = y.values

        self.n_obs = len(y)
        self.n_params = X.shape[1] + 1  # βs + log(σ)

        # Use OLS estimates as initial values for β
        beta_init = np.linalg.lstsq(X, y, rcond=None)[0]
        sigma_init = np.log(np.std(y - X @ beta_init))  # log scale
        params_init = np.append(beta_init, sigma_init)

        # Optimize log-likelihood using BFGS (quasi-Newton)
        result = minimize(
            self._negative_log_likelihood,
            params_init,
            args=(X, y),
            method="BFGS",
            options={"maxiter": max_iter},
        )

        self.params = result.x[:-1]
        self.sigma = np.exp(result.x[-1])
        self.convergence = result.success
        self.log_likelihood = -result.fun
        self.X_fit = X
        self.y_fit = y

        if not result.success:
            print("⚠️ Tobit optimization did not fully converge:", result.message)

        # Compute Hessian-based standard errors
        try:
            self._calculate_standard_errors(result.x, X, y)
        except Exception as e:
            print("⚠️ Failed to compute standard errors:", str(e))
            self.std_errors = None
            self.hessian_matrix = None

        return self

    # ---------------------------------------------------------------------- #
    # Standard Errors
    # ---------------------------------------------------------------------- #
    def _calculate_standard_errors(self, params_all, X, y):
        """
        Compute standard errors from the inverse of the Hessian matrix.

        Notes
        -----
        - The Hessian of the log-likelihood (second derivatives) approximates
          the curvature of the likelihood surface. A steeper curvature implies
          smaller standard errors (more certainty).
        - We use a symmetric pseudo-inverse to improve numerical stability in
          the case of near-singular Hessians.
        """
        hess_func = Hessian(lambda p: self._negative_log_likelihood(p, X, y))
        self.hessian_matrix = hess_func(params_all)

        # Symmetrize Hessian to correct small numerical asymmetries
        hess = (self.hessian_matrix + self.hessian_matrix.T) / 2
        cov_matrix = np.linalg.pinv(hess)  # pseudo-inverse for stability

        self.std_errors_full = np.sqrt(np.diag(cov_matrix))  # includes σ
        self.std_errors = self.std_errors_full[:-1]  # β only

    # ---------------------------------------------------------------------- #
    # Predict
    # ---------------------------------------------------------------------- #
    def predict(self, X):
        """
        Generate fitted values clipped to the censoring bounds.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        y_pred = X @ self.params
        return np.clip(y_pred, self.lower_bound, self.upper_bound)

    # ---------------------------------------------------------------------- #
    # Summary and Metrics
    # ---------------------------------------------------------------------- #
    def summary(self, include_pvalues=True):
        """
        Create a coefficient summary similar to statsmodels.

        Parameters
        ----------
        include_pvalues : bool
            Whether to calculate p-values.

        Returns
        -------
        pd.DataFrame
            Coefficients, std errors, z-stats, p-values, significance stars.
        """
        rows = []
        for i, (name, coef) in enumerate(zip(self.feature_names, self.params)):
            row = {"variable": name, "coefficient": coef, "abs_coefficient": abs(coef)}

            if self.std_errors is not None and include_pvalues:
                se = self.std_errors[i]
                z = coef / se if se > 0 else np.nan

                # In MLE, coefficients are asymptotically normal
                # => use normal CDF (z-statistic), not Student t
                p_val = 2 * (1 - stats.norm.cdf(abs(z)))

                row.update(
                    {
                        "std_error": se,
                        "z_value": z,
                        "p_value": p_val,
                        "significant": (
                            "***"
                            if p_val < 0.001
                            else "**"
                            if p_val < 0.01
                            else "*"
                            if p_val < 0.05
                            else ""
                        ),
                    }
                )
            rows.append(row)

        df = pd.DataFrame(rows)
        df.attrs.update(
            {
                "aic": 2 * self.n_params - 2 * self.log_likelihood,
                "bic": np.log(self.n_obs) * self.n_params - 2 * self.log_likelihood,
                "log_likelihood": self.log_likelihood,
                "sigma": self.sigma,
                "n_obs": self.n_obs,
            }
        )
        return df

    def get_metrics(self, X, y):
        """
        Compute regression-style metrics for predictions.
        Returns a dict for programmatic access.
        """
        if isinstance(y, pd.Series):
            y = y.values
        y_pred = self.predict(X)
        metrics = {
            "R2": r2_score(y, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y, y_pred)),
            "MAE": mean_absolute_error(y, y_pred),
            "AIC": 2 * self.n_params - 2 * self.log_likelihood,
            "BIC": np.log(self.n_obs) * self.n_params - 2 * self.log_likelihood,
            "LogLik": self.log_likelihood,
            "Sigma": self.sigma,
        }
        return metrics

    def print_metrics_report(self, X, y):
        """
        Print metrics in a clean, sklearn-style report.
        """
        m = self.get_metrics(X, y)
        print(f"""================= Tobit Model Metrics =================
                Observations:     {self.n_obs}
                R²:               {m['R2']:.4f}
                RMSE:             {m['RMSE']:.4f}
                MAE:              {m['MAE']:.4f}
                AIC:              {m['AIC']:.2f}
                BIC:              {m['BIC']:.2f}
                Log-Likelihood:   {m['LogLik']:.2f}
                Sigma:            {m['Sigma']:.4f}
                =========================================================
                """
            )
