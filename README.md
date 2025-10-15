# LGD Modeling - Stage 3 Loss Given Default Framework

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Poetry](https://img.shields.io/badge/poetry-managed-blue)](https://python-poetry.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive Python framework for **Stage 3 Loss Given Default (LGD)** modeling using Tobit regression, with complete data generation, sampling, EDA, and validation utilities.

## Features

### 🎯 Core Capabilities
- **Tobit Regression**: Censored regression for LGD modeling with bounds [0, 1]
- **Complete Statistical Inference**: P-values, standard errors, t-statistics, AIC/BIC
- **Flexible Sampling**: Time-based or categorical stratified sampling
- **Representativeness Analysis**: PSI/PAI with RAG indicators
- **Comprehensive EDA**: Univariate, bivariate, and multivariate analysis
- **Model Validation**: Train/Test/OOT validation with sensitivity analysis
- **Coefficient Verification**: Business logic validation for coefficient signs

### 📊 Statistical Features
- Full hypothesis testing (p-values, t-tests)
- Variance Inflation Factor (VIF) for multicollinearity
- Population Stability Index (PSI) with thresholds
- Chi-square tests for categorical associations
- Spearman/Pearson correlations
- Residual diagnostics and Q-Q plots

## Installation

### Using Poetry (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/lgd-modeling.git
cd lgd-modeling

# Install with Poetry
poetry install

# Activate the virtual environment
poetry shell
```

### Using pip

```bash
pip install lgd-modeling
```

Or install from source:

```bash
git clone https://github.com/yourusername/lgd-modeling.git
cd lgd-modeling
pip install -e .
```

## Quick Start

### Basic Usage

```python
from lgd_modeling import generate_lgd_data, TobitModel, prepare_features

# Generate synthetic LGD data
df = generate_lgd_data(n_rows=5000, lgd_mean=0.45, random_state=42)

# Prepare features
X, y, feature_names = prepare_features(
    df, 
    target_col='lgd',
    categorical_cols=['region', 'product_type']
)

# Fit Tobit model
model = TobitModel(lower_bound=0, upper_bound=1)
model.fit(X, y)

# Get model summary with p-values
summary = model.summary(include_pvalues=True)
print(summary)

# Make predictions
predictions = model.predict(X)

# Get performance metrics
metrics = model.get_metrics(X, y)
print(f"R²: {metrics['R2']:.4f}, RMSE: {metrics['RMSE']:.4f}")
```

### Using the Jupyter Notebook

```bash
# Launch Jupyter
poetry run jupyter notebook notebooks/LGD_Stage3_Modeling.ipynb
```

The notebook provides a complete walkthrough of:
1. Data generation
2. Sampling strategies
3. Representativeness analysis (PSI/PAI)
4. Exploratory data analysis
5. Tobit model building
6. Validation and sensitivity analysis

## Project Structure

```
lgd-modeling/
├── lgd_modeling/           # Main package
│   ├── __init__.py
│   ├── data_generator.py   # Synthetic data generation
│   ├── sampling_utils.py   # Sampling and splitting
│   ├── representativeness.py  # PSI/PAI analysis
│   ├── eda_utils.py        # EDA utilities
│   ├── modeling.py         # Tobit regression
│   └── visualization.py    # Plotting functions
├── notebooks/              # Jupyter notebooks
│   └── LGD_Stage3_Modeling.ipynb
├── tests/                  # Unit tests
│   ├── test_data_generator.py
│   └── test_modeling.py
├── docs/                   # Documentation
│   ├── Phase 0.md
│   └── STATISTICAL_DIAGNOSTICS.md
├── pyproject.toml          # Poetry configuration
├── README.md
└── LICENSE
```

## Development

### Setting Up Development Environment

```bash
# Install all dependencies including dev tools
poetry install

# Run tests
poetry run pytest

# Run tests with coverage
poetry run pytest --cov=lgd_modeling --cov-report=html

# Format code with black
poetry run black lgd_modeling tests

# Sort imports
poetry run isort lgd_modeling tests

# Type checking
poetry run mypy lgd_modeling

# Run all quality checks
make test
make format
make lint
```

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run specific test file
poetry run pytest tests/test_modeling.py

# Run with verbose output
poetry run pytest -v

# Run with coverage report
poetry run pytest --cov=lgd_modeling --cov-report=term-missing
```

## API Reference

## Module Documentation

### `data_generator.py`
- `generate_lgd_data()`: Generate synthetic LGD dataset
- `add_time_dimension()`: Add date column for time-based sampling

### `sampling_utils.py`
- `flexible_sample()`: Perform time-based or categorical sampling
- `get_sample_summary()`: Generate sample statistics

### `representativeness.py`
- `psi_analysis()`: Calculate PSI for multiple variables
- `calculate_pai()`: Population Attribute Index for categorical variables
- `get_rag_status()`: Convert PSI to RAG status

### `eda_utils.py`
- `univariate_summary()`: Descriptive statistics
- `correlation_with_target()`: Spearman/Pearson correlations
- `calculate_vif()`: Variance Inflation Factor
- `crosstab_analysis()`: Categorical cross-tabulation with chi-square
- `binary_association()`: Binary variable association metrics
- `target_rate_by_category()`: Mean target by category

### `modeling.py`
- `TobitModel`: Censored regression class for LGD modeling
  - `.fit()`: Train the model
  - `.predict()`: Generate predictions
  - `.summary()`: Model coefficients and statistics
  - `.get_metrics()`: R², RMSE, MAE, AIC, BIC
- `prepare_features()`: Prepare feature matrix with encoding
- `calculate_model_vif()`: VIF for model features

### `visualization.py`
- `plot_distribution()`: Histogram with KDE
- `plot_correlation_heatmap()`: Correlation matrix heatmap
- `plot_scatter_with_regression()`: Scatter plot with trend line
- `plot_boxplot_by_category()`: Box plots by category
- `plot_residuals()`: Residual and Q-Q plots
- `plot_sensitivity_tornado()`: Tornado chart for sensitivity
- `plot_coefficient_importance()`: Coefficient bar chart
- `plot_actual_vs_predicted()`: Actual vs predicted scatter

## LGD Model Selection Guide

| Situation                                                                | Recommended Model        |
| ------------------------------------------------------------------------ | ------------------------ |
| LGD has almost no exact 0s or 1s, most values are continuous between 0–1 | OLS or Beta regression   |
| Many defaults fully recovered (0) or fully lost (1)                      | Tobit regression         |
| You want bounded predictions (strictly 0–1)                              | Beta regression or Tobit |
| You want interpretability aligned with latent loss severity              | Tobit                    |

This project uses **Tobit regression** assuming presence of censored observations.

## Output

The notebook generates:
- Descriptive statistics and data quality metrics
- PSI/PAI analysis tables with RAG indicators
- Correlation matrices and VIF analysis
- Tobit regression coefficients and diagnostics
- Performance metrics (R², RMSE, MAE) for Train/Test/OOT
- Diagnostic plots (residuals, Q-Q, actual vs predicted)
- Sensitivity analysis with tornado chart
- Comprehensive summary report

## Best Practices

1. **Parameterization**: Adjust CONFIG parameters rather than hardcoding values
2. **Modularity**: Keep functions in separate files for reusability
3. **Documentation**: Use markdown cells to explain analysis steps
4. **Validation**: Always check PSI and model performance on hold-out sets
5. **Reproducibility**: Set random seeds for consistent results

## Next Steps

### For Real Data
1. Replace `generate_lgd_data()` with your data loading function
2. Adjust feature names and types in the configuration
3. Validate data quality and distributions
4. Review and adjust PSI thresholds for your context
5. Add business logic validation for coefficient signs

### Model Enhancements
- Add interaction terms between key features
- Implement cross-validation for hyperparameter tuning
- Compare with alternative models (Beta regression, two-stage)
- Add economic scenario analysis
- Implement backtesting framework

## References

- Tobit Regression: Tobin, J. (1958). "Estimation of Relationships for Limited Dependent Variables"
- PSI Methodology: Credit risk model validation standards
- LGD Modeling: Basel II/III framework guidelines

## License

This project is provided for educational and demonstration purposes.

## Contact

For questions or suggestions, please refer to the Phase 0.md specification document.
