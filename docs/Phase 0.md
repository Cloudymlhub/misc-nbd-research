### Phase 0 – LGD Modeling Example (Stage 3)

#### Objective

Develop a demonstration notebook with dummy data for Stage 3 LGD modeling to align with risk professionals.

#### Dataset Structure

* **6 columns total:**
  * 2 numeric continuous features (e.g., `exposure_amount`, `collateral_value`)
  * 2 categorical features (e.g., `region`, `product_type`)
  * **2 binary features** (e.g., `collateral_secured_flag`, `recovery_initiated_flag`)
  * 1 LGD Stage 3 target column (continuous, censored at [0, 1])

* **Data Parameters:**
  * Rows: 5,000 (configurable)
  * LGD target mean: 40-50%
  * LGD distribution: Beta or truncated normal (censored at 0 and 1)

This setup allows analysis of interactions such as **binary × binary**, **categorical × categorical**, and **numeric × categorical** relationships.

#### LGD Target Notes

The target variable represents Loss Given Default for Stage 3 (defaulted) exposures:

| Situation                                                                | Recommended Model        |
| ------------------------------------------------------------------------ | ------------------------ |
| LGD has almost no exact 0s or 1s, most values are continuous between 0–1 | OLS or Beta regression   |
| Many defaults fully recovered (0) or fully lost (1)                      | Tobit regression         |
| You want bounded predictions (strictly 0–1)                              | Beta regression or Tobit |
| You want interpretability aligned with latent loss severity              | Tobit                    |

**For this notebook:** We focus on **Tobit regression** assuming presence of censored observations.

#### Transformations

1. **Data Sampling**
   * Modular sampling function with `is_date` parameter
   * Support for time-based OR categorical stratified sampling
   * Configurable train/test/OOT splits

2. **Data Representativeness Analysis**
   * PSI (Population Stability Index) with RAG thresholds:
     * 🟢 Green: PSI < 0.1
     * 🟡 Amber: 0.1 ≤ PSI < 0.25
     * 🔴 Red: PSI ≥ 0.25
   * PAI (Population Attribute Index) analysis

3. **Univariate & Bivariate Analysis**
   * *Univariate:* Descriptive statistics, distributions, correlation with target
   * *Bivariate:* Scatter plots, box plots, correlation matrices, VIF analysis
   * Cross-tabulations for categorical × categorical and binary × binary

4. **Tobit Regression Modeling**
   * Fit censored regression model (bounds: 0, 1)
   * Compute: AIC, BIC, p-values, log-likelihood, VIF
   * Metrics: **R², RMSE, MAE** (appropriate for continuous LGD)
   * Coefficient sign verification

5. **Model Testing & Sensitivity**
   * Train/test and out-of-time validation
   * Performance metrics: R², RMSE, MAE on test sets
   * Sensitivity analysis: tornado charts for driver impact
   * Residual analysis and diagnostic plots

#### Implementation Architecture

* **Modular Design:** Separate Python scripts for reusable functions
  * `data_generator.py` - Synthetic data generation
  * `sampling_utils.py` - Sampling and splitting functions
  * `representativeness.py` - PSI/PAI calculations
  * `eda_utils.py` - Univariate and bivariate analysis functions
  * `modeling.py` - Tobit regression and diagnostics
  * `visualization.py` - All plotting functions
* **Clean Notebook:** Focused on execution flow and results, minimal complex code
* **Parameterization:** Key parameters configurable at the top of notebook

#### Phase 0 Data Flow Diagram

```mermaid
graph TD
    A[Dummy LGD Data (6 Columns)] --> B[Transformation 1: Sampling]
    B --> C[Transformation 2: PSI/PAI Analysis]
    C --> D[Transformation 3: Univariate & Bivariate]
    D --> E[Transformation 4: Regression Models]
    E --> F[Transformation 5: Testing & Sensitivity]
    F --> G[Reports & Validation Output]

    style A fill:#f4f4f4,stroke:#333,stroke-width:1px
    style B fill:#cfe2f3,stroke:#333,stroke-width:1px
    style C fill:#d9ead3,stroke:#333,stroke-width:1px
    style D fill:#fff2cc,stroke:#333,stroke-width:1px
    style E fill:#fce5cd,stroke:#333,stroke-width:1px
    style F fill:#e2d9f3,stroke:#333,stroke-width:1px
    style G fill:#f6d6d6,stroke:#333,stroke-width:1px
```
