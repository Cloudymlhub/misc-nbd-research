# Statistical Diagnostics Enhancement - Summary

## ✅ What Has Been Added

### 1. **P-values for Model Coefficients** ✅

**Implementation:**
- Added `numdifftools` library for Hessian matrix calculation
- Enhanced `TobitModel.summary()` method with `include_pvalues` parameter
- Calculates standard errors from inverse Hessian (Fisher Information)
- Computes t-statistics and two-tailed p-values
- Adds significance indicators: `***` (p<0.001), `**` (p<0.01), `*` (p<0.05)

**Output columns:**
- `variable`: Feature name
- `coefficient`: Coefficient value
- `std_error`: Standard error
- `t_statistic`: t-statistic
- `p_value`: Two-tailed p-value
- `significant`: Significance code
- `abs_coefficient`: Absolute coefficient value

**Usage in notebook:**
```python
model_summary = tobit_model.summary(include_pvalues=True)
```

---

### 2. **Log-Likelihood** ✅

**Already implemented:**
- Stored in `TobitModel.log_likelihood` attribute
- Displayed in model summary and metrics
- Used for AIC/BIC calculation

**Available in:**
- `model_summary.attrs['log_likelihood']`
- `tobit_model.log_likelihood`

---

### 3. **AIC/BIC** ✅

**Already implemented:**
- Calculated in both `summary()` and `get_metrics()` methods
- Based on log-likelihood with appropriate penalties

**Formulas:**
- AIC = 2k - 2ln(L)
- BIC = ln(n)k - 2ln(L)

Where k = number of parameters, L = likelihood, n = observations

**Available in:**
- `model_summary.attrs['aic']` and `model_summary.attrs['bic']`
- `metrics_dict['AIC']` and `metrics_dict['BIC']`

---

### 4. **Coefficient Sign Checks** ✅

**New functions added:**
- `check_coefficient_signs(model_summary, expected_signs)`: Verifies signs match expectations
- `create_expected_signs_template(feature_names)`: Creates template for sign expectations

**Parameters:**
- `expected_signs`: Dictionary mapping variables to +1 (positive), -1 (negative), or 0 (no expectation)

**Output:**
- Comparison table with actual vs expected signs
- Pass/Fail status for each coefficient
- Warning summary for unexpected signs

**Usage in notebook:**
```python
expected_signs = {
    'collateral_value': -1,     # Higher collateral → lower LGD
    'collateral_secured': -1,   # Secured → lower LGD
    'recovery_initiated': -1,   # Recovery → lower LGD
}
sign_check = check_coefficient_signs(model_summary, expected_signs)
```

---

### 5. **Confusion Matrix** ❌ NOT APPLICABLE

**Reason:** LGD modeling is a **regression problem** (predicting continuous values 0-1), not a classification problem.

**Alternative metrics already provided:**
- R² (coefficient of determination)
- RMSE (root mean squared error)
- MAE (mean absolute error)
- Residual plots
- Actual vs Predicted scatter plots

**Note:** If binary classification is needed (e.g., "High LGD" vs "Low LGD"), we can add:
- Threshold-based classification
- Confusion matrix
- Precision/Recall/F1-score
- ROC curve

---

## 📝 Updated Files

### 1. **modeling.py**
```python
# Added imports
from numdifftools import Hessian

# Enhanced TobitModel class
- Added attributes: std_errors, hessian_matrix, X_fit, y_fit
- New method: _calculate_standard_errors()
- Enhanced summary(): Now includes p-values, t-statistics, significance
- New functions:
  * check_coefficient_signs()
  * create_expected_signs_template()
```

### 2. **requirements.txt**
```
# Added
numdifftools>=0.9.39
```

### 3. **LGD_Stage3_Modeling.ipynb**
- Updated imports to include new functions
- Enhanced model summary cell to display p-values and significance
- Added coefficient sign verification section (2 new cells)

---

## 📊 Sample Output

### Model Summary with P-values
```
variable              coefficient  std_error  t_statistic  p_value  significant
intercept                  0.4523     0.0321       14.089   <0.001  ***
collateral_value          -0.0012     0.0003       -4.123    0.001  **
collateral_secured        -0.0876     0.0234       -3.744    0.002  **
recovery_initiated        -0.0543     0.0198       -2.742    0.012  *
exposure_amount            0.0001     0.0001        1.234    0.234
```

### Coefficient Sign Check
```
variable            coefficient  actual_sign  expected_sign  status
collateral_value        -0.0012            -              -  ✓ Pass
collateral_secured      -0.0876            -              -  ✓ Pass
recovery_initiated      -0.0543            -              -  ✓ Pass
exposure_amount          0.0001            +              0  ✓ No expectation
```

---

## 🎯 Summary

### What You Have Now:
✅ **P-values** - Full hypothesis testing for coefficients  
✅ **Log-likelihood** - Model fit measure  
✅ **AIC/BIC** - Model selection criteria  
✅ **Coefficient signs** - Business logic validation  
✅ **Standard errors** - Coefficient precision  
✅ **T-statistics** - Test statistics  
✅ **Significance codes** - Quick visual indicators  

### What's Not Applicable:
❌ **Confusion matrix** - Use R²/RMSE/MAE for regression instead

### Statistical Tests Available:
- **EDA**: Spearman correlation (p-values), Chi-square tests (p-values)
- **Model**: T-tests for coefficients (p-values), overall model fit (log-likelihood)
- **Validation**: PSI with RAG thresholds, VIF for multicollinearity

---

## 🚀 How to Use

1. **Install new dependency:**
   ```bash
   pip install numdifftools
   ```

2. **Run the notebook** - All enhancements are automatic

3. **Define expected signs** (in notebook):
   ```python
   expected_signs = {
       'your_variable': -1,  # or +1, or 0
   }
   ```

4. **Review outputs:**
   - Check p-values for coefficient significance
   - Verify signs match business expectations
   - Examine AIC/BIC for model comparison

---

## 📌 Notes

- **Hessian calculation** may take a few extra seconds during model fitting
- If Hessian fails (numerical issues), p-values won't be computed but model still works
- **Sign checks** are optional - set to 0 if you have no expectation for a variable
- All enhancements maintain backward compatibility
