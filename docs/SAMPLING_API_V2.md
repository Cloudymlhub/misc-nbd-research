# Sampling API Refactor v2: Separate Time-Based and Categorical Functions

## Overview

This refactor replaces the unified `sample()` function with two separate, purpose-built functions:
- **`time_based_split()`**: Date-based splitting using explicit date boundaries
- **`categorical_split()`**: Ratio-based splitting with optional stratification

## Motivation

The previous unified `sample()` function tried to do too much:
- Mixed two different paradigms (dates vs ratios)
- Had confusing parameters (`is_date` flag, conditional `sample_column`)
- Made it unclear which parameters applied to which mode

**New approach:**
- ✅ Two focused functions with clear purposes
- ✅ Each function has only relevant parameters
- ✅ More intuitive: dates for time-based, ratios for categorical
- ✅ Easier to understand and use

## API Reference

### 1. `time_based_split()` - Date-Based Splitting

```python
def time_based_split(
    df: pd.DataFrame,
    date_column: str,
    split_dates: List[str],
    split_names: Optional[List[str]] = None
) -> Dict[str, pd.DataFrame]
```

**Use when:** You need chronological splits for temporal validation

**Parameters:**
- `df`: Input DataFrame
- `date_column`: Name of the date column
- `split_dates`: List of date strings defining boundaries
  - 1 date → 2 splits (e.g., `['2023-12-31']` → train/test)
  - 2 dates → 3 splits (e.g., `['2023-12-31', '2024-06-30']` → train/test/oot)
  - N dates → N+1 splits
- `split_names`: Optional custom names (default: `['train', 'test']` or `['train', 'test', 'oot']`)

**Examples:**

```python
# Binary split: train (≤2023-12-31), test (>2023-12-31)
splits = time_based_split(df, 'date', ['2023-12-31'])
# Returns: {'train': df1, 'test': df2}

# Three-way split
splits = time_based_split(df, 'date', ['2023-12-31', '2024-06-30'])
# Returns: {'train': df1 (≤2023-12-31), 
#           'test': df2 (2024-01-01 to 2024-06-30), 
#           'oot': df3 (>2024-06-30)}

# Custom names
splits = time_based_split(
    df, 
    'date', 
    ['2023-12-31'], 
    split_names=['development', 'validation']
)
```

### 2. `categorical_split()` - Ratio-Based Splitting

```python
def categorical_split(
    df: pd.DataFrame,
    ratios: List[float],
    stratify_column: Optional[str] = None,
    split_names: Optional[List[str]] = None,
    random_state: int = 42
) -> Dict[str, pd.DataFrame]
```

**Use when:** You need random or stratified splits with specific proportions

**Parameters:**
- `df`: Input DataFrame
- `ratios`: List of proportions (must sum to 1.0)
  - 2 ratios: binary split (e.g., `[0.8, 0.2]`)
  - 3 ratios: three-way split (e.g., `[0.6, 0.2, 0.2]`)
  - 4+ ratios: N-way split
- `stratify_column`: Optional column to stratify by (ensures balanced splits)
- `split_names`: Optional custom names
- `random_state`: Seed for reproducibility

**Examples:**

```python
# Binary stratified split
splits = categorical_split(
    df, 
    ratios=[0.8, 0.2], 
    stratify_column='region'
)
# Returns: {'train': df1 (80%), 'test': df2 (20%)}

# Three-way stratified split
splits = categorical_split(
    df, 
    ratios=[0.6, 0.2, 0.2], 
    stratify_column='product_type'
)
# Returns: {'train': df1 (60%), 'test': df2 (20%), 'oot': df3 (20%)}

# Random split (no stratification)
splits = categorical_split(df, ratios=[0.7, 0.3])

# Custom split for cross-validation
splits = categorical_split(
    df, 
    ratios=[0.5, 0.25, 0.25],
    split_names=['train', 'val', 'test'],
    stratify_column='target_class'
)
```

### 3. `get_sample_summary()` - Summary Statistics

```python
def get_sample_summary(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame
```

Returns a summary table with split names, sizes, and proportions. Works with both functions.

```python
splits = time_based_split(df, 'date', ['2023-12-31'])
summary = get_sample_summary(splits)
print(summary)
# Split       N  Proportion
# Train    3000        60.0%
# Test     2000        40.0%
```

## Migration Guide

### Before (Old API):

```python
# Time-based with ratios (implicit dates)
splits = sample(
    df,
    ratios=[0.6, 0.2, 0.2],
    sample_column='date',
    is_date=True
)

# Categorical stratified
splits = sample(
    df,
    ratios=[0.8, 0.2],
    sample_column='region',
    is_date=False,
    random_state=42
)

# Random split
splits = sample(
    df,
    ratios=[0.7, 0.3],
    sample_column=None,
    is_date=False
)
```

### After (New API):

```python
# Time-based with explicit dates
splits = time_based_split(
    df,
    date_column='date',
    split_dates=['2023-12-31', '2024-06-30']
)

# Categorical stratified
splits = categorical_split(
    df,
    ratios=[0.8, 0.2],
    stratify_column='region',
    random_state=42
)

# Random split
splits = categorical_split(
    df,
    ratios=[0.7, 0.3]
)
```

## Key Improvements

### 1. **Clearer Intent**
- ✅ Function name tells you exactly what it does
- ✅ No need to remember boolean flags
- ✅ Parameters are self-explanatory

### 2. **Better for Time-Based Splits**
- ✅ **Old:** Ratios on sorted data (implicit, hard to control exact dates)
- ✅ **New:** Explicit date boundaries (full control, transparent)
- ✅ Example: Instead of "first 60% of dates", say "everything ≤2023-12-31"

### 3. **Simpler API Surface**
- ✅ Each function has fewer parameters
- ✅ No conditional logic based on flags
- ✅ Easier to document and test

### 4. **Type Safety**
- ✅ `split_dates: List[str]` vs `ratios: List[float]` - can't mix them up
- ✅ IDE autocomplete shows only relevant parameters

## Validation

Both functions validate inputs:

```python
# Categorical: ratios must sum to 1.0
categorical_split(df, ratios=[0.7, 0.2])  # ✗ ValueError: sum=0.9

# Categorical: at least 2 splits
categorical_split(df, ratios=[1.0])  # ✗ ValueError: need 2+

# Time-based: split_names must match number of splits
time_based_split(df, 'date', ['2023-12-31'], 
                 split_names=['a', 'b', 'c'])  # ✗ ValueError: 2 splits, 3 names
```

## Use Cases

### Use Case 1: Temporal Validation (Time-Based)

```python
# Financial model: train on 2020-2022, validate on 2023, test on 2024
splits = time_based_split(
    df_financial,
    date_column='transaction_date',
    split_dates=['2022-12-31', '2023-12-31']
)

train = splits['train']    # 2020-2022
test = splits['test']      # 2023
oot = splits['oot']        # 2024
```

### Use Case 2: Stratified Sampling (Categorical)

```python
# Credit risk model: balanced splits across risk grades
splits = categorical_split(
    df_credit,
    ratios=[0.7, 0.15, 0.15],
    stratify_column='risk_grade',
    split_names=['train', 'val', 'test']
)
```

### Use Case 3: Cross-Validation Folds (Categorical)

```python
# 4-fold CV: 25% per fold
splits = categorical_split(
    df,
    ratios=[0.25, 0.25, 0.25, 0.25],
    split_names=['fold_1', 'fold_2', 'fold_3', 'fold_4'],
    stratify_column='target'
)
```

## Testing Results

All tests passed ✓:

```
TEST 1: Time-based split with 2 dates (3 splits) ✓
  train: 367 rows (2020-01-01 to 2021-01-01)
  test: 365 rows (2021-01-02 to 2022-01-01)
  oot: 268 rows (2022-01-02 to 2022-09-26)

TEST 2: Time-based split with 1 date (2 splits) ✓
  train: 548 rows, test: 452 rows

TEST 3: Time-based with custom names ✓
  development: 367 rows, validation: 365 rows, holdout: 268 rows

TEST 4: Categorical split with stratification ✓
  Category distribution preserved across all splits

TEST 5: Categorical split without stratification ✓
  Random split: train 800, test 200

TEST 6: Validation - ratios must sum to 1.0 ✓
  Correctly caught invalid input

TEST 7: Validation - at least 2 splits required ✓
  Correctly caught invalid input
```

## Summary

| Aspect | Old API | New API |
|--------|---------|---------|
| Functions | 1 (`sample`) | 2 (`time_based_split`, `categorical_split`) |
| Time-based | Ratios on sorted data | Explicit date boundaries |
| Parameters | 7 (many conditional) | 4-5 per function (all relevant) |
| Clarity | Mixed paradigms | Single purpose each |
| Type safety | `is_date: bool` flag | Separate functions |
| Validation | Complex conditional | Simple per-function |

**Recommendation:** Use `time_based_split()` for temporal validation with exact date control, and `categorical_split()` for stratified or random splits with ratio-based proportions.
