"""
Tests for modeling module
"""
import pytest
import pandas as pd
import numpy as np
from lgd_modeling.data_generator import generate_lgd_data
from lgd_modeling.modeling import (
    TobitModel,
    prepare_features,
    check_coefficient_signs,
    create_expected_signs_template,
)


@pytest.fixture
def sample_data():
    """Generate sample data for testing"""
    df = generate_lgd_data(n_rows=500, random_state=42)
    return df


def test_prepare_features(sample_data):
    """Test feature preparation"""
    X, y, feature_names = prepare_features(
        sample_data,
        target_col='lgd',
        categorical_cols=['region', 'product_type']
    )
    
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert 'intercept' in X.columns
    assert len(y) == len(X)
    assert 'lgd' not in X.columns


def test_tobit_model_fit(sample_data):
    """Test Tobit model fitting"""
    X, y, _ = prepare_features(
        sample_data,
        target_col='lgd',
        categorical_cols=['region', 'product_type']
    )
    
    model = TobitModel(lower_bound=0, upper_bound=1)
    model.fit(X, y)
    
    assert model.convergence is True
    assert model.params is not None
    assert model.sigma is not None
    assert model.log_likelihood is not None


def test_tobit_model_predict(sample_data):
    """Test Tobit model predictions"""
    X, y, _ = prepare_features(
        sample_data,
        target_col='lgd',
        categorical_cols=['region', 'product_type']
    )
    
    model = TobitModel(lower_bound=0, upper_bound=1)
    model.fit(X, y)
    predictions = model.predict(X)
    
    assert len(predictions) == len(y)
    assert predictions.min() >= 0
    assert predictions.max() <= 1


def test_tobit_model_summary(sample_data):
    """Test model summary generation"""
    X, y, _ = prepare_features(
        sample_data,
        target_col='lgd',
        categorical_cols=['region', 'product_type']
    )
    
    model = TobitModel(lower_bound=0, upper_bound=1)
    model.fit(X, y)
    summary = model.summary(include_pvalues=True)
    
    assert isinstance(summary, pd.DataFrame)
    assert 'variable' in summary.columns
    assert 'coefficient' in summary.columns
    assert len(summary) == len(X.columns)


def test_check_coefficient_signs():
    """Test coefficient sign checking"""
    summary = pd.DataFrame({
        'variable': ['var1', 'var2', 'var3'],
        'coefficient': [0.5, -0.3, 0.1]
    })
    
    expected_signs = {
        'var1': 1,   # Expect positive
        'var2': -1,  # Expect negative
        'var3': 1,   # Expect positive (but actual is positive, so pass)
    }
    
    result = check_coefficient_signs(summary, expected_signs)
    
    assert len(result) == 3
    assert 'status' in result.columns
    assert '✓ Pass' in result['status'].values


def test_create_expected_signs_template():
    """Test template creation"""
    feature_names = ['intercept', 'feature1', 'feature2', 'feature3']
    template = create_expected_signs_template(feature_names)
    
    assert 'intercept' not in template
    assert len(template) == 3
    assert all(v == 0 for v in template.values())
