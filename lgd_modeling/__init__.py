"""
LGD Modeling - Stage 3 Loss Given Default Modeling Framework

A comprehensive toolkit for Stage 3 LGD modeling with Tobit regression,
including data generation, sampling, EDA, and validation utilities.
"""

__version__ = "0.1.0"

# Import main classes and functions for easy access
from .data_generator import generate_lgd_data, add_time_dimension
from .sampling_utils import flexible_sample, get_sample_summary
from .representativeness import psi_analysis, calculate_pai, get_rag_status

# Import from modeling subpackage
from .modeling import (
    TobitModel,
    prepare_features,
    calculate_model_vif,
    check_coefficient_signs,
    create_expected_signs_template,
)

from .eda_utils import (
    univariate_summary,
    correlation_with_target,
    calculate_vif,
    crosstab_analysis,
    binary_association,
    target_rate_by_category,
)
from .visualization import (
    plot_distribution,
    plot_correlation_heatmap,
    plot_scatter_with_regression,
    plot_boxplot_by_category,
    plot_residuals,
    plot_sensitivity_tornado,
    plot_coefficient_importance,
    plot_actual_vs_predicted,
)

__all__ = [
    # Data generation
    "generate_lgd_data",
    "add_time_dimension",
    # Sampling
    "flexible_sample",
    "get_sample_summary",
    # Representativeness
    "psi_analysis",
    "calculate_pai",
    "get_rag_status",
    # Modeling
    "TobitModel",
    "prepare_features",
    "calculate_model_vif",
    "check_coefficient_signs",
    "create_expected_signs_template",
    # EDA
    "univariate_summary",
    "correlation_with_target",
    "calculate_vif",
    "crosstab_analysis",
    "binary_association",
    "target_rate_by_category",
    # Visualization
    "plot_distribution",
    "plot_correlation_heatmap",
    "plot_scatter_with_regression",
    "plot_boxplot_by_category",
    "plot_residuals",
    "plot_sensitivity_tornado",
    "plot_coefficient_importance",
    "plot_actual_vs_predicted",
]
