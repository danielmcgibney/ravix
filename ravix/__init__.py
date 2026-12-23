"""
Ravix Package
=============
Applied modeling and visualization for business analytics.

Root exports are intentionally kept small and user-facing:
- Modeling: OLS, logistic, and Poisson regression with prediction, intervals,
  robust inference, nested-model comparison, classification results, and
  model-selection utilities
- Plots: high-level plotting functions
- Diagnostics: regression diagnostic tests
- Stats: hypothesis tests and confidence intervals for means and proportions,
  one-way ANOVA, pairwise comparisons, and chi-square tests
- Transforms: data-transformation utilities
- Helpers: bundled-data access

Advanced/internal helpers remain available under Ravix submodules.
"""

from ._version import __version__

# --- Modeling (public surface) ---
from .modeling import (
    bsr,
    compare,
    confusion,
    fit,
    intervals,
    logistic,
    ols,
    poisson,
    predict,
    robust,
    stepwise,
    summary,
    xy_split,
)

# --- Plots (public surface) ---
from .plots import (
    abline,
    barplot,
    boxplot,
    hist,
    plot,
    plot_bsr,
    plot_cor,
    plot_cook,
    plot_intervals,
    qq,
    roc,
    viz,
)

# --- Diagnostics ---
from .diagnostics import (
    bp,
    ncv,
    shapiro,
    vif,
)

# --- Stats ---
from .stats import (
    anova_test,
    chisq_test,
    prop_ci,
    prop_test,
    t_ci,
    t_test,
    tukey,
    z_ci,
    z_test,
)

# --- Transforms ---
from .transforms import box_cox

# --- Helpers ---
from ._internal.helpers import get_data

__all__ = [
    # Version
    "__version__",

    # Modeling
    "bsr",
    "compare",
    "confusion",
    "fit",
    "intervals",
    "logistic",
    "ols",
    "poisson",
    "predict",
    "robust",
    "stepwise",
    "summary",
    "xy_split",

    # Diagnostics
    "bp",
    "ncv",
    "shapiro",
    "vif",

    # Stats
    "anova_test",
    "chisq_test",
    "prop_ci",
    "prop_test",
    "t_ci",
    "t_test",
    "tukey",
    "z_ci",
    "z_test",

    # Transforms
    "box_cox",

    # Plots
    "abline",
    "barplot",
    "boxplot",
    "hist",
    "plot",
    "plot_bsr",
    "plot_cor",
    "plot_cook",
    "plot_intervals",
    "qq",
    "roc",
    "viz",

    # Helpers
    "get_data",
]
