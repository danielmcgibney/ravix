"""
Hypothesis tests and confidence intervals for means, proportions, and
categorical data, including one-way ANOVA and pairwise comparisons.

This submodule contains the statistical inference tools covered in an
introductory statistics course. Tests of regression assumptions are in
the diagnostics submodule.
"""

from .anova import anova_test, tukey
from .categorical import chisq_test
from .means import t_ci, t_test, z_ci, z_test
from .proportions import prop_ci, prop_test

__all__ = [
    "anova_test",
    "chisq_test",
    "prop_ci",
    "prop_test",
    "t_ci",
    "t_test",
    "tukey",
    "z_ci",
    "z_test",
]
