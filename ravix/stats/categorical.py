import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2
from typing import Any, Dict, Optional

from ._utils import check_test_options


def _to_counts(observed: Any) -> np.ndarray:
    """Convert observed counts to a 1-D array or a two-way table."""
    try:
        counts = np.asarray(observed, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "observed must contain counts. Use pd.crosstab() to build a table from data."
        ) from None
    if counts.ndim not in (1, 2):
        raise ValueError("observed must be a list of counts or a two-way table of counts.")
    if not np.isfinite(counts).all():
        raise ValueError("observed contains missing or infinite values.")
    if (counts < 0).any() or (counts != np.round(counts)).any():
        raise ValueError("observed must contain counts (whole numbers), not percentages or raw data.")
    if counts.sum() == 0:
        raise ValueError("observed must contain at least one nonzero count.")

    if counts.ndim == 2 and min(counts.shape) > 2:
        totals_row = np.array_equal(counts[-1], counts[:-1].sum(axis=0))
        totals_column = np.array_equal(counts[:, -1], counts[:, :-1].sum(axis=1))
        if totals_row and totals_column:
            raise ValueError("observed appears to include row and column totals. Remove them.")
    return counts


def _to_probabilities(p: Any, observed: Any, k: int) -> np.ndarray:
    """Validate hypothesized proportions, matching by label when p has labels."""
    if p is None:
        return np.full(k, 1 / k)
    if isinstance(p, (dict, pd.Series)) and isinstance(observed, pd.Series):
        p = pd.Series(p)
        if len(p) != k or set(p.index) != set(observed.index):
            raise ValueError("The labels of p must match the labels of observed.")
        p = p.reindex(observed.index)
    elif isinstance(p, dict):
        raise ValueError("A dictionary for p requires observed to be a labeled Pandas Series.")
    p = np.asarray(p, dtype=float)
    if p.shape != (k,):
        raise ValueError(f"p must have one proportion for each of the {k} categories.")
    if not (p > 0).all():
        raise ValueError("Every proportion in p must be greater than 0.")
    if not np.isclose(p.sum(), 1, rtol=0, atol=1e-6):
        raise ValueError(f"The proportions in p must sum to 1; they sum to {p.sum():g}.")
    return p


def chisq_test(
    observed: Any,
    p: Any = None,
    correct: bool = False,
    alpha: float = 0.05,
    return_dict: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Perform a chi-square test of independence or goodness-of-fit.

    Parameters
    ----------
    observed : array-like or DataFrame
        Observed counts. A two-way table, such as one from pd.crosstab(),
        gives a test of independence. A single list or column of counts gives
        a goodness-of-fit test.
    p : list, optional
        Proportions under the null hypothesis for a goodness-of-fit test, in
        the same order as observed. If omitted, equal proportions are used.
        When observed is a labeled Series, p may be a dictionary, which is
        matched by label.
    correct : bool, default=False
        If True, apply Yates' continuity correction to a 2x2 table.
    alpha : float, default=0.05
        Significance level for hypothesis testing. Used for result interpretation.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with test_statistic, p_value,
        df, expected, alpha, and n. The expected counts keep the row and
        column labels of observed.

    Notes
    -----
    - Independence: H0 is that the row and column variables are independent.
    - Goodness-of-fit: H0 is that the population proportions equal p.
    - A warning is given when any expected count is below 5.
    - R's chisq.test applies the continuity correction to 2x2 tables by
      default. Without it, the statistic equals the square of the z statistic
      from a two-sample prop_test.
    - value_counts() sorts by frequency. Use sort_index() to control the
      order, or supply p as a dictionary.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.chisq_test([[30, 20], [25, 45]])           # Independence
    Chi-Square Test of Independence
    =======================================================
    Test Statistic      : 6.9291
    p-value             : 0.008481
    Result              : Reject H0 (p < 0.05)
    =======================================================

    >>> rv.chisq_test(pd.crosstab(df.region, df.churn))       # From data
    >>> rv.chisq_test([45, 32, 23], p=[0.40, 0.35, 0.25])     # Goodness-of-fit

    >>> # Return dictionary for programmatic use
    >>> results = rv.chisq_test([[30, 20], [25, 45]], return_dict=True)
    >>> results['expected']
    """
    check_test_options("two-sided", alpha)
    counts = _to_counts(observed)
    n = counts.sum()

    # As in R, a table with one row or one column is a goodness-of-fit test
    independence = counts.ndim == 2 and min(counts.shape) > 1
    if independence:
        if p is not None:
            raise ValueError("p applies only to a goodness-of-fit test, not a two-way table.")
        rows, columns = counts.sum(axis=1), counts.sum(axis=0)
        if (rows == 0).any() or (columns == 0).any():
            raise ValueError("observed has a row or column with no counts. Remove it.")
        expected = np.outer(rows, columns) / n
        df = (len(rows) - 1) * (len(columns) - 1)
        title = "Chi-Square Test of Independence"
    else:
        if counts.size < 2:
            raise ValueError("observed must have at least 2 categories.")
        if isinstance(observed, pd.DataFrame):
            observed = observed.iloc[:, 0] if observed.shape[1] == 1 else observed.iloc[0]
        expected = n * _to_probabilities(p, observed, counts.size)
        counts = counts.ravel()
        df = counts.size - 1
        title = "Chi-Square Goodness-of-Fit Test"

    difference = np.abs(counts - expected)
    if correct:
        if counts.shape != (2, 2):
            raise ValueError("correct=True applies only to a 2x2 table.")
        difference = np.maximum(difference - 0.5, 0)
        title += " (Yates)"
    statistic = (difference ** 2 / expected).sum()
    p_value = chi2.sf(statistic, df)

    if (expected < 5).any():
        warnings.warn("Some expected counts are below 5, so the chi-square "
                      "approximation may be inaccurate.", UserWarning, stacklevel=2)

    # Determine the result based on significance level
    result = f'Reject H0 (p < {alpha})' if p_value < alpha else f'Fail to reject H0 (p >= {alpha})'

    if not return_dict:
        print(title)
        print("=======================================================")
        print(f"Test Statistic      : {statistic:.4f}")
        print(f"p-value             : {p_value:.4g}")
        print(f"Result              : {result}")
        print("=======================================================")
    else:
        if isinstance(observed, pd.DataFrame):
            expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
        elif isinstance(observed, pd.Series):
            expected = pd.Series(expected, index=observed.index, name="expected")
        return {
            'test_statistic': statistic,
            'p_value': p_value,
            'df': df,
            'expected': expected,
            'alpha': alpha,
            'n': int(n)
        }
