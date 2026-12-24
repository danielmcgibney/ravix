import numpy as np
from scipy.stats import norm
from typing import Any, Dict, Optional

from ._utils import (
    TAIL_NAMES,
    check_alpha,
    check_level,
    check_sample_size,
    get_direction,
    get_p_value,
)


def _to_counts(count, n):
    """Validate one or two counts and sample sizes, returned as lists."""
    if np.ndim(count) > 1 or np.ndim(n) > 1 or np.size(count) != np.size(n):
        raise ValueError("count and n must have the same number of values.")
    count, n = np.atleast_1d(count).tolist(), np.atleast_1d(n).tolist()
    if len(count) not in (1, 2):
        raise ValueError("Supply count and n for one or two samples.")
    for successes, size in zip(count, n):
        check_sample_size(size)
        if not 0 <= successes <= size or successes != int(successes):
            raise ValueError("count must be a whole number of successes between 0 and n.")
    return [int(c) for c in count], [int(size) for size in n]


def _get_details(count, n) -> Dict[str, Any]:
    if len(n) == 1:
        return {'n': n[0]}
    return {'n1': n[0], 'n2': n[1],
            'phat1': count[0] / n[0], 'phat2': count[1] / n[1]}


def _wilson(estimate, n, z):
    center = (estimate + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    margin = (z / (1 + z ** 2 / n)
              * np.sqrt(estimate * (1 - estimate) / n + z ** 2 / (4 * n ** 2)))
    return center - margin, center + margin


def prop_test(
    count: Any,
    n: Any,
    p: Optional[float] = None,
    tail: Optional[str] = None,
    alpha: float = 0.05,
    return_dict: bool = False,
    alternative: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Perform a z-test for one proportion or the difference between two.

    Parameters
    ----------
    count : int or list
        Number of successes. Use a list of two for two samples.
    n : int or list
        Sample size. Use a list of two for two samples.
    p : float
        Proportion under the null hypothesis. Required for one sample. Omit
        for two samples, where the null hypothesis is equal proportions.
    tail : {'right', 'left', 'two'}, optional
        'right' tests whether the proportion is greater than p (or the
        difference is greater than 0), 'left' whether it is less, and 'two'
        whether it is different.
        If omitted, the test is two-tailed.
    alpha : float, default=0.05
        Significance level for hypothesis testing. Used for result interpretation.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.
    alternative : {'greater', 'less', 'two-sided'}, optional
        The same choice as tail, with the names used in R. Supply only one.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with test_statistic, p_value,
        estimate, std_error, alpha, and n. Two-sample tests return n1, n2,
        phat1, and phat2 in place of n.

    Notes
    -----
    - The test uses the standard error under H0: sqrt(p(1 - p) / n) for one
      sample, and the pooled proportion for two.
    - Differences are always first minus second.
    - No continuity correction is applied. The normal approximation needs
      enough expected successes and failures in each sample.
    - For a confidence interval, use prop_ci.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.prop_test(58, 100, p=0.5)
    One-Sample z-Test for a Proportion
    =======================================================
    Tail                : Two
    Test Statistic      : 1.6000
    p-value             : 0.1096
    Result              : Fail to reject H0 (p >= 0.05)
    =======================================================

    >>> rv.prop_test([58, 45], [100, 100])            # Two proportions

    >>> # Count successes from a column
    >>> rv.prop_test((df.clicked == "Yes").sum(), len(df), p=0.5)

    >>> # Return dictionary for programmatic use
    >>> results = rv.prop_test(58, 100, p=0.5, return_dict=True)
    >>> results['p_value']
    """
    direction = get_direction(tail, alternative)
    check_alpha(alpha)
    count, n = _to_counts(count, n)
    two_sample = len(n) == 2

    if two_sample:
        if p is not None:
            raise ValueError("Omit p for two samples; the test is of equal proportions.")
        estimate = count[0] / n[0] - count[1] / n[1]
        pooled = sum(count) / sum(n)
        if pooled in (0, 1):
            raise ValueError("The samples have no variation, so the test is undefined.")
        std_error = np.sqrt(pooled * (1 - pooled) * (1 / n[0] + 1 / n[1]))
        statistic = estimate / std_error
    else:
        if p is None:
            raise ValueError("p, the proportion under the null hypothesis, is required.")
        if not 0 < p < 1:
            raise ValueError("p must be between 0 and 1.")
        estimate = count[0] / n[0]
        std_error = np.sqrt(p * (1 - p) / n[0])
        statistic = (estimate - p) / std_error
    p_value = get_p_value(statistic, norm, direction)

    # Determine the result based on significance level
    result = f'Reject H0 (p < {alpha})' if p_value < alpha else f'Fail to reject H0 (p >= {alpha})'

    if not return_dict:
        if two_sample:
            print("Two-Sample z-Test for Proportions")
        else:
            print("One-Sample z-Test for a Proportion")
        print("=======================================================")
        if two_sample:
            print("Difference          : Group 1 - Group 2")
        print(f"Tail                : {TAIL_NAMES[direction]}")
        print(f"Test Statistic      : {statistic:.4f}")
        print(f"p-value             : {p_value:.4g}")
        print(f"Result              : {result}")
        print("=======================================================")
    else:
        return {
            'test_statistic': statistic,
            'p_value': p_value,
            'estimate': estimate,
            'std_error': std_error,
            'alpha': alpha,
            **_get_details(count, n)
        }


def prop_ci(
    count: Any,
    n: Any,
    level: float = 0.95,
    method: str = "wilson",
    return_dict: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Calculate a confidence interval for a proportion or a difference in
    proportions.

    Parameters
    ----------
    count : int or list
        Number of successes. Use a list of two for two samples.
    n : int or list
        Sample size. Use a list of two for two samples.
    level : float, default=0.95
        Confidence level.
    method : {'wilson', 'simple'}, default='wilson'
        'wilson' is the Wilson score interval. 'simple' is the textbook
        interval, estimate +/- z * sqrt(estimate * (1 - estimate) / n).
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with estimate, lower, upper,
        level, method, and n, plus margin_of_error for method='simple'.
        Two-sample intervals return n1, n2, phat1, and phat2 in place of n.

    Notes
    -----
    - For one sample, the Wilson interval contains exactly the values of p
      that a two-sided prop_test would not reject at alpha = 1 - level.
    - For two samples, 'wilson' is Newcombe's interval, which combines the
      Wilson intervals of the two proportions. 'simple' is the textbook
      interval with the unpooled standard error. Either can occasionally
      disagree with prop_test, which pools. Differences are always first
      minus second.
    - The Wilson interval is not centered at the sample proportion, so it
      has no single margin of error.
    - The simple interval is unreliable for small samples or proportions near
      0 or 1. With 0 or n successes, it has zero width.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.prop_ci(58, 100)
    Confidence Interval for a Proportion (Wilson)
    =======================================================
    Sample Proportion   : 0.5800
    95% CI              : (0.4821, 0.6720)
    =======================================================

    >>> rv.prop_ci(58, 100, method="simple")          # Textbook formula
    Confidence Interval for a Proportion (Simple)
    =======================================================
    Sample Proportion   : 0.5800
    Margin of Error     : 0.0967
    95% CI              : (0.4833, 0.6767)
    =======================================================

    >>> rv.prop_ci([58, 45], [100, 100])              # Two proportions

    >>> # Return dictionary for programmatic use
    >>> results = rv.prop_ci(58, 100, return_dict=True)
    >>> results['lower'], results['upper']
    """
    check_level(level)
    if method not in ("wilson", "simple"):
        raise ValueError("method must be 'wilson' or 'simple'.")
    count, n = _to_counts(count, n)
    two_sample = len(n) == 2

    z = norm.ppf((1 + level) / 2)
    phat = [successes / size for successes, size in zip(count, n)]
    estimate = phat[0] - phat[1] if two_sample else phat[0]
    if method == "simple":
        margin = z * np.sqrt(sum(q * (1 - q) / size for q, size in zip(phat, n)))
        lower, upper = estimate - margin, estimate + margin
    elif two_sample:
        (l1, u1), (l2, u2) = [_wilson(q, size, z) for q, size in zip(phat, n)]
        lower = estimate - np.sqrt((phat[0] - l1) ** 2 + (u2 - phat[1]) ** 2)
        upper = estimate + np.sqrt((u1 - phat[0]) ** 2 + (phat[1] - l2) ** 2)
    else:
        lower, upper = _wilson(estimate, n[0], z)

    # Limit to possible values: 0 to 1, or -1 to 1 for a difference
    lower, upper = max(lower, -1.0 if two_sample else 0.0), min(upper, 1.0)

    if not return_dict:
        parameter = "Two Proportions" if two_sample else "a Proportion"
        print(f"Confidence Interval for {parameter} ({method.capitalize()})")
        print("=======================================================")
        if two_sample:
            print("Difference          : Group 1 - Group 2")
            print(f"Sample Difference   : {estimate:.4f}")
        else:
            print(f"Sample Proportion   : {estimate:.4f}")
        if method == "simple":
            print(f"Margin of Error     : {margin:.4f}")
        print(f"{f'{100 * level:g}% CI':<20}: ({lower:.4f}, {upper:.4f})")
        print("=======================================================")
    else:
        results = {
            'estimate': estimate,
            'lower': lower,
            'upper': upper,
            'level': level,
            'method': method,
            **_get_details(count, n)
        }
        if method == "simple":
            results['margin_of_error'] = margin
        return results
