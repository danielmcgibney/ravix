import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist
from typing import Any, Dict, Optional

from ._utils import (
    TAIL_NAMES,
    check_alpha,
    check_level,
    check_sample_size,
    dropped_message,
    get_direction,
    get_p_value,
)


# --- Helpers ---------------------------------------------------------------

def _to_vector(values: Any, name: str) -> np.ndarray:
    """Convert input to a 1-D float array, keeping missing values."""
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"{name} must be a single column of numbers.")
        values = values.iloc[:, 0]
    if np.ndim(values) != 1:
        raise ValueError(f"{name} must be a one-dimensional set of numbers.")
    try:
        vector = pd.Series(values).astype(float).to_numpy()
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None
    if np.isinf(vector).any():
        raise ValueError(f"{name} contains infinite values.")
    return vector


def _to_list(value: Any, name: str) -> list:
    """Convert a summary statistic (one number or a list of two) to a list."""
    if np.ndim(value) > 1 or np.size(value) not in (1, 2):
        raise ValueError(f"{name} must be one number, or a list of two for two samples.")
    try:
        values = [float(v) for v in np.atleast_1d(value)]
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.") from None
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values


def _split_groups(formula: str, data: Any, count: Optional[int] = None):
    """
    Split 'response ~ group' into one sample per group, in sorted order or
    category order. Requires `count` groups if it is given.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("A formula requires a dataframe: 'response ~ group', data=df.")
    parts = [part.strip().strip("`") for part in formula.split("~")]
    if len(parts) != 2 or not all(parts):
        raise ValueError("Formula must have the form 'response ~ group'.")
    response, group = parts
    for column in parts:
        if column not in data.columns:
            raise ValueError(f"Column '{column}' was not found in data.")

    groups = data[group]
    if isinstance(groups.dtype, pd.CategoricalDtype):
        present = set(groups.dropna())
        levels = [level for level in groups.cat.categories if level in present]
    else:
        levels = sorted(groups.dropna().unique())
    if count is not None and len(levels) != count:
        raise ValueError(
            f"'{group}' must have exactly {count} groups; found {len(levels)}."
        )
    samples = [_to_vector(data.loc[groups == level, response], response)
               for level in levels]
    return samples, levels, response, group


def _split_formula(formula: str, data: Any):
    """Split 'response ~ group' into two samples and their labels."""
    samples, levels, _, _ = _split_groups(formula, data, count=2)
    return samples[0], samples[1], str(levels[0]), str(levels[1])


def _labels(x: Any, y: Any):
    """Use Series names when both exist and differ; otherwise x and y."""
    first, second = getattr(x, "name", None), getattr(y, "name", None)
    if first is None or second is None or first == second:
        return "x", "y"
    return str(first), str(second)


def _get_sample(x: Any, formula: Optional[str]) -> Any:
    """The sample or formula, which can be given as x or as formula."""
    if formula is None:
        return x
    if x is not None:
        raise ValueError("Supply either x or formula, not both.")
    if not isinstance(formula, str):
        raise ValueError("formula must be a string: 'response ~ group'.")
    return formula


def _summarize(x, y, data, xbar, n, paired, min_n, s=None, spread="s"):
    """
    Reduce every accepted input to sample means, standard deviations, and
    sample sizes, with a message if missing values were dropped. `spread` is the name of the standard deviation argument.
    """
    # Allow t_test("y ~ group", df), matching the other formula functions
    if isinstance(x, str) and isinstance(y, pd.DataFrame) and data is None:
        data, y = y, None

    # Summary statistics
    if x is None:
        if y is not None or data is not None:
            raise ValueError("Supply x, or a formula with data.")
        if xbar is None or n is None or (spread == "s" and s is None):
            raise ValueError(f"Supply either a sample, or xbar, {spread}, and n.")
        if paired:
            raise ValueError("For paired summary statistics, omit paired and supply "
                             f"xbar, {spread}, and n for the differences.")
        xbar, n = _to_list(xbar, "xbar"), _to_list(n, "n")
        s = _to_list(s, "s") if spread == "s" else [None] * len(xbar)
        if not len(xbar) == len(n) == len(s):
            raise ValueError(f"xbar, {spread}, and n must describe the same number of samples.")
        for size in n:
            check_sample_size(size)
            if size < min_n:
                raise ValueError(f"n must be at least {min_n}.")
        if spread == "s" and min(s) <= 0:
            raise ValueError("s must be positive.")
        labels = ("Group 1", "Group 2") if len(xbar) == 2 else None
        design = "Two-Sample" if labels else "One-Sample"
        return design, labels, xbar, s, [int(size) for size in n], None

    if xbar is not None or n is not None or s is not None:
        extra = "xbar, s, and n" if spread == "s" else "xbar and n"
        raise ValueError(f"Supply either a sample or summary statistics, not both. "
                         f"With a sample, omit {extra}.")

    # Raw data
    if isinstance(x, str):
        if y is not None:
            raise ValueError("Use either a formula or two samples, not both.")
        if paired:
            raise ValueError("Paired data need two columns: before, after, paired=True.")
        x, y, *labels = _split_formula(x, data)
        total, noun = len(data), "row"
    elif data is not None:
        raise ValueError("data is only used with a formula: 'response ~ group', data=df.")
    elif y is not None:
        if np.ndim(y) == 0:
            raise ValueError("y must be a second sample, not a single number. "
                             "To test a mean against a value, use mu=.")
        labels = _labels(x, y)
        x, y = _to_vector(x, "x"), _to_vector(y, "y")
        total, noun = len(x) + len(y), "value"
    elif paired:
        raise ValueError("Paired data need two samples: x and y.")
    else:
        labels = None
        x = _to_vector(x, "x")
        total, noun = len(x), "value"

    if paired:
        if len(x) != len(y):
            raise ValueError("Paired samples must have the same length.")
        design, samples, names = "Paired", [x - y], ["The set of differences"]
        total, noun = len(x), "pair"
    elif y is not None:
        design, samples, names = "Two-Sample", [x, y], labels
    else:
        design, samples, names = "One-Sample", [x], ["x"]

    samples = [sample[~np.isnan(sample)] for sample in samples]
    for sample, name in zip(samples, names):
        if len(sample) < min_n:
            raise ValueError(f"{name} needs at least {min_n} non-missing observation(s).")
    n = [len(sample) for sample in samples]
    dropped = dropped_message(total - sum(n), noun) if sum(n) < total else None
    return (design, labels, [sample.mean() for sample in samples],
            [sample.std(ddof=1) if len(sample) > 1 else np.nan for sample in samples],
            n, dropped)


def _collect(design, labels, xbar, n, std_error, dropped) -> Dict[str, Any]:
    """Quantities common to the t and z functions."""
    details = {}
    if labels is not None:
        details.update({'group1': labels[0], 'group2': labels[1]})
    if len(n) == 2:
        details.update({'n1': n[0], 'n2': n[1], 'xbar1': xbar[0], 'xbar2': xbar[1]})
    else:
        details['n'] = n[0]
    return {
        'design': design,
        'difference': None if labels is None else f"{labels[0]} - {labels[1]}",
        'estimate': xbar[0] - xbar[1] if len(xbar) == 2 else xbar[0],
        'std_error': std_error,
        'dropped': dropped,
        'details': details
    }


def _t_setup(x, y, data, xbar, s, n, paired, equal_var) -> Dict[str, Any]:
    """Quantities shared by t_test and t_ci."""
    design, labels, xbar, s, n, dropped = _summarize(x, y, data, xbar, n, paired, min_n=2, s=s)
    if equal_var and design != "Two-Sample":
        raise ValueError("equal_var applies only to two independent samples.")

    variances = ""
    if design != "Two-Sample":
        std_error = s[0] / np.sqrt(n[0])
        df = n[0] - 1
    elif equal_var:
        variances = " (Pooled)"
        df = n[0] + n[1] - 2
        pooled = ((n[0] - 1) * s[0] ** 2 + (n[1] - 1) * s[1] ** 2) / df
        std_error = np.sqrt(pooled * (1 / n[0] + 1 / n[1]))
    else:
        variances = " (Welch)"
        a, b = s[0] ** 2 / n[0], s[1] ** 2 / n[1]
        std_error = np.sqrt(a + b)
        denominator = a ** 2 / (n[0] - 1) + b ** 2 / (n[1] - 1)
        df = (a + b) ** 2 / denominator if denominator > 0 else np.nan

    # Constant data can leave a tiny rounding error rather than an exact zero
    if std_error <= 1e-14 * np.abs(xbar).max():
        raise ValueError("The data have no variation, so t procedures are undefined.")
    return {**_collect(design, labels, xbar, n, std_error, dropped),
            'df': df, 'variances': variances}


def _z_setup(x, y, data, xbar, sigma, n, paired, name) -> Dict[str, Any]:
    """Quantities shared by z_test and z_ci."""
    if sigma is None:
        raise ValueError(
            f"z_{name} requires sigma, the known population standard deviation. "
            f"If sigma is unknown, use t_{name}."
        )
    sigma = _to_list(sigma, "sigma")
    if min(sigma) <= 0:
        raise ValueError("sigma must be positive.")
    design, labels, xbar, _, n, dropped = _summarize(x, y, data, xbar, n, paired, min_n=1,
                                                     spread="sigma")
    if len(sigma) > len(n):
        raise ValueError("Supply two values of sigma only with two independent samples.")
    if len(sigma) < len(n):
        sigma = sigma * 2    # One value applies to both populations

    std_error = np.sqrt(sum(sd ** 2 / size for sd, size in zip(sigma, n)))
    return _collect(design, labels, xbar, n, std_error, dropped)


def _get_null_mean(mu, design: str) -> float:
    """Default mu to 0, with a warning when that is probably an oversight."""
    if mu is None:
        if design == "One-Sample":
            warnings.warn("mu was not specified; testing H0: mu = 0.",
                          UserWarning, stacklevel=3)
        return 0
    if np.ndim(mu) != 0:
        raise ValueError("mu must be a single number.")
    return mu


# --- Hypothesis tests ------------------------------------------------------

def t_test(
    x: Any = None,
    y: Any = None,
    data: Optional[pd.DataFrame] = None,
    mu: Optional[float] = None,
    xbar: Any = None,
    s: Any = None,
    n: Any = None,
    paired: bool = False,
    equal_var: bool = False,
    tail: Optional[str] = None,
    alpha: float = 0.05,
    return_dict: bool = False,
    formula: Optional[str] = None,
    alternative: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Perform a one-sample, two-sample, or paired t-test for means.

    Parameters
    ----------
    x : array-like or str, optional
        A numeric sample, or a formula of the form 'response ~ group'. Omit
        when supplying summary statistics.
    y : array-like, optional
        A second numeric sample. Omit for a single mean.
    data : DataFrame, optional
        Dataframe containing the formula's columns.
    mu : float, optional
        Mean under the null hypothesis. For two-sample and paired tests, the
        difference in means under the null hypothesis. If omitted, 0 is used,
        with a warning for one-sample tests.
    xbar : float or list, optional
        Sample mean, in place of x. Use a list of two for two samples.
    s : float or list, optional
        Sample standard deviation, used with xbar and n.
    n : int or list, optional
        Sample size, used with xbar.
    paired : bool, default=False
        If True, test the mean of the differences x - y.
    equal_var : bool, default=False
        If False, use Welch's test, which does not assume equal population
        variances. If True, use the pooled test, which does.
    tail : {'right', 'left', 'two'}, optional
        'right' tests whether the mean (or the difference in means) is greater
        than mu, 'left' whether it is less, and 'two' whether it is different.
        If omitted, the test is two-tailed.
    alpha : float, default=0.05
        Significance level for hypothesis testing. Used for result interpretation.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.
    formula : str, optional
        A formula of the form 'response ~ group', as an alternative to
        supplying it as x.
    alternative : {'greater', 'less', 'two-sided'}, optional
        The same choice as tail, with the names used in R. Supply only one.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with test_statistic, p_value,
        df, estimate, std_error, and alpha, plus sample sizes and, where they
        apply, group labels and sample means.

    Notes
    -----
    - Differences are always first minus second. With a formula, groups are
      in sorted order, or in category order for a categorical column.
    - Welch's test is the default because it performs almost as well as the
      pooled test when the variances are equal. When they are not, especially
      with unequal sample sizes, the pooled test can give misleading p-values.
    - SciPy's ttest_ind uses the pooled test by default, so its results can
      differ.
    - Missing values are dropped, and the number dropped is printed. Paired tests drop incomplete pairs.
    - For a confidence interval, use t_ci.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.t_test(df.spend, mu=50)                    # One-sample
    >>> rv.t_test(df.spend, mu=50, tail="right")      # Right-tailed
    >>> rv.t_test(mu=50, xbar=52, s=8, n=30)          # Summary statistics
    >>> rv.t_test(xbar=[52, 48], s=[8, 12], n=[30, 22])
    >>> rv.t_test(df.before, df.after, paired=True)   # Paired
    >>> rv.t_test("spend ~ group", data=df)           # Two-sample (Welch)
    Two-Sample t-Test (Welch)
    =======================================================
    Difference          : Control - Promo
    Tail                : Two
    Test Statistic      : 0.7213
    p-value             : 0.4736
    Result              : Fail to reject H0 (p >= 0.05)
    =======================================================

    >>> # Return dictionary for programmatic use
    >>> results = rv.t_test(df.spend, mu=50, return_dict=True)
    >>> results['p_value']
    """
    direction = get_direction(tail, alternative)
    check_alpha(alpha)
    q = _t_setup(_get_sample(x, formula), y, data, xbar, s, n, paired, equal_var)

    mu = _get_null_mean(mu, q['design'])
    statistic = (q['estimate'] - mu) / q['std_error']
    p_value = get_p_value(statistic, t_dist(q['df']), direction)

    # Determine the result based on significance level
    result = f'Reject H0 (p < {alpha})' if p_value < alpha else f'Fail to reject H0 (p >= {alpha})'

    if not return_dict:
        if q['dropped'] is not None:
            print(q['dropped'])
        print(f"{q['design']} t-Test{q['variances']}")
        print("=======================================================")
        if q['difference'] is not None:
            print(f"Difference          : {q['difference']}")
        print(f"Tail                : {TAIL_NAMES[direction]}")
        print(f"Test Statistic      : {statistic:.4f}")
        print(f"p-value             : {p_value:.4g}")
        print(f"Result              : {result}")
        print("=======================================================")
    else:
        return {
            'test_statistic': statistic,
            'p_value': p_value,
            'df': q['df'],
            'estimate': q['estimate'],
            'std_error': q['std_error'],
            'alpha': alpha,
            **q['details']
        }


def z_test(
    x: Any = None,
    y: Any = None,
    data: Optional[pd.DataFrame] = None,
    mu: Optional[float] = None,
    xbar: Any = None,
    sigma: Any = None,
    n: Any = None,
    paired: bool = False,
    tail: Optional[str] = None,
    alpha: float = 0.05,
    return_dict: bool = False,
    formula: Optional[str] = None,
    alternative: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Perform a one-sample, two-sample, or paired z-test for means with known
    population standard deviation.

    Parameters
    ----------
    x : array-like or str, optional
        A numeric sample, or a formula of the form 'response ~ group'. Omit
        when supplying summary statistics.
    y : array-like, optional
        A second numeric sample. Omit for a single mean.
    data : DataFrame, optional
        Dataframe containing the formula's columns.
    mu : float, optional
        Mean under the null hypothesis. For two-sample and paired tests, the
        difference in means under the null hypothesis. If omitted, 0 is used,
        with a warning for one-sample tests.
    xbar : float or list, optional
        Sample mean, in place of x. Use a list of two for two samples.
    sigma : float or list
        Known population standard deviation. Required. For two samples, use a
        list in group order, or one value if it is the same for both. For
        paired data, the standard deviation of the differences.
    n : int or list, optional
        Sample size, used with xbar.
    paired : bool, default=False
        If True, use the mean of the differences x - y.
    tail : {'right', 'left', 'two'}, optional
        'right' tests whether the mean (or the difference in means) is greater
        than mu, 'left' whether it is less, and 'two' whether it is different.
        If omitted, the test is two-tailed.
    alpha : float, default=0.05
        Significance level for hypothesis testing. Used for result interpretation.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.
    formula : str, optional
        A formula of the form 'response ~ group', as an alternative to
        supplying it as x.
    alternative : {'greater', 'less', 'two-sided'}, optional
        The same choice as tail, with the names used in R. Supply only one.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with test_statistic, p_value,
        estimate, std_error, and alpha, plus sample sizes and, where they
        apply, group labels and sample means.

    Notes
    -----
    - If sigma is unknown, use t_test.
    - Differences are always first minus second. With a formula, groups are
      in sorted order, or in category order for a categorical column.
    - Missing values are dropped, and the number dropped is printed. Paired data drop incomplete pairs.
    - For a confidence interval, use z_ci.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.z_test(df.spend, mu=50, sigma=8)             # One-sample
    >>> rv.z_test("spend ~ group", data=df, sigma=[8, 6])  # Two-sample
    >>> rv.z_test(mu=50, xbar=52, sigma=8, n=30)        # Summary statistics
    One-Sample z-Test
    =======================================================
    Tail                : Two
    Test Statistic      : 1.3693
    p-value             : 0.1709
    Result              : Fail to reject H0 (p >= 0.05)
    =======================================================

    >>> # Return dictionary for programmatic use
    >>> results = rv.z_test(df.spend, mu=50, sigma=8, return_dict=True)
    >>> results['p_value']
    """
    direction = get_direction(tail, alternative)
    check_alpha(alpha)
    q = _z_setup(_get_sample(x, formula), y, data, xbar, sigma, n, paired, "test")

    mu = _get_null_mean(mu, q['design'])
    statistic = (q['estimate'] - mu) / q['std_error']
    p_value = get_p_value(statistic, norm, direction)

    # Determine the result based on significance level
    result = f'Reject H0 (p < {alpha})' if p_value < alpha else f'Fail to reject H0 (p >= {alpha})'

    if not return_dict:
        if q['dropped'] is not None:
            print(q['dropped'])
        print(f"{q['design']} z-Test")
        print("=======================================================")
        if q['difference'] is not None:
            print(f"Difference          : {q['difference']}")
        print(f"Tail                : {TAIL_NAMES[direction]}")
        print(f"Test Statistic      : {statistic:.4f}")
        print(f"p-value             : {p_value:.4g}")
        print(f"Result              : {result}")
        print("=======================================================")
    else:
        return {
            'test_statistic': statistic,
            'p_value': p_value,
            'estimate': q['estimate'],
            'std_error': q['std_error'],
            'alpha': alpha,
            **q['details']
        }


# --- Confidence intervals --------------------------------------------------

def t_ci(
    x: Any = None,
    y: Any = None,
    data: Optional[pd.DataFrame] = None,
    xbar: Any = None,
    s: Any = None,
    n: Any = None,
    paired: bool = False,
    equal_var: bool = False,
    level: float = 0.95,
    return_dict: bool = False,
    formula: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Calculate a t confidence interval for a mean or a difference in means.

    Parameters
    ----------
    x : array-like or str, optional
        A numeric sample, or a formula of the form 'response ~ group'. Omit
        when supplying summary statistics.
    y : array-like, optional
        A second numeric sample. Omit for a single mean.
    data : DataFrame, optional
        Dataframe containing the formula's columns.
    xbar : float or list, optional
        Sample mean, in place of x. Use a list of two for two samples.
    s : float or list, optional
        Sample standard deviation, used with xbar and n.
    n : int or list, optional
        Sample size, used with xbar.
    paired : bool, default=False
        If True, estimate the mean of the differences x - y.
    equal_var : bool, default=False
        If False, use Welch's interval, which does not assume equal
        population variances. If True, use the pooled interval, which does.
    level : float, default=0.95
        Confidence level.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.
    formula : str, optional
        A formula of the form 'response ~ group', as an alternative to
        supplying it as x.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with estimate,
        margin_of_error, lower, upper, std_error, df, and level, plus sample
        sizes and, where they apply, group labels and sample means.

    Notes
    -----
    - Differences are always first minus second. With a formula, groups are
      in sorted order, or in category order for a categorical column.
    - Missing values are dropped, and the number dropped is printed. Paired intervals drop incomplete pairs.
    - For intervals from a regression model, use intervals.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.t_ci(df.spend)                             # One mean
    >>> rv.t_ci(xbar=52, s=8, n=30)                   # Summary statistics
    >>> rv.t_ci(xbar=[52, 48], s=[8, 12], n=[30, 22])
    >>> rv.t_ci(df.before, df.after, paired=True)     # Paired
    >>> rv.t_ci("spend ~ group", data=df)             # Two-sample (Welch)
    Two-Sample t Confidence Interval (Welch)
    =======================================================
    Difference          : Control - Promo
    Mean Difference     : 1.3024
    Margin of Error     : 3.6144
    95% CI              : (-2.3120, 4.9168)
    =======================================================

    >>> # Return dictionary for programmatic use
    >>> results = rv.t_ci(df.spend, return_dict=True)
    >>> results['lower'], results['upper']
    """
    check_level(level)
    q = _t_setup(_get_sample(x, formula), y, data, xbar, s, n, paired, equal_var)

    estimate = q['estimate']
    margin = t_dist.ppf((1 + level) / 2, q['df']) * q['std_error']
    lower, upper = estimate - margin, estimate + margin

    if not return_dict:
        if q['dropped'] is not None:
            print(q['dropped'])
        print(f"{q['design']} t Confidence Interval{q['variances']}")
        print("=======================================================")
        if q['difference'] is not None:
            print(f"Difference          : {q['difference']}")
            print(f"Mean Difference     : {estimate:.4f}")
        else:
            print(f"Sample Mean         : {estimate:.4f}")
        print(f"Margin of Error     : {margin:.4f}")
        print(f"{f'{100 * level:g}% CI':<20}: ({lower:.4f}, {upper:.4f})")
        print("=======================================================")
    else:
        return {
            'estimate': estimate,
            'margin_of_error': margin,
            'lower': lower,
            'upper': upper,
            'std_error': q['std_error'],
            'df': q['df'],
            'level': level,
            **q['details']
        }


def z_ci(
    x: Any = None,
    y: Any = None,
    data: Optional[pd.DataFrame] = None,
    xbar: Any = None,
    sigma: Any = None,
    n: Any = None,
    paired: bool = False,
    level: float = 0.95,
    return_dict: bool = False,
    formula: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Calculate a z confidence interval for a mean or a difference in means
    with known population standard deviation.

    Parameters
    ----------
    x : array-like or str, optional
        A numeric sample, or a formula of the form 'response ~ group'. Omit
        when supplying summary statistics.
    y : array-like, optional
        A second numeric sample. Omit for a single mean.
    data : DataFrame, optional
        Dataframe containing the formula's columns.
    xbar : float or list, optional
        Sample mean, in place of x. Use a list of two for two samples.
    sigma : float or list
        Known population standard deviation. Required. For two samples, use a
        list in group order, or one value if it is the same for both. For
        paired data, the standard deviation of the differences.
    n : int or list, optional
        Sample size, used with xbar.
    paired : bool, default=False
        If True, use the mean of the differences x - y.
    level : float, default=0.95
        Confidence level.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.
    formula : str, optional
        A formula of the form 'response ~ group', as an alternative to
        supplying it as x.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with estimate,
        margin_of_error, lower, upper, std_error, and level, plus sample sizes
        and, where they apply, group labels and sample means.

    Notes
    -----
    - If sigma is unknown, use t_ci.
    - Differences are always first minus second. With a formula, groups are
      in sorted order, or in category order for a categorical column.
    - Missing values are dropped, and the number dropped is printed. Paired data drop incomplete pairs.

    Examples
    --------
    >>> import ravix as rv
    >>> rv.z_ci(df.spend, sigma=8)                      # One mean
    >>> rv.z_ci("spend ~ group", data=df, sigma=[8, 6])  # Two-sample
    >>> rv.z_ci(xbar=52, sigma=8, n=30)                 # Summary statistics
    One-Sample z Confidence Interval
    =======================================================
    Sample Mean         : 52.0000
    Margin of Error     : 2.8627
    95% CI              : (49.1373, 54.8627)
    =======================================================

    >>> # Return dictionary for programmatic use
    >>> results = rv.z_ci(df.spend, sigma=8, return_dict=True)
    >>> results['lower'], results['upper']
    """
    check_level(level)
    q = _z_setup(_get_sample(x, formula), y, data, xbar, sigma, n, paired, "ci")

    estimate = q['estimate']
    margin = norm.ppf((1 + level) / 2) * q['std_error']
    lower, upper = estimate - margin, estimate + margin

    if not return_dict:
        if q['dropped'] is not None:
            print(q['dropped'])
        print(f"{q['design']} z Confidence Interval")
        print("=======================================================")
        if q['difference'] is not None:
            print(f"Difference          : {q['difference']}")
            print(f"Mean Difference     : {estimate:.4f}")
        else:
            print(f"Sample Mean         : {estimate:.4f}")
        print(f"Margin of Error     : {margin:.4f}")
        print(f"{f'{100 * level:g}% CI':<20}: ({lower:.4f}, {upper:.4f})")
        print("=======================================================")
    else:
        return {
            'estimate': estimate,
            'margin_of_error': margin,
            'lower': lower,
            'upper': upper,
            'std_error': q['std_error'],
            'level': level,
            **q['details']
        }
