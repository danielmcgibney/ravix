from itertools import combinations
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

from ._utils import check_level, check_test_options, dropped_message, format_table
from .means import _split_groups


def _group_summary(formula: str, data: Any, equal_var: bool):
    """
    Sample size, mean, and standard deviation of each group, and the number of
    rows dropped due to missing values.
    """
    if not isinstance(formula, str):
        raise ValueError("Supply a formula and a dataframe: 'response ~ group', data=df.")
    samples, levels, response, group = _split_groups(formula, data)
    if len(levels) < 2:
        raise ValueError(f"'{group}' must have at least 2 groups; found {len(levels)}.")

    samples = [sample[~np.isnan(sample)] for sample in samples]
    minimum = 1 if equal_var else 2
    for sample, level in zip(samples, levels):
        if len(sample) < minimum:
            raise ValueError(f"Group '{level}' needs at least {minimum} non-missing "
                             f"observation(s) of '{response}'.")
    groups = pd.DataFrame({
        'n': [len(sample) for sample in samples],
        'mean': [sample.mean() for sample in samples],
        'sd': [sample.std(ddof=1) if len(sample) > 1 else np.nan for sample in samples],
    }, index=pd.Index(levels, name=group))
    if groups['n'].sum() <= len(groups):
        raise ValueError("At least one group needs 2 or more observations.")
    return groups, len(data) - int(groups['n'].sum())


def _pooled_variance(groups: pd.DataFrame):
    """Mean square error and its degrees of freedom."""
    df = int(groups['n'].sum() - len(groups))
    return ((groups['n'] - 1) * groups['sd'] ** 2).sum() / df, df


def _check_variation(std_error, groups: pd.DataFrame, subject: str) -> None:
    # Constant data can leave a tiny rounding error rather than an exact zero
    if np.min(std_error) <= 1e-14 * np.abs(groups['mean']).max():
        raise ValueError(f"{subject} no variation, so the procedure is undefined.")


def anova_test(
    formula: str,
    data: Optional[pd.DataFrame] = None,
    equal_var: bool = False,
    alpha: float = 0.05,
    return_dict: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Perform a one-way ANOVA to compare the means of two or more groups.

    Parameters
    ----------
    formula : str
        A formula of the form 'response ~ group'.
    data : DataFrame
        Dataframe containing the formula's columns.
    equal_var : bool, default=False
        If False, use Welch's ANOVA, which does not assume equal population
        variances. If True, use the classical F-test, which does.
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
        df1, df2, alpha, and groups, a dataframe with the sample size (n),
        mean, and standard deviation (sd) of each group.

    Notes
    -----
    - H0 is that all population means are equal.
    - Welch's ANOVA is the default, as in t_test. With two groups, the F
      statistic is the square of the t statistic.
    - Groups are in sorted order, or in category order for a categorical column.
    - Rows with missing values are dropped, and the number dropped is printed.
    - To see which means differ, use tukey.

    Examples
    --------
    >>> import ravix
    >>> df = ravix.get_data("marketing_strategies.csv")
    >>> ravix.anova_test("Revenue ~ Strategy", data=df)
    One-Way ANOVA (Welch)
    =======================================================
    Strategy                    n         Mean    Std. Dev.
    A                          36  114783.3889   82772.8145
    B                          36  140841.1111  123030.2533
    C                          35   46320.6286   20559.1144
    D                          35   75467.6286    9042.8406
    -------------------------------------------------------
    Test Statistic      : 26.2921
    df                  : 3, 64.13
    p-value             : 3.3e-11
    Result              : Reject H0 (p < 0.05)
    =======================================================

    >>> # Classical F-test
    >>> ravix.anova_test("Revenue ~ Strategy", data=df, equal_var=True)
    """
    check_test_options("two-sided", alpha)
    groups, dropped = _group_summary(formula, data, equal_var)
    n, mean, k = groups['n'], groups['mean'], len(groups)

    df1 = k - 1
    if equal_var:
        title = "One-Way ANOVA (Equal Variances)"
        mse, df2 = _pooled_variance(groups)
        _check_variation(np.sqrt(mse), groups, "The data have")
        grand_mean = (n * mean).sum() / n.sum()
        statistic = (n * (mean - grand_mean) ** 2).sum() / df1 / mse
    else:
        title = "One-Way ANOVA (Welch)"
        _check_variation(groups['sd'], groups, "At least one group has")
        weight = n / groups['sd'] ** 2
        share = weight / weight.sum()
        spread = ((1 - share) ** 2 / (n - 1)).sum()
        between = (weight * (mean - (share * mean).sum()) ** 2).sum() / df1
        statistic = between / (1 + 2 * (k - 2) / (k ** 2 - 1) * spread)
        df2 = (k ** 2 - 1) / (3 * spread)
    p_value = f_dist.sf(statistic, df1, df2)

    # Determine the result based on significance level
    result = f'Reject H0 (p < {alpha})' if p_value < alpha else f'Fail to reject H0 (p >= {alpha})'

    if not return_dict:
        rows = [[str(level), str(row.n), f"{row.mean:.4f}", f"{row.sd:.4f}"]
                for level, row in zip(groups.index, groups.itertuples())]
        table = format_table([groups.index.name, "n", "Mean", "Std. Dev."], rows)
        if dropped:
            print(dropped_message(dropped))
        print(title)
        print("=" * len(table[0]))
        print("\n".join(table))
        print("-" * len(table[0]))
        print(f"Test Statistic      : {statistic:.4f}")
        print(f"df                  : {df1}, {df2:.2f}".removesuffix(".00"))
        print(f"p-value             : {p_value:.4g}")
        print(f"Result              : {result}")
        print("=" * len(table[0]))
    else:
        return {
            'test_statistic': statistic,
            'p_value': p_value,
            'df1': df1,
            'df2': df2,
            'alpha': alpha,
            'groups': groups
        }


def tukey(
    formula: str,
    data: Optional[pd.DataFrame] = None,
    equal_var: bool = False,
    level: float = 0.95,
    return_dict: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Compare the means of every pair of groups, adjusting for the number of
    comparisons.

    Parameters
    ----------
    formula : str
        A formula of the form 'response ~ group'.
    data : DataFrame
        Dataframe containing the formula's columns.
    equal_var : bool, default=False
        If False, use the Games-Howell method, which does not assume equal
        population variances. If True, use Tukey's HSD, which does.
    level : float, default=0.95
        Confidence level for the whole set of intervals.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with method, level, and
        comparisons, a dataframe with group1, group2, difference, lower,
        upper, and p_value for each pair.

    Notes
    -----
    - Differences are always first minus second. Groups are in sorted order,
      or in category order for a categorical column.
    - The p-values are adjusted, so compare each one with alpha directly.
    - With unequal sample sizes, Tukey's HSD is the Tukey-Kramer method.
    - Rows with missing values are dropped, and the number dropped is printed.
    - Requires SciPy 1.7 or later.

    Examples
    --------
    >>> import ravix
    >>> df = ravix.get_data("marketing_strategies.csv")
    >>> ravix.tukey("Revenue ~ Strategy", data=df)                    # Games-Howell
    >>> ravix.tukey("Revenue ~ Strategy", data=df, equal_var=True)    # Tukey HSD
    """
    try:
        from scipy.stats import studentized_range
    except ImportError:
        raise ImportError("tukey() requires SciPy 1.7 or later.") from None

    check_level(level)
    groups, dropped = _group_summary(formula, data, equal_var)
    method = "Tukey HSD" if equal_var else "Games-Howell"
    first, second = np.array(list(combinations(range(len(groups)), 2))).T
    n, mean, sd = (groups[column].to_numpy(dtype=float) for column in ('n', 'mean', 'sd'))

    if equal_var:
        mse, df = _pooled_variance(groups)
        std_error = np.sqrt(mse / 2 * (1 / n[first] + 1 / n[second]))
    else:
        a, b = sd[first] ** 2 / n[first], sd[second] ** 2 / n[second]
        std_error = np.sqrt((a + b) / 2)
    _check_variation(std_error, groups, "At least one pair of groups has")
    if not equal_var:
        df = (a + b) ** 2 / (a ** 2 / (n[first] - 1) + b ** 2 / (n[second] - 1))

    difference = mean[first] - mean[second]
    p_value = studentized_range.sf(np.abs(difference) / std_error, len(groups), df)
    margin = studentized_range.ppf(level, len(groups), df) * std_error
    comparisons = pd.DataFrame({
        'group1': groups.index[first],
        'group2': groups.index[second],
        'difference': difference,
        'lower': difference - margin,
        'upper': difference + margin,
        'p_value': np.clip(p_value, 0, 1),    # numerical integration can stray past 0
    })

    if not return_dict:
        interval = f"{100 * level:g}% CI"
        header = [groups.index.name, "Difference", f"{interval} Lower", f"{interval} Upper",
                  "Adj. p-value"]
        rows = [[f"{row.group1} - {row.group2}", f"{row.difference:.4f}", f"{row.lower:.4f}",
                 f"{row.upper:.4f}",
                 "< 0.0001" if row.p_value < 0.0001 else f"{row.p_value:.4f}"]
                for row in comparisons.itertuples()]
        table = format_table(header, rows)
        if dropped:
            print(dropped_message(dropped))
        print(f"Pairwise Comparisons ({method})")
        print("=" * len(table[0]))
        print("\n".join(table))
        print("=" * len(table[0]))
    else:
        return {
            'method': method,
            'level': level,
            'comparisons': comparisons
        }
