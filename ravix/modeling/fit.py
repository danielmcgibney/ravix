from .parse_formula import parse_formula
import statsmodels.api as sm
import pandas as pd
import numpy as np
from .predict import predict
from .summary import summary as summary_function
from typing import Union, Optional


def _check_logistic_response(Y):
    """
    Require a 0/1 response containing both outcomes, with no missing or
    infinite values, for logistic regression (booleans count as 0/1).

    statsmodels does not reject other codings: a response coded {0, 2},
    {1, 2} or {-1, 1} fits without error but returns coefficients around
    1e15 and probabilities of exactly 0 or 1. Proportions are rejected too:
    logistic() promises a binary response, one 0/1 outcome per row.
    """
    if isinstance(Y, pd.DataFrame):
        name = Y.columns[0] if Y.shape[1] == 1 else "response"
    else:
        name = getattr(Y, "name", None) or "response"
    try:
        y = np.asarray(Y, dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValueError(
            f"Response variable '{name}' must be coded 0/1 for logistic regression."
        ) from None
    if np.isnan(y).any():
        raise ValueError(
            f"Response variable '{name}' contains missing values (NaN) "
            f"that must be handled before fitting."
        )
    if np.isinf(y).any():
        raise ValueError(f"Response variable '{name}' contains infinite values.")
    values = np.unique(y)
    if np.isin(values, [0.0, 1.0]).all():
        if len(values) < 2:
            # A single outcome still "converges" (intercept near +/-25) but
            # there is nothing to model
            raise ValueError(
                f"Response variable '{name}' must contain both 0 and 1 for logistic "
                f"regression; found only {values[0]:g}. Both outcomes must appear "
                f"in the data."
            )
        return

    shown = ", ".join(f"{v:g}" for v in values[:6]) + (", ..." if len(values) > 6 else "")
    if values.min() >= 0 and values.max() <= 1:
        # Checked before the two-value case: {0.2, 0.8} is proportions, not codes
        hint = "Proportions are not supported: logistic() needs one 0/1 outcome per row."
    elif len(values) == 2:
        hint = (f"Recode it, e.g. (df['{name}'] == {values[1]:g}).astype(int) to model "
                f"P({name} = {values[1]:g}), or convert it to text to model the level "
                f"that sorts last.")
    else:
        hint = "Recode it to 0/1 first."
    raise ValueError(
        f"Response variable '{name}' must be coded 0/1 for logistic regression; "
        f"found values {{{shown}}}. {hint}"
    )


def _binary_levels_error(name, levels):
    """Error for a text/categorical logistic response without exactly two levels."""
    shown = levels[:10] + (["..."] if len(levels) > 10 else [])
    if len(levels) < 2:
        return ValueError(
            f"Response variable '{name}' must have two categories for logistic "
            f"regression; found only {len(levels)}: {shown}. Both outcomes must "
            f"appear in the data."
        )
    return ValueError(
        f"Response variable '{name}' must have exactly two categories for logistic "
        f"regression; found {len(levels)}: {shown}. Combine them into two first, "
        f"e.g. df['{name}'] == {levels[-1]!r} to model P({name} = {levels[-1]!r}) "
        f"against all other categories."
    )


def _fit_matrices(Y, X, method: str, **kwargs):
    """
    Fit statistical models from Y and X matrices.

    Internal function used by stepwise and bsr when matrices are already parsed.
    """
    if method == "ols":
        fitted = sm.OLS(Y, X, **kwargs).fit()

    elif method == "logistic":
        # Checked here rather than in _fit_model so that every logistic fit,
        # including the matrices stepwise()/bsr() pass in, is covered
        _check_logistic_response(Y)
        fitted = sm.GLM(Y, X, family=sm.families.Binomial(), **kwargs).fit()
    
    elif method == "poisson":
        fitted = sm.GLM(Y, X, family=sm.families.Poisson(), **kwargs).fit()
    
    elif method == "glm":
        # For advanced users who want to specify family themselves
        fitted = sm.GLM(Y, X, **kwargs).fit()
    
    else:
        raise ValueError(
            f"Unknown method '{method}'. Supported methods: 'ols', 'logistic', 'poisson', 'glm'"
        )

    
    # Add metadata
    fitted.model_type = method
    original_summary = fitted.summary
    fitted._statsmodels_predict = fitted.predict
    
    def predict_wrapper(newdata=None, *args, **kwargs):
        """
        Make predictions on new data, optionally with confidence or prediction intervals.
        
        Parameters
        ----------
        newdata : DataFrame, optional
            New data for predictions. If None, returns fitted values.
        *args, **kwargs
            Additional prediction options passed to ``ravix.predict`` such as
            ``interval``, ``level``, and ``alpha``.
        
        Returns
        -------
        array-like or DataFrame
            Predicted values, or a three-column interval DataFrame when an
            interval is requested.
        
        Examples
        --------
        >>> predictions = model.predict(new_data)
        >>> fitted_values = model.predict()  # No new data
        >>> pi = model.predict(new_data, interval="prediction")
        
        See Also
        --------
        ravix.predict : Full documentation and advanced options
        """
        if newdata is None and not args and not kwargs:
            return fitted._statsmodels_predict()
        return predict(fitted, newdata, *args, **kwargs)
    
    fitted.predict = predict_wrapper
    
    fitted._statsmodels_summary = original_summary
    
    def summary_wrapper(out='simple', alpha=None, level=None, format='text'):
        """
        Generate a formatted summary of the model.
        
        Parameters
        ----------
        out : str, default='simple'
            Output style: 'simple', 'statsmodels', 'r', 'stata',
            'coefficients', 'confint', 'anova', 'anova1', or, for logistic
            models, 'odds'
        alpha : float, optional
            Significance level for confidence intervals (0 < alpha < 1). If
            neither alpha nor level is specified, the default significance
            level is 0.05. If both are specified, level takes precedence.
        level : float, optional
            Confidence level for confidence intervals (0 < level < 1). If
            neither alpha nor level is specified, the default confidence
            level is 0.95. If both are specified, a warning is issued and
            level takes precedence.
        format : str, default='text'
            Output: 'text', 'latex', or 'df'
        
        Examples
        --------
        >>> model.summary()  # Simple format
        >>> model.summary(out='r', format='latex')  # R-style LaTeX
        >>> df = model.summary(out='coefficients', format='df')
        >>> model.summary(out='coefficients', level=0.99)  # 99% CI
        
        See Also
        --------
        ravix.summary : Full documentation of all output formats
        """
        return summary_function(fitted, out=out, alpha=alpha, level=level, format=format)
    
    fitted.summary = summary_wrapper
    
    return fitted


def _fit_model(formula: str, data: Optional[pd.DataFrame], method: str, **kwargs):
    """
    Fit statistical models from formulas.
    
    Internal function that parses formulas and delegates to _fit_matrices.
    """
    
    # Parse formula (parse_formula handles None data by looking at environment)
    # categorical_levels is populated as a side effect for any categorical
    # predictor, capturing the exact categories/order used for dummy
    # encoding -- stored on the fitted model below so predict() can
    # reconstruct identical dummy columns from a partial slice of new data.
    categorical_levels = {}
    # Incomplete rows are dropped here, except that logistic() raises an error
    # for a missing response.
    Y_out, X_out = parse_formula(formula, data, categorical_levels=categorical_levels,
                                 drop_missing=True, require_response=method == "logistic")
    Y_name = Y_out.name
    
    # Ensure Y_out is a Series and retains its name
    if isinstance(Y_out, pd.DataFrame):
        if Y_out.shape[1] == 1:
            Y_out = Y_out.iloc[:, 0]
        else:
            raise ValueError("Response variable must be a single column.")
    elif not isinstance(Y_out, pd.Series):
        Y_out = pd.Series(Y_out, name=Y_name)
    
    # Ensure X_out is a DataFrame
    if isinstance(X_out, pd.Series):
        X_out = X_out.to_frame()
    
    if X_out.empty:
        raise ValueError("No predictor variables found in the formula.")
    
    # Convert X to numeric
    X_out = X_out.apply(pd.to_numeric, errors='coerce')
    
    if X_out.isna().any().any():
        nan_cols = X_out.columns[X_out.isna().any()].tolist()
        raise ValueError(
            f"Predictor variables {nan_cols} contain non-numeric values "
            f"that cannot be converted to numbers."
        )
    
    X_out = X_out.astype(np.float64)
    
    # Method-specific Y processing
    response_event = None
    response_levels = None
    if method == "ols":
        # Convert Y to numeric
        Y_out = pd.to_numeric(Y_out, errors='coerce')
        
        if Y_out.isna().any():
            raise ValueError(
                f"Response variable '{Y_name}' contains non-numeric values "
                f"that cannot be converted to numbers."
            )
    
    elif method == "logistic":
        # Handle categorical/binary response
        if not pd.api.types.is_numeric_dtype(Y_out):
            if isinstance(Y_out.dtype, pd.CategoricalDtype):
                # Count observed levels only: a categorical filtered down to two
                # levels keeps its unused categories, which get_dummies() would
                # otherwise turn into extra columns and reject as non-binary
                Y_out = Y_out.cat.remove_unused_categories()
            # Same level order get_dummies() uses: sorted, or category order
            levels = list(pd.Categorical(Y_out).categories)
            if len(levels) != 2:
                raise _binary_levels_error(Y_name, levels)
            Y_out = pd.get_dummies(Y_out, drop_first=True)
            # The kept dummy is the level modeled as 1: the last in sorted
            # order (or the last category of a categorical). Recorded so
            # summary() can say which probability the model estimates.
            response_event = (Y_name, Y_out.columns[0])
            response_levels = (Y_name, tuple(levels))
            Y_out = Y_out.iloc[:, 0]
        else:
            Y_out = pd.to_numeric(Y_out, errors='coerce')
        
        if Y_out.isna().any():
            raise ValueError(
                f"Response variable '{Y_name}' contains missing values (NaN) "
                f"that must be handled before fitting."
            )
    
    elif method == "poisson":
        # Convert Y to numeric for count data
        Y_out = pd.to_numeric(Y_out, errors='coerce')
        
        if Y_out.isna().any():
            raise ValueError(
                f"Response variable '{Y_name}' contains non-numeric values "
                f"that cannot be converted to numbers."
            )
    
    else:
        raise ValueError(
            f"Unknown method '{method}'. Supported methods: 'ols', 'logistic', 'poisson'"
        )
    
    # Use direct mode to fit
    fitted = _fit_matrices(Y_out, X_out, method, **kwargs)
    
    # Add formula metadata (not added by _fit_matrices)
    fitted.formula = formula
    fitted._categorical_levels = categorical_levels
    fitted._response_event = response_event
    fitted._response_levels = response_levels

    return fitted


def _build_selection_groups(actual_predictors, categorical_levels, group_categorical=False):
    """Build selectable predictor groups for stepwise and best-subsets selection.

    With ``group_categorical=False`` each design-matrix column is its own
    candidate, preserving Ravix's historical behavior. With
    ``group_categorical=True``, the dummy columns generated by each categorical
    main-effect predictor are treated as one candidate and enter/leave together.
    """
    if not group_categorical:
        return {predictor: [predictor] for predictor in actual_predictors}

    predictor_set = set(actual_predictors)
    groups = {}
    consumed = set()

    for var, levels in categorical_levels.items():
        dummy_cols = [f"{var}_{level}" for level in levels[1:]]
        if dummy_cols and all(col in predictor_set for col in dummy_cols):
            groups[var] = dummy_cols
            consumed.update(dummy_cols)

    for predictor in actual_predictors:
        if predictor not in consumed:
            groups[predictor] = [predictor]

    return groups


def _attach_formula_if_reconstructible(model, response_term, categorical_levels):
    """
    Attach `.formula` and `._categorical_levels` to a model built via
    `_fit_matrices` directly (bsr, stepwise) from a specific column subset,
    so predict() can work on it exactly like an ols()/logistic()/poisson()
    model -- but only when that column subset can actually be reproduced by
    re-parsing a formula string.

    That reconstruction is only valid when, for every categorical variable
    involved, either ALL of its dummy columns are present in the selected
    subset or NONE are. With the default ungrouped selection, bsr/stepwise can
    produce models with only *some* of a categorical variable's levels
    included; group_categorical=True prevents that for categorical main effects.
    Interaction
    terms are excluded from reconstruction for the same reason, conservatively.

    When reconstruction isn't possible, no `.formula` is attached and
    `model._predict_unsupported_reason` is set to a specific, actionable
    explanation instead of leaving predict() to fail with a bare
    AttributeError.

    Returns True if formula support was attached, False otherwise.
    """
    selected = list(model.model.exog_names)
    non_intercept = [c for c in selected if c not in ('Intercept', 'const')]
    has_intercept = any(c in selected for c in ('Intercept', 'const'))

    if any(':' in c for c in non_intercept):
        model._predict_unsupported_reason = (
            "this model includes an interaction term, and predict() support "
            "for models built directly from a column subset (bsr/stepwise) "
            "doesn't yet cover interactions."
        )
        return False

    terms = []
    consumed_categoricals = set()

    for col in non_intercept:
        matched_var = None
        for var, levels in categorical_levels.items():
            dummy_names = {f"{var}_{lvl}" for lvl in levels[1:]}  # levels[0] is the dropped baseline
            if col in dummy_names:
                matched_var = var
                break

        if matched_var is not None:
            if matched_var in consumed_categoricals:
                continue
            expected = {f"{matched_var}_{lvl}" for lvl in categorical_levels[matched_var][1:]}
            if not expected.issubset(set(non_intercept)):
                missing = expected - set(non_intercept)
                model._predict_unsupported_reason = (
                    f"the selected predictors include only some levels of the categorical "
                    f"variable '{matched_var}' ({sorted(expected - missing)}, missing "
                    f"{sorted(missing)}) -- there is no formula that reproduces a partial "
                    f"selection of one variable's categories. Refit with ravix.ols() and an "
                    f"explicit formula if you need to predict from this subset."
                )
                return False
            terms.append(matched_var)
            consumed_categoricals.add(matched_var)
        else:
            terms.append(col)

    if not terms:
        model._predict_unsupported_reason = (
            "this is an intercept-only model, which predict() support for "
            "bsr/stepwise models doesn't yet cover."
        )
        return False

    rhs = " + ".join(terms)
    intercept_suffix = "" if has_intercept else " +0"
    model.formula = f"{response_term} ~ {rhs}{intercept_suffix}"
    model._categorical_levels = {
        var: levels for var, levels in categorical_levels.items() if var in consumed_categoricals
    }
    return True


def ols(formula: str, data: Optional[pd.DataFrame] = None, **kwargs) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Fit an ordinary least squares (OLS) regression model.
    
    OLS is used for modeling continuous numeric outcomes as a linear
    function of predictor variables.
    
    Parameters
    ----------
    formula : str
        Model formula specifying the relationship between variables.
        Format: 'response ~ predictor1 + predictor2 + ...'
        
        Examples:
        - 'price ~ sqft' (simple regression)
        - 'price ~ sqft + bedrooms' (multiple regression)
        - 'price ~ sqft + bedrooms + sqft:bedrooms' (with interaction)
        
    data : DataFrame, optional
        Dataset containing all variables referenced in the formula.
        All variables must be present as columns in this DataFrame.
        
        If not provided, ravix will attempt to find variables in the
        calling environment and build a DataFrame automatically.
        This allows R-style usage like:
        
        >>> x = [1, 2, 3, 4, 5]
        >>> y = [2, 4, 6, 8, 10]
        >>> model = ols('y ~ x')  # Finds x and y automatically!
    **kwargs
        Additional arguments passed to statsmodels.OLS
    
    Returns
    -------
    model : statsmodels RegressionResultsWrapper
        Fitted OLS model with the following enhancements:
        
        **Attributes:**
        - model.formula : str - the formula used to fit the model
        - model.model_type : str - 'ols'
        
        **Enhanced Methods:**
        - model.predict(newdata) - make predictions on new data
        - model.summary(out='simple', alpha=None, level=None, format='text') - custom summary outputs
        
        **Standard statsmodels methods:**
        - model.params : estimated coefficients
        - model.rsquared : R-squared value
        - model.conf_int() : confidence intervals
        - And many more...
    
    Raises
    ------
    ValueError
        If variables in the formula are not found in data, or if
        variables contain non-numeric values.
    
    Examples
    --------
    >>> import ravix
    >>> import pandas as pd
    >>> 
    >>> # Simple linear regression
    >>> houses = pd.DataFrame({
    ...     'price': [200, 250, 300, 350],
    ...     'sqft': [1000, 1200, 1500, 1800]
    ... })
    >>> model = ravix.ols('price ~ sqft', data=houses)
    >>> 
    >>> # View custom summary
    >>> model.summary()  # Simple format
    >>> model.summary(out='r')  # R-style format
    >>> model.summary(out='stata')  # STATA-style format
    >>> 
    >>> # Get summary as LaTeX or DataFrame
    >>> latex_output = model.summary(format='latex')
    >>> df_output = model.summary(out='coefficients', format='df')
    >>> 
    >>> # Make predictions on new data
    >>> new_houses = pd.DataFrame({'sqft': [1300], 'bedrooms': [3]})
    >>> predictions = model.predict(new_houses)
    
    Notes
    -----
    Rows with a missing value in any variable used in the formula are
    dropped, and the number dropped is printed.

    The response variable (left side of ~) must be numeric and continuous.
    For binary outcomes, use ravix.logistic() instead.
    For count data, use ravix.poisson() instead.
    
    See Also
    --------
    logistic : Logistic regression for binary outcomes
    poisson : Poisson regression for count data
    """
    return _fit_model(formula, data, method="ols", **kwargs)


def logistic(formula: str, data: Optional[pd.DataFrame] = None, **kwargs):
    """
    Fit a logistic regression model for binary outcomes.
    
    Logistic regression is used for modeling binary (yes/no, 0/1, True/False)
    outcomes as a function of predictor variables.
    
    Parameters
    ----------
    formula : str
        Model formula specifying the relationship between variables.
        Format: 'response ~ predictor1 + predictor2 + ...'
        
        The response variable must be binary (two categories).
        
        Examples:
        - 'admitted ~ gpa' (simple logistic regression)
        - 'success ~ treatment + age' (multiple predictors)
        - 'churn ~ usage + tenure + usage:tenure' (with interaction)
        
    data : DataFrame, optional
        Dataset containing all variables referenced in the formula.
        The response variable can be:
        - Numeric binary (0/1); any other numeric coding, including
          {1, 2} and proportions, raises a ValueError
        - Boolean (True/False)
        - Categorical with two categories (will be converted to 0/1): the
          level that sorts last (or, for a pandas categorical, the last
          observed category) is modeled as 1, and summary() names it, e.g.
          "Modeling: P(Churn = 'Retained')". Unused categories of a pandas
          categorical are ignored.

        If not provided, ravix will attempt to find variables in the
        calling environment and build a DataFrame automatically.
    **kwargs
        Additional arguments passed to statsmodels.GLM
    
    Returns
    -------
    model : statsmodels GLMResultsWrapper
        Fitted logistic regression model with the following enhancements:
        
        **Attributes:**
        - model.formula : str - the formula used to fit the model
        - model.model_type : str - 'logistic'
        
        **Enhanced Methods:**
        - model.predict(newdata) - make predictions on new data
        - model.summary(out='simple', alpha=None, level=None, format='text') - custom summary outputs
        
        **Standard statsmodels methods:**
        - model.params : estimated coefficients (log-odds scale)
        - model.conf_int() : confidence intervals
        - And many more...
    
    Raises
    ------
    ValueError
        If the response variable is not binary or has missing values, if variables in the
        formula are not found in data, or if variables contain
        non-numeric values (for predictors).
    
    Examples
    --------
    >>> import ravix
    >>> import pandas as pd
    >>> 
    >>> # Binary outcome (0/1)
    >>> applications = pd.DataFrame({
    ...     'admitted': [0, 1, 1, 0, 1],
    ...     'gpa': [3.2, 3.8, 3.9, 2.9, 3.7],
    ...     'test_score': [1200, 1400, 1450, 1100, 1380]
    ... })
    >>> model = ravix.logistic('admitted ~ gpa + test_score', data=applications)
    >>> 
    >>> # View custom summary
    >>> model.summary()  # Simple format
    >>> model.summary(out='coefficients')  # Coefficient table only
    >>> 
    >>> # Get summary as DataFrame
    >>> coef_df = model.summary(out='coefficients', format='df')
    >>> 
    >>> # Categorical outcome (will be converted)
    >>> df = pd.DataFrame({
    ...     'success': ['yes', 'no', 'yes', 'yes', 'no'],
    ...     'treatment': [1, 0, 1, 1, 0]
    ... })
    >>> model = ravix.logistic('success ~ treatment', data=df)
    >>> 
    >>> # Make predictions on new data
    >>> new_data = pd.DataFrame({'gpa': [3.5], 'test_score': [1300]})
    >>> probabilities = model.predict(new_data)
    
    Notes
    -----
    - Rows with a missing predictor are dropped, and the number dropped is
      printed. A missing response raises an error.
    - Predicted values are probabilities (between 0 and 1)
    - Coefficients are on the log-odds scale
    - Use model.summary(out="odds") to get odds ratios
    - The response variable must have exactly two categories
    
    See Also
    --------
    ols : Linear regression for continuous outcomes
    poisson : Poisson regression for count data
    """
    return _fit_model(formula, data, method="logistic", **kwargs)


def poisson(formula: str, data: Optional[pd.DataFrame] = None, **kwargs):
    """
    Fit a Poisson regression model for count data.
    
    Poisson regression is used for modeling count outcomes (non-negative integers)
    as a function of predictor variables.
    
    Parameters
    ----------
    formula : str
        Model formula specifying the relationship between variables.
        Format: 'response ~ predictor1 + predictor2 + ...'
        
        The response variable should be count data (0, 1, 2, 3, ...).
        
        Examples:
        - 'num_claims ~ age' (simple Poisson regression)
        - 'visits ~ treatment + age' (multiple predictors)
        - 'accidents ~ traffic + weather + traffic:weather' (with interaction)
        
    data : DataFrame, optional
        Dataset containing all variables referenced in the formula.
        The response variable should be non-negative integer counts.
        
        If not provided, ravix will attempt to find variables in the
        calling environment and build a DataFrame automatically.
    **kwargs
        Additional arguments passed to statsmodels.GLM
    
    Returns
    -------
    model : statsmodels GLMResultsWrapper
        Fitted Poisson regression model with the following enhancements:
        
        **Attributes:**
        - model.formula : str - the formula used to fit the model
        - model.model_type : str - 'poisson'
        
        **Enhanced Methods:**
        - model.predict(newdata) - make predictions on new data
        - model.summary(out='simple', alpha=None, level=None, format='text') - custom summary outputs
        
        **Standard statsmodels methods:**
        - model.params : estimated coefficients (log scale)
        - model.conf_int() : confidence intervals
        - And many more...
    
    Raises
    ------
    ValueError
        If variables in the formula are not found in data, or if
        variables contain non-numeric values.
    
    Examples
    --------
    >>> import ravix
    >>> import pandas as pd
    >>> 
    >>> # Count outcome
    >>> insurance = pd.DataFrame({
    ...     'num_claims': [0, 1, 2, 0, 3],
    ...     'age': [25, 35, 45, 30, 50],
    ...     'risk_score': [2, 3, 5, 2, 6]
    ... })
    >>> model = ravix.poisson('num_claims ~ age + risk_score', data=insurance)
    >>> 
    >>> # View custom summary
    >>> model.summary()  # Simple format
    >>> model.summary(out='coefficients', format='df')  # Get as DataFrame
    >>> 
    >>> # Make predictions on new data
    >>> new_data = pd.DataFrame({'age': [40], 'risk_score': [4]})
    >>> predicted_counts = model.predict(new_data)
    
    Notes
    -----
    - Rows with a missing value in any variable used in the formula are
      dropped, and the number dropped is printed.
    - Predicted values are expected counts (can be non-integer)
    - Coefficients are on the log scale
    - Use np.exp(model.params) to get multiplicative effects
    - The response variable should be non-negative counts
    
    See Also
    --------
    ols : Linear regression for continuous outcomes
    logistic : Logistic regression for binary outcomes
    """
    return _fit_model(formula, data, method="poisson", **kwargs)


def fit(formula: str, data: Optional[pd.DataFrame] = None, method: str = 'ols', **kwargs):
    """
    Generic interface for fitting statistical models.
    
    Parameters
    ----------
    formula : str
        Model formula: 'response ~ predictor1 + predictor2 + ...'
    data : DataFrame, optional
        Dataset containing the variables in the formula.
        If not provided, ravix will attempt to find variables in the
        calling environment and build a DataFrame automatically.
    method : str, default='ols'
        Model type: 'ols', 'logistic', or 'poisson'
    **kwargs
        Additional arguments passed to statsmodels
    
    Returns
    -------
    model : statsmodels model
        Fitted model
    
    Notes
    -----
    For typical use, ols(), logistic(), or poisson() are recommended for clarity.
    This function is useful for programmatic model selection.
    
    Examples
    --------
    >>> # These are equivalent:
    >>> model1 = ravix.ols('price ~ sqft', data=houses)
    >>> model2 = ravix.fit('price ~ sqft', data=houses, method='ols')
    
    See Also
    --------
    ols : Linear regression
    logistic : Logistic regression
    poisson : Poisson regression
    """
    return _fit_model(formula, data, method=method, **kwargs)
