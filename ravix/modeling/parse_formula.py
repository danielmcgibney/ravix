import numpy as np
import pandas as pd
import re
import inspect
from itertools import combinations, product

from ravix.stats._utils import dropped_message


class _Levels(list):
    """
    Categories of a predictor in dummy-encoding order. `observed` holds those
    that appear in the fitted rows; a pandas categorical can declare others.
    """

    def __init__(self, categories, observed):
        super().__init__(categories)
        self.observed = observed


def parse_formula(formula, data=None, drop_first=True, categorical_levels=None,
                  drop_missing=False, require_response=False):
    """
    Parse a formula string and return Y and X for regression modeling.
    
    Args:
        formula (str): Formula string like "Y ~ X1 + X2", "~ X1 + X2" (no response), or "Y" (no predictors)
        data (pd.DataFrame): DataFrame containing the variables
        drop_first (bool): Whether to drop first level of categorical variables
        categorical_levels (dict, optional): Dual-purpose channel for categorical
            dummy encoding. Pass an empty dict at fit time to have it populated
            with {var_name: [categories, in dummy-encoding order]} for every
            categorical predictor encountered. Pass a dict already containing a
            variable's categories (e.g. one captured at fit time) to force that
            variable's dummy encoding to use exactly those categories/order,
            regardless of which categories are present in `data` -- this is
            what lets predict() reproduce a fitted model's dummy columns from a
            partial slice of new data (e.g. a single new observation).
        drop_missing (bool): If True, drop rows with a missing value in any
            variable used in the formula, print how many were dropped, and raise
            an error if any infinite values remain. If False, all rows are kept, and a missing category is NaN in every
            dummy column.
        require_response (bool): With drop_missing=True, raise an error for a
            missing response rather than dropping the row.
        
    Returns:
        tuple: (Y, X) where:
            - Y is a pandas Series (or None if no response specified)
            - X is a pandas DataFrame (or None if no predictors specified)
    
    Examples:
        >>> data = pd.DataFrame({
        ...     'Y': [1, 2, 3, 4],
        ...     'X1': [1, 2, 3, 4],
        ...     'X2': ['A', 'B', 'A', 'B'],
        ...     'X3': [0.1, 0.2, 0.3, 0.4]
        ... })
        >>> Y, X = parse_formula("Y ~ .", data)
        >>> Y, X = parse_formula("Y ~ . - X3", data)
        >>> Y, X = parse_formula("Y ~ X1 + X2:X3", data)
        >>> Y, X = parse_formula("log(Y) ~ log(X1) + X2", data)
        >>> Y, X = parse_formula("inv(Y) ~ inv(X1) + X2", data)
        >>> Y, X = parse_formula("Y^2 ~ X1 + X2", data)
        >>> Y, X = parse_formula("Y**2 ~ X1**2 + X2", data)  # ** same as ^
        >>> Y, X = parse_formula("Followers^0.5 ~ Tweets", data)
        >>> Y, X = parse_formula("Likes^2 ~ Age^2 + PromoterA:Age^2 + PromoterA", data)
        >>> Y, X = parse_formula("Y ~ X1*X2", data)  # X1 + X2 + X1:X2
        >>> Y, X = parse_formula("~ X1 + X2", data)  # No response variable (Y is None)
        >>> Y, X = parse_formula("Y", data)  # No predictors (X is None)
    """
    if data is None:
        data = pd.DataFrame()
    
    data = data.copy()
    
    # Replace ** with ^ before processing
    formula = formula.replace('**', '^')
    formula = formula.replace(' ', '')
    
    # Check if tilde exists
    if '~' not in formula:
        # No tilde: formula specifies only Y, X is None
        response_var, resp_func, resp_power = _parse_response(formula)
        
        # Resolve external variables
        _resolve_external_variable(response_var, data)
        
        # Apply response transformation
        Y = _apply_response_transformation(response_var, resp_func, resp_power, data)
        X = None
        
        return Y, X
        
    # Tilde exists: parse normally
    response_part, predictors_part = formula.split('~', 1)
    
    # Handle blank response variable
    if response_part.strip() == '':
        Y = None
        response_var = None
    else:
        # Parse response variable (handle transformations including powers)
        response_var, resp_func, resp_power = _parse_response(response_part)
        
        # Resolve external variables
        _resolve_external_variable(response_var, data)
    
    # Parse predictors
    include_intercept, predictor_terms = _parse_predictors(predictors_part, data, response_var)
    
    # Drop incomplete rows before transforming or encoding, so that the result
    # is the same as if those rows had never been in the data
    if drop_missing:
        data = _drop_incomplete_rows(data, response_var, predictor_terms, require_response)
    
    # Apply response transformation
    if response_var is not None:
        Y = _apply_response_transformation(response_var, resp_func, resp_power, data)
    
    # Build design matrix
    X = _build_design_matrix(predictor_terms, include_intercept, data, response_var, drop_first, categorical_levels)
    
    return Y, X


def _term_variables(term):
    """Names of the variables used in a single formula term, such as log(X):Z^2."""
    if ':' in term:
        return [name for part in term.split(':') for name in _term_variables(part)]
    match = re.match(r'^(\w+)\((.+)\)$', term)
    if match:
        return _term_variables(match.group(2))
    match = re.match(r'^(\w+)\^\(?[\d\.]+\)?$', term)
    return [match.group(1) if match else term]


def _drop_incomplete_rows(data, response_var, predictor_terms, require_response):
    """
    Drop rows with a missing value in any variable the formula uses, and print
    how many were dropped. Raise an error for infinite values in the rest.
    """
    # Local names start with an underscore because _resolve_external_variable()
    # searches the local variables of its callers
    _names = [] if response_var is None else [response_var]
    for _term in predictor_terms:
        _names.extend(_term_variables(_term))
    _names = list(dict.fromkeys(_names))
    for _name in _names:
        _resolve_external_variable(_name, data)

    if require_response and data[response_var].isna().any():
        raise ValueError(
            f"Response variable '{response_var}' contains missing values (NaN) "
            f"that must be handled before fitting."
        )

    _missing = data[_names].isna().any(axis=1).to_numpy()
    _count = int(_missing.sum())
    if _count == 0:
        _check_finite(data[_names], "Variable")
        return data
    if _count == len(data):
        raise ValueError(
            "Every row has a missing value in at least one variable used in the formula."
        )
    data = data.loc[~_missing].copy()
    _check_finite(data[_names], "Variable")
    print(dropped_message(_count))
    return data


def _check_finite(data, label):
    """Raise an error that names the first numeric column with infinite values."""
    for name in data.columns:
        if (pd.api.types.is_numeric_dtype(data[name])
                and data[name].isin([np.inf, -np.inf]).any()):
            raise ValueError(
                f"{label} '{name}' contains infinite values. Correct them, or replace "
                f"them with NaN to drop those rows."
            )


def _parse_response(response_part):
    """Parse response variable, handling transformations including power transformations."""
    response_part = response_part.strip()
    
    # Check for power transformations first (e.g., "Y^2", "Y^0.5", "Y^(2)")
    exponent = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'
    power_match = re.fullmatch(
        rf'(\w+)\^(?:({exponent})|\(({exponent})\))', response_part
    )
    if power_match:
        var_name = power_match.group(1)
        power_str = power_match.group(3) if power_match.group(3) else power_match.group(2)
        power = float(power_str)
        return var_name, 'power', power
    if '^' in response_part:
        raise ValueError(
            f"Invalid response power expression '{response_part}'. "
            "Use a numeric exponent with balanced parentheses, e.g. Y^-1 or Y^(-1)."
        )
    
    # Check for function transformations (e.g., "log(Y)", "sqrt(Y)", "inv(Y)")
    func_match = re.match(r'^(\w+)\((\w+)\)$', response_part)
    if func_match:
        func_name, var_name = func_match.groups()
        # Normalize 'inv' to 'inverse'
        if func_name == 'inv':
            func_name = 'inverse'
        # Validate function name
        valid_functions = ['log', 'sqrt', 'inverse']
        if func_name not in valid_functions:
            raise ValueError(f"Unrecognized response transformation: '{func_name}'. Valid options are: {', '.join(valid_functions)} (or 'inv' for inverse)")
        return var_name, func_name, None
    
    # Simple variable name
    return response_part, None, None


def _parse_predictors(predictors_part, data, response_var):
    """Parse predictor part of formula."""
    predictors_part = predictors_part.strip()
    
    # Check for intercept exclusion
    include_intercept = True
    if '+0' in predictors_part or '-1' in predictors_part:
        include_intercept = False
        predictors_part = predictors_part.replace('+0', '').replace('-1', '')
    
    # Handle .^2 expansion (all variables + all pairwise interactions, NO self-interactions)
    if '.^2' in predictors_part:
        all_vars = [col for col in data.columns if col != response_var]
        # Add all variables
        expanded_terms = all_vars.copy()
        # Add all pairwise interactions (but not self-interactions)
        for i in range(len(all_vars)):
            for j in range(i + 1, len(all_vars)):
                expanded_terms.append(f'{all_vars[i]}:{all_vars[j]}')
        predictors_part = '+'.join(expanded_terms)
    
    # Tokenize into terms
    terms = _tokenize_formula(predictors_part)
    
    # Separate positive and negative terms
    positive_terms = []
    negative_terms = []
    
    for term in terms:
        if term.startswith('-'):
            negative_terms.append(term[1:])
        else:
            positive_terms.append(term)
    
    # Expand R-style * operator and dot notation in positive terms
    expanded_positive = []
    for term in positive_terms:
        if '*' in term:
            # R-style expansion: A*B means A + B + A:B
            expanded_positive.extend(_expand_star_notation(term))
        elif '.' in term:
            expanded_positive.extend(_expand_dot_notation(term, data, response_var))
        else:
            expanded_positive.append(term)
    
    # Expand dot notation in negative terms (for proper exclusion)
    expanded_negative = []
    for term in negative_terms:
        if '*' in term:
            # Expand * in negative terms too
            expanded_negative.extend(_expand_star_notation(term))
        elif '.' in term:
            expanded_negative.extend(_expand_dot_notation(term, data, response_var))
        else:
            expanded_negative.append(term)
    
    # Remove negative terms from positive terms
    final_terms = []
    for term in expanded_positive:
        if term not in expanded_negative:
            final_terms.append(term)
    
    return include_intercept, final_terms


def _expand_star_notation(term):
    """
    Expand R-style * notation. A*B means A + B + A:B
    A*B*C means A + B + C + A:B + A:C + B:C + A:B:C
    """
    # Split on * but preserve power operators (^)
    # We need to handle cases like A^2*B where we don't want to split A^2
    parts = term.split('*')
    
    expanded = []
    
    # Add all individual terms
    expanded.extend(parts)
    
    # Add all interactions (2-way, 3-way, etc.)
    for r in range(2, len(parts) + 1):
        for combo in combinations(parts, r):
            expanded.append(':'.join(combo))
    
    return expanded


def _tokenize_formula(formula_part):
    """Tokenize formula respecting parentheses and operators."""
    tokens = []
    current_token = ''
    paren_depth = 0
    
    i = 0
    while i < len(formula_part):
        char = formula_part[i]
        
        if char == '(':
            paren_depth += 1
            current_token += char
        elif char == ')':
            paren_depth -= 1
            current_token += char
        elif char == '+' and paren_depth == 0:
            if current_token.strip():
                tokens.append(current_token.strip())
            current_token = ''
        elif char == '-' and paren_depth == 0:
            # Check if this is a negative term or subtraction
            if current_token.strip():
                tokens.append(current_token.strip())
                current_token = '-'
            else:
                current_token = '-'
        else:
            current_token += char
        
        i += 1
    
    if current_token.strip():
        tokens.append(current_token.strip())
    
    return tokens


def _expand_dot_notation(term, data, response_var):
    """Expand dot notation to actual variable names."""
    available_vars = [col for col in data.columns if col != response_var]
    
    if term == '.':
        return available_vars
    elif ':' in term:
        # Handle interactions with dot
        parts = term.split(':')
        expanded_parts = []
        
        for part in parts:
            if part == '.':
                expanded_parts.append(available_vars)
            else:
                expanded_parts.append([part])
        
        # Generate all combinations
        interactions = []
        for combo in product(*expanded_parts):
            if len(set(combo)) == len(combo):  # No self-interactions
                interactions.append(':'.join(combo))
        
        return interactions
    else:
        return [term]


def _build_design_matrix(terms, include_intercept, data, response_var, drop_first, categorical_levels=None):
    """Build the design matrix from parsed terms."""
    X_dict = {}
    
    for term in terms:
        term_matrix = _evaluate_term(term, data, response_var, drop_first, categorical_levels)
        X_dict.update(term_matrix)
    
    X = pd.DataFrame(X_dict, index=data.index)
    
    if include_intercept:
        X.insert(0, 'Intercept', 1.0)
    
    return X


def _evaluate_term(term, data, response_var, drop_first, categorical_levels=None):
    """Evaluate a single term and return dictionary of columns."""
    term = term.strip()
    
    # Handle interactions first, then power transformations within each part
    if ':' in term:
        return _handle_interaction(term, data, response_var, drop_first, categorical_levels)
    
    # Handle power transformations for single variables
    # Updated regex to handle both X^2 and X^(2) formats
    power_match = re.match(r'^(\w+)\^(\(?([\d\.]+)\)?)$', term)
    if power_match:
        var_name = power_match.group(1)
        power_str = power_match.group(3) if power_match.group(3) else power_match.group(2)
        power = float(power_str)
        
        # Format power nicely (avoid .0 for integers)
        if power == int(power):
            power_display = str(int(power))
        else:
            power_display = str(power)
        
        _resolve_external_variable(var_name, data)
        base_matrix = _handle_variable(var_name, data, drop_first, categorical_levels)
        
        result = {}
        for col_name, col_values in base_matrix.items():
            # Validate for negative powers (division by zero)
            if power < 0 and (col_values == 0).any():
                invalid_indices = col_values[col_values == 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute {col_name}^{power}: found {n_invalid} zero value(s).\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out zero values from your data\n"
                    f"  - Add a small constant: ({col_name} + c)^{power}\n"
                    f"  - Use a different transformation"
                )
            # Validate for fractional powers (roots of negative numbers)
            elif 0 < power < 1 and (col_values < 0).any():
                invalid_indices = col_values[col_values < 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute {col_name}^{power}: found {n_invalid} negative value(s).\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out negative values from your data\n"
                    f"  - Take absolute value if appropriate\n"
                    f"  - Use a different transformation"
                )
            
            transformed = col_values ** power
            result[f'{col_name}^{power_display}'] = transformed
        
        return result
    
    # Handle function calls
    func_match = re.match(r'^(\w+)\((.+)\)$', term)
    if func_match:
        func_name, inner_term = func_match.groups()
        return _apply_function(func_name, inner_term, data, response_var, drop_first, categorical_levels)
    
    # Handle simple variable
    return _handle_variable(term, data, drop_first, categorical_levels)


def _handle_interaction(term, data, response_var, drop_first, categorical_levels=None):
    """Handle interaction terms like A:B or A:B:C, including power transformations."""
    parts = term.split(':')
    
    # Evaluate each part (which may include power transformations)
    part_matrices = []
    for part in parts:
        # Handle power transformations within interaction parts
        power_match = re.match(r'^(\w+)\^(\(?([\d\.]+)\)?)$', part)
        if power_match:
            var_name = power_match.group(1)
            power_str = power_match.group(3) if power_match.group(3) else power_match.group(2)
            power = float(power_str)
            
            # Format power nicely (avoid .0 for integers)
            if power == int(power):
                power_display = str(int(power))
            else:
                power_display = str(power)
            
            _resolve_external_variable(var_name, data)
            base_matrix = _handle_variable(var_name, data, drop_first, categorical_levels)
            
            # Apply power transformation with validation
            transformed_matrix = {}
            for col_name, col_values in base_matrix.items():
                # Validate for negative powers (division by zero)
                if power < 0 and (col_values == 0).any():
                    invalid_indices = col_values[col_values == 0].index.tolist()
                    n_invalid = len(invalid_indices)
                    sample_indices = invalid_indices[:5]
                    raise ValueError(
                        f"Cannot compute {col_name}^{power}: found {n_invalid} zero value(s).\n"
                        f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                        f"Suggestions:\n"
                        f"  - Filter out zero values from your data\n"
                        f"  - Add a small constant: ({col_name} + c)^{power}\n"
                        f"  - Use a different transformation"
                    )
                # Validate for fractional powers (roots of negative numbers)
                elif 0 < power < 1 and (col_values < 0).any():
                    invalid_indices = col_values[col_values < 0].index.tolist()
                    n_invalid = len(invalid_indices)
                    sample_indices = invalid_indices[:5]
                    raise ValueError(
                        f"Cannot compute {col_name}^{power}: found {n_invalid} negative value(s).\n"
                        f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                        f"Suggestions:\n"
                        f"  - Filter out negative values from your data\n"
                        f"  - Take absolute value if appropriate\n"
                        f"  - Use a different transformation"
                    )
                
                transformed = col_values ** power
                transformed_matrix[f'{col_name}^{power_display}'] = transformed
            
            part_matrices.append(transformed_matrix)
        else:
            _resolve_external_variable(part, data)
            part_matrix = _evaluate_term(part, data, response_var, drop_first, categorical_levels)
            part_matrices.append(part_matrix)
    
    # Compute interaction
    result = {}
    
    # Get all combinations of column names
    column_combinations = product(*[list(pm.keys()) for pm in part_matrices])
    
    for col_combo in column_combinations:
        # Create interaction column name
        interaction_name = ':'.join(col_combo)
        
        # Compute interaction values
        interaction_values = pd.Series(1.0, index=data.index)
        for i, col_name in enumerate(col_combo):
            interaction_values *= part_matrices[i][col_name]
        
        result[interaction_name] = interaction_values
    
    return result


def _apply_function(func_name, inner_term, data, response_var, drop_first, categorical_levels=None):
    """Apply transformation function to term."""
    # Normalize 'inv' to 'inverse'
    if func_name == 'inv':
        func_name = 'inverse'
    
    inner_matrix = _evaluate_term(inner_term, data, response_var, drop_first, categorical_levels)
    result = {}
    
    for col_name, col_values in inner_matrix.items():
        if func_name == 'log':
            if (col_values <= 0).any():
                invalid_indices = col_values[col_values <= 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute log({col_name}): found {n_invalid} value(s) <= 0.\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out non-positive values from your data\n"
                    f"  - Add a constant: log({col_name} + c)\n"
                    f"  - Use a different transformation"
                )
            transformed = np.log(col_values)
            result[f'log({col_name})'] = transformed
        elif func_name == 'sqrt':
            if (col_values < 0).any():
                invalid_indices = col_values[col_values < 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute sqrt({col_name}): found {n_invalid} negative value(s).\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out negative values from your data\n"
                    f"  - Take absolute value if appropriate\n"
                    f"  - Use a different transformation"
                )
            transformed = np.sqrt(col_values)
            result[f'sqrt({col_name})'] = transformed
        elif func_name == 'inverse':
            if (col_values == 0).any():
                invalid_indices = col_values[col_values == 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute inverse({col_name}): found {n_invalid} zero value(s).\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out zero values from your data\n"
                    f"  - Add a small constant: 1 / ({col_name} + c)\n"
                    f"  - Use a different transformation"
                )
            transformed = 1 / col_values
            result[f'inverse({col_name})'] = transformed
        elif func_name.startswith('pow__'):
            power = float(func_name.split('__')[1].replace('_', '.'))
            # Format power nicely (avoid .0 for integers)
            if power == int(power):
                power_display = str(int(power))
            else:
                power_display = str(power)
            transformed = col_values ** power
            result[f'{col_name}^{power_display}'] = transformed
        else:
            raise ValueError(f"Unknown function: {func_name}")
    
    return result


def _handle_variable(var_name, data, drop_first, categorical_levels=None):
    """Handle a single variable, creating dummies if categorical."""
    _resolve_external_variable(var_name, data)
    
    col = data[var_name]
    known_levels = (categorical_levels or {}).get(var_name)
    
    # A variable that was categorical when the model was fitted stays
    # categorical: new data with only missing categories has a numeric dtype
    if known_levels is not None or not pd.api.types.is_numeric_dtype(col):
        # Categorical/string variable (covers legacy object dtype, pandas
        # CategoricalDtype, and pandas >= 3.0's default StringDtype):
        missing = col.isna().to_numpy()
        if known_levels is not None:
            # predict()-mode: force this variable's categories (and their
            # order) to match what was recorded at fit time, so get_dummies
            # below produces every trained-on column -- as an all-zero column
            # where needed -- even if this slice of data (e.g. one new row)
            # doesn't contain every category.
            _check_categories(var_name, col, known_levels)
            # Keep the index: interactions are multiplied by row label
            col = pd.Series(pd.Categorical(col, categories=known_levels), index=col.index)
        elif categorical_levels is not None:
            # fit()-mode: record the categories in the exact order pandas
            # will use for dummy encoding (pd.Categorical(col).categories),
            # so predict() can reconstruct identical columns later from a
            # partial slice of new data.
            cat = pd.Categorical(col)
            observed = set(cat.dropna())
            categorical_levels[var_name] = _Levels(
                cat.categories, [level for level in cat.categories if level in observed]
            )
        # create dummy variables and ensure they're float type
        dummies = pd.get_dummies(col, prefix=var_name, drop_first=drop_first)
        # Convert to float to avoid boolean masking issues
        dummies = dummies.astype(float)
        # get_dummies() codes a missing category as 0 in every column, which
        # would make it the baseline category
        dummies.loc[missing] = np.nan
        return {col_name: dummies[col_name] for col_name in dummies.columns}
    else:
        # Numerical variable
        return {var_name: col}


def _check_categories(var_name, col, levels):
    """Raise an error for categories that were not in the data used for fitting."""
    valid = getattr(levels, 'observed', levels)
    unknown = [value for value in pd.unique(col.dropna()) if value not in valid]

    def quote(value):
        return f"'{value}'" if isinstance(value, str) else str(value)

    if unknown:
        noun = "an unknown category" if len(unknown) == 1 else "unknown categories"
        raise ValueError(
            f"Variable '{var_name}' contains {noun}: "
            f"{', '.join(quote(value) for value in unknown)}. "
            f"Valid categories: {', '.join(quote(value) for value in valid)}."
        )


def _resolve_external_variable(var_name, data):
    """Resolve variable from external scope if not in data."""
    if var_name not in data.columns:
        frame = inspect.currentframe()
        try:
            # Go up the call stack to find the variable
            for _ in range(10):  # Limit depth to avoid infinite loops
                frame = frame.f_back
                if frame is None:
                    break
                
                if var_name in frame.f_locals:
                    data[var_name] = frame.f_locals[var_name]
                    return
                elif var_name in frame.f_globals:
                    data[var_name] = frame.f_globals[var_name]
                    return
            
            raise KeyError(f"Variable '{var_name}' not found in data or external scope.")
        finally:
            del frame


def _apply_response_transformation(response_var, resp_func, resp_power, data):
    """Apply transformation to response variable."""
    Y = data[response_var]
    
    if resp_func == 'power':
        # Handle power transformations
        if resp_power < 0:
            # Negative powers involve division
            if (Y == 0).any():
                invalid_indices = Y[Y == 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute {response_var}^{resp_power}: found {n_invalid} zero value(s).\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out zero values from your data\n"
                    f"  - Add a small constant: ({response_var} + c)^{resp_power}\n"
                    f"  - Use a different transformation"
                )
        if not resp_power.is_integer():
            # Non-integer real powers require non-negative bases, regardless of sign.
            if (Y < 0).any():
                invalid_indices = Y[Y < 0].index.tolist()
                n_invalid = len(invalid_indices)
                sample_indices = invalid_indices[:5]
                raise ValueError(
                    f"Cannot compute {response_var}^{resp_power}: found {n_invalid} negative value(s).\n"
                    f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                    f"Suggestions:\n"
                    f"  - Filter out negative values from your data\n"
                    f"  - Take absolute value if appropriate\n"
                    f"  - Use a different transformation"
                )
        return Y ** resp_power
    elif resp_func == 'log':
        if (Y <= 0).any():
            invalid_indices = Y[Y <= 0].index.tolist()
            n_invalid = len(invalid_indices)
            sample_indices = invalid_indices[:5]
            raise ValueError(
                f"Cannot compute log({response_var}): found {n_invalid} value(s) <= 0.\n"
                f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                f"Suggestions:\n"
                f"  - Filter out non-positive values from your data\n"
                f"  - Add a constant: log({response_var} + c)\n"
                f"  - Use a different transformation"
            )
        return np.log(Y)
    elif resp_func == 'sqrt':
        if (Y < 0).any():
            invalid_indices = Y[Y < 0].index.tolist()
            n_invalid = len(invalid_indices)
            sample_indices = invalid_indices[:5]
            raise ValueError(
                f"Cannot compute sqrt({response_var}): found {n_invalid} negative value(s).\n"
                f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                f"Suggestions:\n"
                f"  - Filter out negative values from your data\n"
                f"  - Take absolute value if appropriate\n"
                f"  - Use a different transformation"
            )
        return np.sqrt(Y)
    elif resp_func == 'inverse':
        if (Y == 0).any():
            invalid_indices = Y[Y == 0].index.tolist()
            n_invalid = len(invalid_indices)
            sample_indices = invalid_indices[:5]
            raise ValueError(
                f"Cannot compute inverse({response_var}): found {n_invalid} zero value(s).\n"
                f"Sample indices: {sample_indices}{'...' if n_invalid > 5 else ''}\n"
                f"Suggestions:\n"
                f"  - Filter out zero values from your data\n"
                f"  - Add a small constant: 1 / ({response_var} + c)\n"
                f"  - Use a different transformation"
            )
        return 1 / Y
    else:
        return Y
