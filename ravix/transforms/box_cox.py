import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brent, brentq
from scipy.special import boxcox
from scipy.stats import chi2
from typing import Tuple, Optional

from ravix.plots._utils import _is_logistic, _is_poisson


def _profile_log_likelihood(y, X):
    """
    Function that gives the log-likelihood of a Box-Cox parameter for a
    regression of the transformed y on X, maximized over the coefficients and
    the error variance.
    """
    n = len(y)
    # Dividing by the geometric mean keeps the transformed values comparable
    # in size, and accurate, at every lambda
    log_mean = np.log(y).mean()
    scaled = np.exp(np.log(y) - log_mean)

    # Orthonormal basis for the columns of X, which can be collinear
    U, singular, _ = np.linalg.svd(X, full_matrices=False)
    basis = U[:, singular > singular[0] * max(X.shape) * np.finfo(float).eps]

    def residual(values):
        return values - basis @ (basis.T @ values)

    # Without an intercept, dividing y by a constant would change the fit
    has_intercept = np.abs(residual(np.ones(n))).max() < 1e-8

    def log_likelihood(lmbda):
        with np.errstate(over="ignore", invalid="ignore"):
            z = boxcox(scaled, lmbda)
            if not has_intercept:
                z = z - boxcox(np.exp(-log_mean), lmbda)
            sse = max(np.sum(residual(z) ** 2), np.finfo(float).tiny)
        return -n / 2 * np.log(sse / n) - n * log_mean

    return log_likelihood


def _confidence_limit(log_likelihood, best, cutoff, direction):
    """Where the log-likelihood falls to the cutoff on one side of its maximum."""
    step = 0.1
    # Written this way so that a NaN from an overflow also continues the search
    while not log_likelihood(best + direction * step) <= cutoff:
        step *= 2
        if step > 100:
            return direction * np.inf
    return brentq(lambda lmbda: log_likelihood(lmbda) - cutoff, best, best + direction * step)


def box_cox(
    model,
    color: str = "blue",
    lcolor: str = "red",
    title: str = "Log-Likelihood for Box-Cox Transformation",
    xlab: str = "Lambda",
    ylab: str = "Log-Likelihood",
    figsize: Tuple[float, float] = (10, 6),
    show: bool = True,
    **kwargs
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """
    Create a Box-Cox transformation plot showing optimal lambda and confidence interval.
    
    This function plots the log-likelihood function for different Box-Cox transformation
    parameters (lambda) and identifies the optimal transformation along with its 95%
    confidence interval. Useful for determining a power transformation of the
    response that makes the errors of the regression closer to normal, with
    constant variance.
    
    Parameters
    ----------
    model : object
        Fitted OLS regression model with model.endog containing the response variable.
        All response values must be positive.
    color : str, default="blue"
        Color for the log-likelihood curve and confidence interval lines.
    lcolor : str, default="red"
        Color for the optimal lambda line.
    title : str, default="Log-Likelihood for Box-Cox Transformation"
        Title for the plot.
    xlab : str, default="Lambda"
        X-axis label.
    ylab : str, default="Log-Likelihood"
        Y-axis label.
    figsize : tuple, default=(10, 6)
        Figure size as (width, height) in inches.
    show : bool, default=True
        Display plot immediately; if False, return (fig, ax) for manual control.
    **kwargs : dict
        Additional keyword arguments passed to plt.plot().
    
    Returns
    -------
    Optional[Tuple[plt.Figure, plt.Axes]]
        None if show=True, else (fig, ax) tuple

        WARNING: If show=False, caller is responsible for closing the figure
        to prevent memory leaks. Use plt.close(fig) when done.
    
    Examples
    --------
    >>> # Basic Box-Cox plot
    >>> model = pr.fit("price ~ age + mileage", data=cars)
    >>> box_cox(model)
    
    >>> # Custom colors
    >>> box_cox(model, color="green", lcolor="orange")
    
    >>> # Custom styling
    >>> box_cox(model, title="Box-Cox Transformation Analysis",
    ...         figsize=(12, 8), linewidth=2)
    
    Notes
    -----
    - Response variable must contain only positive values
    - Lambda = 1: No transformation
    - Lambda = 0: Log transformation
    - Lambda = 0.5: Square root transformation
    - Lambda = -1: Inverse transformation
    - Plot shows lambda range from -2 to 2 (typical range)
    - The likelihood is for the regression of the transformed response on the
      model's predictors, as in boxCox() in R's car package and boxcox() in MASS
    - Confidence interval calculated using chi-squared cutoff (1.92 for 95% CI)
    - If optimal lambda is outside [-2, 2], CI lines are not plotted
    
    Raises
    ------
    ValueError
        If response variable contains non-positive values, or is constant.
    TypeError
        If the model is a logistic or Poisson model. A Box-Cox transformation
        makes a response closer to normal, which those models do not assume.
    """
    if _is_logistic(model) or _is_poisson(model):
        kind = "logistic" if _is_logistic(model) else "Poisson"
        raise TypeError(
            "box_cox(model) finds a transformation that makes the response closer to normal, "
            f"which is not an assumption of {kind} regression. Do not transform the response."
        )

    # Font size settings
    TITLE_FONTSIZE = 14
    LABEL_FONTSIZE = 12
    TICK_FONTSIZE = 11
    LEGEND_FONTSIZE = 10
    
    # Extract response variable
    y = model.model.endog
    
    # Validate positive values
    if np.any(y <= 0):
        raise ValueError(
            "All values in the response variable must be positive for Box-Cox transformation. "
            "Consider adding a constant or using a different transformation."
        )
    
    if np.ptp(y) == 0:
        raise ValueError("The response variable is constant, so it cannot be transformed.")
    
    # Find the lambda with the largest log-likelihood
    log_likelihood = _profile_log_likelihood(np.asarray(y, dtype=float), model.model.exog)
    fitted_lambda = brent(lambda lmbda: -log_likelihood(lmbda), brack=(-2, 2))
    
    # Calculate confidence interval
    ci_cutoff = log_likelihood(fitted_lambda) - chi2.ppf(0.95, 1) / 2
    lambda_lower = _confidence_limit(log_likelihood, fitted_lambda, ci_cutoff, -1)
    lambda_upper = _confidence_limit(log_likelihood, fitted_lambda, ci_cutoff, 1)
    
    # Plot lambdas from -2 to 2
    plot_lambdas = np.linspace(-2, 2, 401)
    plot_log_likelihood = [log_likelihood(lmbda) for lmbda in plot_lambdas]
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Extract kwargs for plot
    plot_kwargs = {k: v for k, v in kwargs.items()}
    if 'color' not in plot_kwargs:
        plot_kwargs['color'] = color
    
    # Plot the log-likelihood curve
    plt.plot(plot_lambdas, plot_log_likelihood, 
            label='Log-Likelihood Function', **plot_kwargs)
    
    # Set axis limits
    plt.xlim([-2, 2])
    plt.ylim([min(plot_log_likelihood), 
              max(plot_log_likelihood) + 0.05 * (max(plot_log_likelihood) - min(plot_log_likelihood))])
    
    # Add vertical lines for lambda and CI if within range
    if -2 <= fitted_lambda <= 2:
        if np.isfinite(lambda_lower):
            plt.axvline(lambda_lower, color=color, linestyle='--', linewidth=1.5,
                       label=f'95% CI Lower: {lambda_lower:.4f}')
        plt.axvline(fitted_lambda, color=lcolor, linestyle='--', linewidth=2,
                   label=f'Best Lambda: {fitted_lambda:.4f}')
        if np.isfinite(lambda_upper):
            plt.axvline(lambda_upper, color=color, linestyle='--', linewidth=1.5,
                       label=f'95% CI Upper: {lambda_upper:.4f}')
    else:
        import warnings
        warnings.warn(
            f"The fitted lambda ({fitted_lambda:.4f}) is outside the typical range of -2 to 2. "
            f"Confidence interval lines not plotted.",
            UserWarning
        )
    
    # Set labels and title with font sizes
    plt.xlabel(xlab, fontsize=LABEL_FONTSIZE)
    plt.ylabel(ylab, fontsize=LABEL_FONTSIZE)
    plt.title(title, fontsize=TITLE_FONTSIZE, fontweight='bold')
    plt.legend(loc='lower right', fontsize=LEGEND_FONTSIZE, framealpha=0.9)
    plt.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig, ax
