from typing import Any, Optional, Tuple

import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve

from ravix.modeling.confusion import _get_outcomes
from ravix.plots._theme import _resolve_figsize, get_theme


def roc(model: Any, show: bool = True) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """
    Plot the ROC curve of a logistic model, and display the area under the
    curve (AUC).

    Parameters
    ----------
    model : Ravix logistic regression model (fitted)
        A model fitted with logistic(), or selected by bsr() or stepwise()
        with method="logistic".
    show : bool, default=True
        Display plot immediately; if False, return (fig, ax) for manual control.

    Returns
    -------
    Optional[Tuple[plt.Figure, plt.Axes]]
        None if show=True, else (fig, ax) tuple

        WARNING: If show=False, caller is responsible for closing the figure
        to prevent memory leaks. Use plt.close(fig) when done.

    Notes
    -----
    - The curve shows sensitivity and 1 - specificity at every cutoff.
    - The AUC is the probability that a randomly chosen 1 has a higher
      predicted probability than a randomly chosen 0. A model with no
      predictive value has an AUC of 0.5, shown by the dashed line.
    - The model is evaluated on the data used to fit it.

    Examples
    --------
    >>> import ravix
    >>> df = ravix.get_data("salary_churn.csv")
    >>> ravix.roc(ravix.logistic("Churn ~ Salary", data=df))
    """
    actual, probability, _, _ = _get_outcomes(model, "roc")
    false_positive_rate, sensitivity, _ = roc_curve(actual, probability)
    area = auc(false_positive_rate, sensitivity)

    theme = get_theme()
    fig, ax = plt.subplots(figsize=_resolve_figsize(None))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.plot(false_positive_rate, sensitivity, color="blue", linewidth=2,
            label=f"AUC = {area:.4f}")
    ax.set_title("ROC Curve", fontsize=theme["title_fontsize"])
    ax.set_xlabel("1 - Specificity", fontsize=theme["label_fontsize"])
    ax.set_ylabel("Sensitivity", fontsize=theme["label_fontsize"])
    ax.tick_params(labelsize=theme["tick_fontsize"])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()

    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig, ax
