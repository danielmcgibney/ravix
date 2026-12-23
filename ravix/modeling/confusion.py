"""Classification results for logistic regression models."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ravix.stats._utils import format_table

from .summary import _get_model_type


def _get_outcomes(model, caller):
    """
    Observed 0/1 outcomes and fitted probabilities of a logistic model, with
    the response name and the labels of the two outcomes.
    """
    if _get_model_type(model) != "logit":
        raise TypeError(f"{caller}() requires a fitted logistic regression model.")
    actual = np.asarray(model.model.endog, dtype=float)
    if not np.isin(actual, [0, 1]).all():
        raise ValueError(f"{caller}() requires a 0/1 response.")
    probability = np.asarray(model.fittedvalues, dtype=float)
    name, labels = getattr(model, "_response_levels", None) or (model.model.endog_names, (0, 1))
    return actual.astype(int), probability, name, labels


def confusion(
    model: Any,
    cutoff: float = 0.5,
    return_dict: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Classify the observations used to fit a logistic model, and compare the
    results with the actual outcomes in a confusion matrix.

    Parameters
    ----------
    model : Ravix logistic regression model (fitted)
        A model fitted with logistic(), or selected by bsr() or stepwise()
        with method="logistic".
    cutoff : float, default=0.5
        Observations with a predicted probability at or above the cutoff are
        predicted to be 1.
    return_dict : bool, default=False
        If True, returns dictionary with detailed results. If False, prints
        formatted output only.

    Returns
    -------
    None or dict
        If return_dict=False: None (prints results only).
        If return_dict=True: Returns dictionary with matrix (a dataframe with
        actual outcomes as rows), true_negatives, false_positives,
        false_negatives, true_positives, accuracy, sensitivity, specificity,
        precision, cutoff, and modeled, the category modeled as 1.

    Notes
    -----
    - Sensitivity is the proportion of actual 1s predicted to be 1.
    - Specificity is the proportion of actual 0s predicted to be 0.
    - Precision is the proportion of predicted 1s that are actually 1. It is
      undefined if nothing is predicted to be 1.
    - The model is evaluated on the data used to fit it, so results for new
      data are usually somewhat worse.

    Examples
    --------
    >>> import ravix
    >>> df = ravix.get_data("salary_churn.csv")
    >>> model = ravix.logistic("Churn ~ Salary", data=df)
    >>> ravix.confusion(model)
    >>> ravix.confusion(model, cutoff=0.3)
    """
    actual, probability, name, labels = _get_outcomes(model, "confusion")
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1.")

    predicted = (probability >= cutoff).astype(int)
    (tn, fp), (fn, tp) = [[int(((actual == a) & (predicted == p)).sum()) for p in (0, 1)]
                          for a in (0, 1)]
    accuracy = (tn + tp) / len(actual)
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp > 0 else np.nan

    if not return_dict:
        shown = [str(label) for label in labels]
        table = format_table(["Actual", *shown], [[shown[0], str(tn), str(fp)],
                                                  [shown[1], str(fn), str(tp)]])
        width = len(table[0])
        print("Confusion Matrix")
        print("=" * width)
        print(f"Modeled as 1        : {name} = {shown[1]}")
        print(f"Cutoff              : {cutoff:g}")
        print("-" * width)
        print("Predicted".rjust(width))
        print("\n".join(table))
        print("-" * width)
        print(f"Accuracy            : {accuracy:.4f}")
        print(f"Sensitivity         : {sensitivity:.4f}")
        print(f"Specificity         : {specificity:.4f}")
        print("Precision           : " + ("Undefined (none predicted as 1)"
                                          if np.isnan(precision) else f"{precision:.4f}"))
        print("=" * width)
    else:
        return {
            'matrix': pd.DataFrame([[tn, fp], [fn, tp]],
                                   index=pd.Index(labels, name="Actual"),
                                   columns=pd.Index(labels, name="Predicted")),
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'cutoff': cutoff,
            'modeled': labels[1]
        }
