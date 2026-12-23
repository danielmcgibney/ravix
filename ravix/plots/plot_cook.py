import matplotlib.pyplot as plt
import numpy as np
from typing import Any, Optional, Tuple


def plot_cook(
    model: Any,
    threshold: float = 0.5,
    title: str = "Cook's Distance Plot",
    xlab: str = "Observation Index",
    ylab: str = "Cook's Distance",
    figsize: Tuple[int, int] = (10, 6),
    show: bool = True,
    **kwargs
) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    """
    Plot Cook's Distance for each observation to identify influential points.

    Parameters
    ----------
    model : Any
        A fitted Ravix model exposing `get_influence()`.
    threshold : float, optional
        Reference threshold used to flag influential observations.
    title : str, optional
        Plot title.
    xlab : str, optional
        X-axis label.
    ylab : str, optional
        Y-axis label.
    figsize : tuple of int, optional
        Figure size passed to matplotlib.
    show : bool, default=True
        Display plot immediately; if False, return (fig, ax) for manual control.
    **kwargs
        Additional keyword arguments passed to `matplotlib.axes.Axes.stem`.

    Returns
    -------
    Optional[Tuple[plt.Figure, plt.Axes]]
        None if show=True, else (fig, ax) tuple

        WARNING: If show=False, caller is responsible for closing the figure
        to prevent memory leaks. Use plt.close(fig) when done.
    """

    # Extract influence diagnostics
    influence = model.get_influence()
    cooks_d: np.ndarray = influence.cooks_distance[0]

    # Initialize figure
    fig, ax = plt.subplots(figsize=figsize)

    # Stem plot of Cook's Distance values
    ax.stem(
        np.arange(len(cooks_d)),
        cooks_d,
        markerfmt=",",
        **kwargs
    )

    # Axis labels and title
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)

    # Reference line for influence threshold
    ax.axhline(
        y=threshold,
        linestyle="--",
        color="red",
        label=f"Influence threshold ({threshold})"
    )
    ax.legend()

    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig, ax
