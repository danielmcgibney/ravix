"""Tests for formulas: variable order in plots, and the formula argument."""

import inspect

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import ravix


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def data():
    values = np.random.default_rng(0).normal(5, 1, size=(40, 3))
    return pd.DataFrame(values, columns=["x", "y", "z"]).assign(g=list("ab") * 20)


# Every plotting function that accepts a formula
PLOTS = [ravix.barplot, ravix.boxplot, ravix.hist, ravix.plot, ravix.plot_cor, ravix.qq]


def get_text(labels):
    return [label.get_text() for label in labels]


def get_variables(function, formula, data, **kwargs):
    """Names of the variables in a plot, in the order shown."""
    _, ax = function(formula, data=data, show=False, **kwargs)
    if function in (ravix.hist, ravix.qq):    # one panel per variable
        return [panel.get_title().split(" of ")[1] for panel in np.atleast_1d(ax)]
    if function is ravix.plot:                # names on the diagonal
        return [name for panel in np.diag(ax) for name in get_text(panel.texts)]
    if function is ravix.plot_cor:            # the same order on both axes
        assert get_text(ax.get_xticklabels()) == get_text(ax.get_yticklabels())
    return get_text(ax.get_xticklabels())


# The response comes first

def test_every_formula_plot_is_tested():
    """Fails if a plotting function with a formula is added but not listed in PLOTS."""
    found = [name for name in ravix.plots.__all__
             if "formula" in inspect.signature(getattr(ravix.plots, name)).parameters]
    assert sorted(found) == sorted(function.__name__ for function in PLOTS)


@pytest.mark.parametrize("formula, expected", [
    ("y ~ x + z", ["y", "x", "z"]),
    ("z ~ y + x", ["z", "y", "x"]),
    ("x ~ z + y", ["x", "z", "y"]),
    ("y ~ . - g", ["y", "x", "z"]),
    ("y ~ x + x^2", ["y", "x", "x^2"]),
    ("log(y) ~ x + z", ["y", "x", "z"]),
])
@pytest.mark.parametrize("function", PLOTS)
def test_response_is_first(function, formula, expected, data):
    assert get_variables(function, formula, data) == expected


@pytest.mark.parametrize("function", PLOTS)
def test_response_is_first_with_a_categorical_predictor(function, data):
    names = get_variables(function, "y ~ x + g", data)
    assert names[:2] == ["y", "x"]
    assert all(name.startswith("g_") for name in names[2:]) and len(names) > 2


@pytest.mark.parametrize("function, options", [
    *[(function, {"layout": layout}) for function in (ravix.hist, ravix.qq)
      for layout in ("row", "column", "matrix")],
    *[(ravix.plot_cor, {"style": style}) for style in (1, 2, 3, 4)],
    (ravix.barplot, {"agg": "median"}),
    (ravix.plot, {"lines": True}),
])
def test_response_is_first_with_options(function, options, data):
    assert get_variables(function, "y ~ x + z", data, **options) == ["y", "x", "z"]


@pytest.mark.parametrize("function", [ravix.barplot, ravix.boxplot, ravix.hist,
                                      ravix.plot_cor, ravix.qq])
def test_response_is_first_with_one_predictor(function, data):
    assert get_variables(function, "y ~ x", data) == ["y", "x"]


@pytest.mark.parametrize("function, formula", [
    (ravix.plot, "y ~ x"), (ravix.boxplot, "y ~ g"), (ravix.barplot, "y ~ g"),
])
def test_response_is_on_the_vertical_axis(function, formula, data):
    """With one predictor, these plots show the response against it."""
    _, ax = function(formula, data=data, show=False)
    if function is ravix.plot:
        points = np.asarray(ax.collections[0].get_offsets())
        np.testing.assert_allclose(points, data[["x", "y"]])
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
    else:
        assert get_text(ax.get_xticklabels()) == ["a", "b"]
        low, high = ax.get_ylim()
        assert low <= data["y"].mean() <= high


@pytest.mark.parametrize("function", [ravix.hist, ravix.qq])
def test_panels_show_the_variable_in_their_title(function, data):
    """Each panel has the data of the variable it is named after."""
    def drawn(ax):
        return (ax.lines[0].get_ydata() if function is ravix.qq
                else [bar.get_height() for bar in ax.patches])

    _, axes = function("y ~ x + z", data=data, show=False)
    for panel, name in zip(axes, ["y", "x", "z"]):
        _, expected = function(data[name], show=False)
        np.testing.assert_allclose(drawn(panel), drawn(expected))


# Formulas without a response

@pytest.mark.parametrize("function", PLOTS)
def test_formula_without_a_response(function, data):
    assert get_variables(function, "~ x + z", data) == ["x", "z"]
    assert get_variables(function, "~ z + log(x)", data) == ["z", "log(x)"]


def test_qq_formula_with_one_variable(data):
    """The plot is the same as for the column itself."""
    fig, ax = ravix.qq("~ x", data=data, show=False)
    _, expected = ravix.qq("x", data=data, show=False)
    assert len(fig.axes) == 1
    np.testing.assert_allclose(ax.lines[0].get_ydata(), expected.lines[0].get_ydata())


def test_plot_cor_without_a_response_matches_the_dataframe(data):
    _, ax = ravix.plot_cor("~ x + z", data=data, show=False)
    _, expected = ravix.plot_cor(data[["x", "z"]], show=False)
    assert get_text(ax.texts) == get_text(expected.texts)


def test_formula_without_a_response_or_a_dataframe():
    first = np.random.default_rng(1).normal(size=30)
    second = first ** 2
    _, axes = ravix.qq("~ first + second", show=False)
    assert [ax.get_title() for ax in axes] == ["Q-Q Plot of first", "Q-Q Plot of second"]


# The formula argument

FORMULA_FUNCTIONS = [
    *PLOTS, ravix.ols, ravix.logistic, ravix.poisson, ravix.fit, ravix.bsr, ravix.stepwise,
    ravix.vif, ravix.xy_split, ravix.anova_test, ravix.tukey, ravix.t_test, ravix.t_ci,
    ravix.z_test, ravix.z_ci,
]


@pytest.mark.parametrize("function", FORMULA_FUNCTIONS)
def test_functions_that_use_formulas_have_a_formula_argument(function):
    assert "formula" in inspect.signature(function).parameters


@pytest.mark.parametrize("function", PLOTS)
def test_plot_formula_argument_matches_the_first_argument(function, data):
    images = []
    for args, kwargs in [(("y ~ x + z",), {}), ((), {"formula": "y ~ x + z"})]:
        fig, _ = function(*args, data=data, show=False, **kwargs)
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba()).copy())
    assert np.array_equal(*images)


@pytest.mark.parametrize("kind", ["plot", "hist", "qq", "box", "bar", "cor"])
def test_viz_accepts_a_formula_argument(kind, data):
    fig, _ = ravix.viz(formula="y ~ x + z", data=data, kind=kind, show=False)
    assert isinstance(fig, plt.Figure)


@pytest.mark.parametrize("function", [ravix.plot, ravix.hist, ravix.qq])
def test_plot_input_data_still_works(function, data):
    for value in ("y ~ x", data[["y", "x"]], ravix.ols("y ~ x", data=data)):
        frame = data if isinstance(value, str) else None
        assert function(input_data=value, data=frame, show=False)


@pytest.mark.parametrize("function", [ravix.plot, ravix.hist, ravix.qq])
def test_plot_formula_argument_errors(function, data):
    with pytest.raises(TypeError, match="either input_data or formula, not both"):
        function(data, formula="y ~ x")
    with pytest.raises(TypeError, match="formula must be a string"):
        function(formula=data)
    with pytest.raises(TypeError, match=rf"{function.__name__}\(\) requires"):
        function(data=data)
    assert not plt.get_fignums()


@pytest.mark.parametrize("function, options", [
    (ravix.t_test, {}), (ravix.t_ci, {}),
    (ravix.z_test, {"sigma": 1}), (ravix.z_ci, {"sigma": 1}),
])
def test_mean_functions_formula_argument(function, options, data):
    options = {**options, "return_dict": True}
    expected = function("y ~ g", data=data, **options)
    assert function(formula="y ~ g", data=data, **options) == expected
    assert function(x="y ~ g", data=data, **options) == expected

    with pytest.raises(ValueError, match="either x or formula, not both"):
        function(data["y"], formula="y ~ g", data=data, **options)
    with pytest.raises(ValueError, match="formula must be a string"):
        function(formula=data["y"], **options)
    with pytest.raises(ValueError, match="not both"):
        function(formula="y ~ g", data=data, xbar=1, n=3, **options)
