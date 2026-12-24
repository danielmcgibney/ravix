"""
Regression tests for Ravix 1.1.0.

- Plotting changes
- Missing data, predict(), and vif()
- Group comparisons, logistic regression tools, and diagnostics
- Hypothesis tests and confidence intervals
"""

import inspect
import re
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportions_ztest,
)

import ravix
from ravix.plots._theme import theme_context


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# ======================================================================
# Plotting changes
# ======================================================================

def make_frame(n):
    values = np.random.default_rng(1).normal(size=(80, n))
    return pd.DataFrame(values, columns=[f"Variable_{i}" for i in range(n)])


# plot_bsr(show=)

@pytest.fixture(scope="module")
def bsr_model():
    return ravix.bsr("Variable_0 ~ .", data=make_frame(5))


@pytest.mark.parametrize("plot_type", ["line", "bar", "predictors"])
def test_plot_bsr_show_matches_other_plots(plot_type, bsr_model, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))

    fig, ax = ravix.plot_bsr(bsr_model, type=plot_type, show=False)
    assert not shown
    assert plt.fignum_exists(fig.number)
    assert ax.figure is fig and ax.get_title()
    plt.close(fig)

    assert ravix.plot_bsr(bsr_model, type=plot_type) is None
    assert len(shown) == 1
    assert not plt.get_fignums()


def test_viz_passes_show_to_plot_bsr(bsr_model):
    fig, _ = ravix.viz(bsr_model, kind="bsr", show=False)
    assert isinstance(fig, plt.Figure)


def test_plot_bsr_predictors_respects_figsize(bsr_model):
    fig, _ = ravix.plot_bsr(bsr_model, figsize=(12, 8), show=False)
    assert tuple(fig.get_size_inches()) == (12, 8)


def test_plot_bsr_accepts_marker_and_width(bsr_model):
    _, ax = ravix.plot_bsr(bsr_model, type="line", marker="s", show=False)
    assert ax.lines[0].get_marker() == "s"
    _, ax = ravix.plot_bsr(bsr_model, type="line", show=False)
    assert ax.lines[0].get_marker() == "o"
    _, ax = ravix.plot_bsr(bsr_model, type="bar", width=0.3, show=False)
    assert ax.patches[0].get_width() == pytest.approx(0.3)


# show= in boxplot, barplot, plot_cook, and box_cox

CARS = pd.DataFrame({
    "Price": [20.0, 25, 31, 28, 40, 38, 22, 35],
    "Age": [5.0, 4, 2, 3, 1, 2, 6, 1],
    "Miles": [50.0, 42, 20, 31, 9, 22, 65, 12],
    "Kind": list("ABABABAB"),
})


@pytest.mark.parametrize("draw", [
    lambda **k: ravix.boxplot(CARS, **k),
    lambda **k: ravix.boxplot("Price ~ Age", data=CARS, **k),
    lambda **k: ravix.boxplot("Price ~ Kind", data=CARS, **k),
    lambda **k: ravix.barplot(CARS, **k),
    lambda **k: ravix.barplot("Price ~ Kind", data=CARS, **k),
    lambda **k: ravix.barplot("Price ~ Kind", data=CARS, horizontal=True, **k),
    lambda **k: ravix.barplot("Price ~ Age + Miles", data=CARS, **k),
    lambda **k: ravix.barplot(CARS.Kind, **k),
    lambda **k: ravix.plot_cook(ravix.ols("Price ~ Age", data=CARS), **k),
    lambda **k: ravix.box_cox(ravix.ols("Price ~ Age", data=CARS), **k),
    lambda **k: ravix.viz(CARS, kind="box", **k),
])
def test_show_is_consistent(draw, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))

    fig, ax = draw(show=False)
    assert not shown
    assert plt.get_fignums() == [fig.number]
    assert ax.figure is fig and ax.has_data() and ax.get_title()
    plt.close(fig)

    assert draw() is None
    assert len(shown) == 1
    assert not plt.get_fignums()


@pytest.mark.parametrize("draw, shape", [
    (lambda **k: ravix.plot(CARS, **k), (4, 4)),
    (lambda **k: ravix.plot("Price ~ Age + Miles", data=CARS, **k), (3, 3)),
    (lambda **k: ravix.plot("~ Age + Miles", data=CARS, **k), (2, 2)),
    (lambda **k: ravix.hist(CARS, **k), (3,)),
    (lambda **k: ravix.hist("Price ~ Age", data=CARS, layout="row", **k), (2,)),
    (lambda **k: ravix.qq(CARS, **k), (3,)),
    (lambda **k: ravix.qq("Price ~ Age", data=CARS, **k), (2,)),
    (lambda **k: ravix.qq(CARS[["Price", "Age"]].to_numpy(), **k), (2,)),
])
def test_show_is_consistent_for_multiple_panels(draw, shape, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))

    fig, axes = draw(show=False)
    assert not shown
    assert plt.get_fignums() == [fig.number]
    assert axes.shape == shape
    assert set(axes.ravel()) == set(fig.axes)    # no unused panels
    plt.close(fig)

    assert draw() is None
    assert len(shown) == 1
    assert not plt.get_fignums()


def test_hist_axes_follow_variable_order():
    _, axes = ravix.hist(CARS, show=False)
    assert [ax.get_xlabel() for ax in axes] == ["Price", "Age", "Miles"]


# plot_cor() text fitting

def assert_no_overlap(fig, ax, n):
    fig.canvas.draw()
    cell = ax.get_window_extent().width / n
    assert all(t.get_window_extent().width < cell for t in ax.texts)
    assert all(t.get_window_extent().width <= cell for t in ax.get_xticklabels())
    assert all(t.get_window_extent().height <= cell for t in ax.get_yticklabels())


@pytest.mark.parametrize("theme", ["colab", "print", "default"])
@pytest.mark.parametrize("style", [1, 2, 3, 4])
@pytest.mark.parametrize("n, figsize", [(3, None), (12, (7, 5)), (30, None), (30, (7, 5))])
def test_plot_cor_text_does_not_overlap(n, figsize, style, theme):
    with theme_context(theme):
        fig, ax = ravix.plot_cor(make_frame(n), style=style, figsize=figsize, show=False)
    if figsize is not None:
        assert tuple(fig.get_size_inches()) == figsize
    assert_no_overlap(fig, ax, n)


def test_plot_cor_keeps_theme_sizes_when_text_fits():
    fig, ax = ravix.plot_cor(make_frame(5), show=False)
    assert tuple(fig.get_size_inches()) == (7, 5)
    assert {t.get_fontsize() for t in ax.texts} == {10}
    assert {t.get_fontsize() for t in ax.get_xticklabels()} == {9}


def test_plot_cor_larger_figure_gives_larger_text():
    _, small = ravix.plot_cor(make_frame(20), figsize=(7, 5), show=False)
    _, large = ravix.plot_cor(make_frame(20), figsize=(12, 10), show=False)
    assert large.texts[0].get_fontsize() > 2 * small.texts[0].get_fontsize()


@pytest.mark.parametrize("style", [1, 2, 4])
def test_plot_cor_respects_explicit_font_sizes(style):
    _, ax = ravix.plot_cor(make_frame(35), style=style, annot_fontsize=8,
                           tick_fontsize=11, show=False)
    assert {t.get_fontsize() for t in ax.texts} == {8}
    assert {t.get_fontsize() for t in ax.get_xticklabels() + ax.get_yticklabels()} == {11}


@pytest.mark.parametrize("style", [1, 4])
def test_plot_cor_grows_to_keep_text_readable(style):
    fig, ax = ravix.plot_cor(make_frame(30), style=style, show=False)
    assert fig.get_size_inches().min() > 7
    assert ax.texts[0].get_fontsize() >= 7
    assert ax.get_xticklabels()[0].get_fontsize() >= 7


def test_plot_cor_growth_is_limited():
    fig, ax = ravix.plot_cor(make_frame(70), show=False)
    assert fig.get_size_inches().max() <= 20
    assert_no_overlap(fig, ax, 70)


def test_plot_cor_grows_to_fit_explicit_font_size():
    fig, ax = ravix.plot_cor(make_frame(12), annot_fontsize=12, show=False)
    assert {t.get_fontsize() for t in ax.texts} == {12}
    assert_no_overlap(fig, ax, 12)


@pytest.mark.parametrize("style", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["V{}", "Average_Monthly_Household_Income_{}"])
def test_plot_cor_omits_names_too_small_to_read(name, style):
    data = make_frame(50)
    data.columns = [name.format(i) for i in range(50)]
    with pytest.warns(UserWarning, match="are omitted") as record:
        fig, ax = ravix.plot_cor(data, style=style, figsize=(7, 5), show=False)
    warning = next(w for w in record if "are omitted" in str(w.message))
    assert warning.filename == __file__
    assert not ax.texts
    assert not ax.get_xticklabels() and not ax.get_yticklabels()
    assert tuple(fig.get_size_inches()) == (7, 5)

    # The size suggested in the warning is large enough to show the names
    size = re.search(r"\((\d+), (\d+)\)", str(warning.message)).groups()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Variable names")
        fig, ax = ravix.plot_cor(data, style=style, figsize=tuple(map(int, size)), show=False)
    assert len(ax.get_xticklabels()) == 50
    assert ax.get_xticklabels()[0].get_fontsize() >= 8
    assert_no_overlap(fig, ax, 50)


def test_plot_cor_does_not_enlarge_figure_when_names_are_omitted():
    with pytest.warns(UserWarning, match="Variable names are omitted"):
        fig, _ = ravix.plot_cor(make_frame(160), style=3, show=False)
    assert tuple(fig.get_size_inches()) == (7, 5)


def test_plot_cor_lines_do_not_cover_cells_when_names_are_omitted():
    with pytest.warns(UserWarning, match="are omitted"):
        fig, ax = ravix.plot_cor(make_frame(160), style=3, show=False)
    cell = ax.get_window_extent().width / 160 * 72 / fig.dpi
    assert np.max(ax.collections[0].get_linewidth()) <= 0.11 * cell


def test_plot_cor_keeps_names_with_explicit_tick_fontsize():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Variable names")
        _, ax = ravix.plot_cor(make_frame(50), figsize=(7, 5), tick_fontsize=5, show=False)
    assert {t.get_fontsize() for t in ax.get_xticklabels()} == {5}


# ======================================================================
# Missing data, predict(), and vif()
# ======================================================================

ROWS_DROPPED = "{} rows dropped due to missing values.\n"


@pytest.fixture
def frame():
    """Complete data for every model type, with a non-default index."""
    rng = np.random.default_rng(5)
    n = 200
    x, z = rng.normal(size=n), rng.normal(size=n)
    group = rng.choice(["A", "B", "C"], size=n)
    mean = 0.5 + 0.4 * x + 0.6 * (group == "B") - 0.5 * (group == "C")
    return pd.DataFrame({
        "ols": mean + rng.normal(size=n),
        "logistic": rng.binomial(1, 1 / (1 + np.exp(-mean))),
        "poisson": rng.poisson(np.exp(mean)),
        "x": x,
        "z": z,
        "group": group,
        "unused": rng.normal(size=n),
    }, index=range(1000, 1000 + n))


@pytest.fixture
def incomplete(frame):
    """The same data with 5 rows missing a predictor and 20 missing `unused`."""
    frame = frame.copy()
    frame["group"] = frame["group"].astype(object)
    frame.loc[[1003, 1010], "group"] = None
    frame.loc[1011, "group"] = np.nan
    frame.loc[[1010, 1020, 1021], "x"] = np.nan
    frame.loc[1040:1059, "unused"] = np.nan
    return frame


def assert_same_fit(model, reference):
    pd.testing.assert_series_equal(model.params, reference.params)
    pd.testing.assert_series_equal(model.bse, reference.bse)
    assert model.nobs == reference.nobs
    assert model.fittedvalues.index.equals(reference.fittedvalues.index)


# A1. Missing categories are not the baseline

def test_missing_category_is_not_coded_as_the_baseline(capsys):
    df = ravix.get_data("marketing_strategies.csv")
    df["Strategy"] = df["Strategy"].astype(object)
    df.loc[df["Strategy"] == "D", "Strategy"] = None
    model = ravix.ols("Revenue ~ Strategy", data=df)

    assert capsys.readouterr().out == ROWS_DROPPED.format(35)
    assert model.nobs == 107
    assert model.params["Intercept"] == pytest.approx(114783.39, abs=0.005)
    assert model.params["Strategy_B"] == pytest.approx(26057.72, abs=0.005)
    assert model.params["Strategy_C"] == pytest.approx(-68462.76, abs=0.005)
    assert_same_fit(model, ravix.ols("Revenue ~ Strategy", data=df.dropna()))


@pytest.mark.parametrize("dtype", ["object", "category", "string"])
def test_parse_formula_codes_a_missing_category_as_missing(dtype):
    data = pd.DataFrame({"g": pd.Series(["a", "b", None, "c"], dtype=dtype), "x": range(4)})
    _, X = ravix.modeling.parse_formula("~ g + g:x", data)
    assert X.loc[2, ["g_b", "g_c", "g_b:x", "g_c:x"]].isna().all()
    assert X.drop(index=2).notna().all().all()


# A2. Incomplete rows are dropped

@pytest.mark.parametrize("method", ["ols", "logistic", "poisson"])
@pytest.mark.parametrize("terms", ["x + group", "x*group + z^2"])
def test_models_drop_incomplete_rows(method, terms, incomplete, capsys):
    original = incomplete.copy()
    formula = f"{method} ~ {terms}"
    model = getattr(ravix, method)(formula, data=incomplete)
    assert capsys.readouterr().out == ROWS_DROPPED.format(5)
    pd.testing.assert_frame_equal(incomplete, original)    # not modified

    complete = incomplete.drop(columns="unused").dropna()
    assert len(complete) == 195
    assert_same_fit(model, getattr(ravix, method)(formula, data=complete))
    assert model.fittedvalues.index.equals(complete.index)
    assert capsys.readouterr().out == ""


def test_ols_residuals_keep_the_original_index(incomplete):
    model = ravix.ols("ols ~ x + group", data=incomplete)
    assert list(model.resid.index[:4]) == [1000, 1001, 1002, 1004]


@pytest.mark.parametrize("method", ["ols", "logistic", "poisson"])
def test_nothing_is_printed_for_complete_data(method, frame, capsys):
    getattr(ravix, method)(f"{method} ~ x + group", data=frame)
    assert capsys.readouterr().out == ""


def test_missing_values_in_unused_columns_are_ignored(incomplete, capsys):
    assert ravix.ols("ols ~ z", data=incomplete).nobs == 200
    assert ravix.ols("ols ~ . - unused - x - group", data=incomplete).nobs == 200
    assert capsys.readouterr().out == ""
    assert ravix.ols("ols ~ .", data=incomplete).nobs == 175    # . uses every column


def test_one_dropped_row_is_singular(frame, capsys):
    frame.loc[1005, "x"] = np.nan
    ravix.ols("ols ~ x", data=frame)
    assert capsys.readouterr().out == "1 row dropped due to missing values.\n"


@pytest.mark.parametrize("method", ["ols", "poisson"])
def test_rows_with_a_missing_response_are_dropped(method, frame, capsys):
    frame[method] = frame[method].astype(float)
    frame.loc[[1001, 1002], method] = np.nan
    model = getattr(ravix, method)(f"{method} ~ x", data=frame)
    assert capsys.readouterr().out == ROWS_DROPPED.format(2)
    assert_same_fit(model, getattr(ravix, method)(f"{method} ~ x", data=frame.dropna()))


@pytest.mark.parametrize("fit", [
    ravix.logistic,
    lambda *a, **k: ravix.bsr(*a, method="logistic", **k),
    lambda *a, **k: ravix.stepwise(*a, method="logistic", **k),
])
def test_logistic_still_rejects_a_missing_response(fit, frame):
    frame["logistic"] = frame["logistic"].astype(float)
    frame.loc[1001, ["logistic", "x"]] = np.nan
    with pytest.raises(ValueError, match="'logistic' contains missing values"):
        fit("logistic ~ x + z", data=frame)


def test_category_seen_only_in_dropped_rows_gets_no_column(frame):
    frame.loc[1000, "group"] = "Z"
    frame.loc[1000, "x"] = np.nan
    model = ravix.ols("ols ~ x + group", data=frame)
    assert list(model.params.index) == ["Intercept", "x", "group_B", "group_C"]


def test_transformations_ignore_dropped_rows(frame):
    """log() of a non-positive value is only an error in a row that is used."""
    frame["w"] = np.exp(frame["z"])
    frame.loc[1000, ["w", "x"]] = [-1, np.nan]
    model = ravix.ols("ols ~ log(w) + x", data=frame)
    assert_same_fit(model, ravix.ols("ols ~ log(w) + x", data=frame.dropna()))


def test_variables_outside_the_dataframe_can_be_incomplete(capsys):
    y = [1.0, 2.1, 2.9, 4.2, 5.1]
    x1 = [1, 2, 3, None, 5]
    missing = [2, 1, 4, 3, 5]    # a name that the parser must not confuse
    model = ravix.ols("y ~ x1 + missing")
    assert model.nobs == 4
    assert model.model.exog[:, 2].tolist() == [2, 1, 4, 5]
    assert capsys.readouterr().out == "1 row dropped due to missing values.\n"


def test_text_still_raises_an_error(frame):
    frame["bad"] = frame["ols"].astype(object)
    frame.loc[1000, "bad"] = "n/a"
    for method in ("ols", "poisson"):
        with pytest.raises(ValueError, match="'bad' contains non-numeric values"):
            getattr(ravix, method)("bad ~ x", data=frame)


def test_no_complete_rows_raises_an_error(frame):
    frame["empty"] = np.nan
    with pytest.raises(ValueError, match="Every row has a missing value"):
        ravix.ols("ols ~ x + empty", data=frame)


@pytest.mark.parametrize("method", ["ols", "logistic", "poisson"])
@pytest.mark.parametrize("select, options", [
    (ravix.bsr, {}),
    (ravix.stepwise, {"direction": "backward"}),
    (ravix.stepwise, {"direction": "forward"}),
    (ravix.stepwise, {"direction": "both", "group_categorical": True}),
])
def test_selection_uses_the_same_rows_for_every_model(method, select, options,
                                                      incomplete, capsys):
    formula = f"{method} ~ x + z + group"
    model = select(formula, data=incomplete, method=method, **options)
    assert capsys.readouterr().out == ROWS_DROPPED.format(5)    # printed once
    reference = select(formula, data=incomplete.drop(columns="unused").dropna(),
                       method=method, **options)
    assert_same_fit(model, reference)
    assert model.nobs == 195    # even if x and group were not selected
    if select is ravix.bsr:
        pd.testing.assert_frame_equal(model.bsr.results, reference.bsr.results)
    else:
        assert model.step.history == reference.step.history


def test_compare_rejects_models_fitted_to_different_rows(incomplete):
    with pytest.raises(ValueError, match="different numbers of"):
        ravix.compare(ravix.ols("ols ~ z", data=incomplete),
                      ravix.ols("ols ~ z + x", data=incomplete))


def test_vif_formula_excludes_incomplete_rows(incomplete, capsys):
    result = ravix.vif("ols ~ x + z + group", data=incomplete)
    assert capsys.readouterr().out == ROWS_DROPPED.format(5)
    complete = incomplete.drop(columns="unused").dropna()
    pd.testing.assert_frame_equal(result, ravix.vif("ols ~ x + z + group", data=complete))
    pd.testing.assert_frame_equal(
        result, ravix.vif("ols ~ x + z + group", data=incomplete.to_dict("series")))


# A3. predict() with missing and unknown categories

@pytest.mark.parametrize("method", ["ols", "logistic", "poisson"])
@pytest.mark.parametrize("terms", ["x + group", "x*group"])
def test_predict_missing_category_is_nan(method, terms, frame):
    model = getattr(ravix, method)(f"{method} ~ {terms}", data=frame)
    new = pd.DataFrame({"x": [0.5, 0.5, np.nan, 0.5], "group": ["A", None, "B", "C"]})
    predicted = np.asarray(ravix.predict(model, new))
    assert np.isnan(predicted).tolist() == [False, True, True, False]
    expected = np.asarray(ravix.predict(model, new.iloc[[0, 3]]))
    np.testing.assert_allclose(predicted[[0, 3]], expected)


@pytest.mark.parametrize("value", [None, np.nan, pd.NA])
def test_predict_only_missing_categories(value, frame):
    """A column with no categories at all may have a numeric dtype."""
    model = ravix.ols("ols ~ x + group", data=frame)
    new = pd.DataFrame({"x": [0.5], "group": [value]})
    assert np.isnan(np.asarray(ravix.predict(model, new), dtype=float)).all()
    assert ravix.predict(model, new, interval="prediction").isna().all().all()


@pytest.mark.parametrize("method", ["ols", "logistic", "poisson"])
def test_predict_unknown_category_raises(method, frame):
    model = getattr(ravix, method)(f"{method} ~ x + group", data=frame)
    new = pd.DataFrame({"x": [0.5, 0.5, 0.5], "group": ["A", "D", None]})
    message = r"Variable 'group' contains an unknown category: 'D'\. Valid categories: 'A', 'B', 'C'\."
    with pytest.raises(ValueError, match=message):
        ravix.predict(model, new)
    with pytest.raises(ValueError, match=message):
        model.predict(new)
    with pytest.raises(ValueError, match="unknown categories: 'D', 5"):
        ravix.predict(model, pd.DataFrame({"x": [0, 0], "group": ["D", 5]}))


def test_predict_declared_but_unused_category_raises(frame):
    """A pandas categorical can declare a category that the model never saw."""
    frame["group"] = pd.Categorical(frame["group"], categories=["A", "B", "C", "D"])
    model = ravix.ols("ols ~ x + group", data=frame)
    new = pd.DataFrame({"x": [0.5], "group": ["D"]})
    with pytest.raises(ValueError, match="'D'. Valid categories: 'A', 'B', 'C'"):
        ravix.predict(model, new)


def test_predict_checks_categories_after_selection_and_robust(frame):
    new = pd.DataFrame({"x": [0.5], "z": [0], "group": ["D"]})
    for model in (ravix.robust(ravix.ols("ols ~ x + group", data=frame)),
                  ravix.stepwise("ols ~ x + group", data=frame, group_categorical=True),
                  ravix.bsr("ols ~ x + group", data=frame, group_categorical=True)):
        assert "group_B" in model.params.index
        with pytest.raises(ValueError, match="unknown category: 'D'"):
            ravix.predict(model, new)


# A4. vif() with a fitted model

def test_vif_model_matches_formula():
    df = ravix.get_data("hr_retention.csv")
    result = ravix.vif(ravix.ols("Retention ~ Education + Experience", data=df))
    assert result.loc["VIF"].to_dict() == pytest.approx(
        {"Education": 1.018364, "Experience": 1.018364}, abs=5e-7)
    pd.testing.assert_frame_equal(
        result, ravix.vif("Retention ~ Education + Experience", data=df))


@pytest.mark.parametrize("method, terms", [
    ("ols", "x*z"),
    ("ols", "x + x^2 + z"),
    ("ols", "x + z + group"),
    ("ols", "x + z + group + 0"),
    ("logistic", "x + z + group"),
])
def test_vif_model_types_and_terms(method, terms, frame):
    formula = f"{method} ~ {terms}"
    model = getattr(ravix, method)(formula, data=frame)
    result = ravix.vif(model)
    assert "Intercept" not in result.columns
    assert set(result.columns) == set(model.params.index) - {"Intercept"}
    assert (result.loc["VIF"] >= 1).all()
    pd.testing.assert_frame_equal(result, ravix.vif(formula, data=frame))


def test_vif_model_uses_the_fitted_rows(incomplete):
    model = ravix.ols("ols ~ x + z + group", data=incomplete)
    pd.testing.assert_frame_equal(ravix.vif(model),
                                  ravix.vif("ols ~ x + z + group", data=incomplete))


def test_vif_rejects_other_objects():
    with pytest.raises(ValueError, match="fitted Ravix model"):
        ravix.vif(3.5)


# Interactions with a categorical predictor are matched by row

@pytest.mark.parametrize("method", ["ols", "logistic", "poisson"])
def test_categorical_interaction_does_not_depend_on_the_index(method, frame):
    """Shuffled rows used to give wrong coefficients, and filtered rows an error."""
    fit = getattr(ravix, method)
    formula = f"{method} ~ x*group"
    reference = fit(formula, data=frame.reset_index(drop=True))
    for data in (frame, frame.reset_index(drop=True).sample(frac=1, random_state=1)):
        pd.testing.assert_series_equal(fit(formula, data=data).params, reference.params)
    subset = frame[frame["z"] > 0]
    pd.testing.assert_series_equal(fit(formula, data=subset).params,
                                   fit(formula, data=subset.reset_index(drop=True)).params)


# ======================================================================
# Group comparisons, logistic regression tools, and diagnostics
# ======================================================================

@pytest.fixture
def strategies():
    return ravix.get_data("marketing_strategies.csv")


@pytest.fixture(scope="module")
def churn():
    return ravix.logistic("Churn ~ Salary", data=ravix.get_data("salary_churn.csv"))


@pytest.fixture(scope="module")
def loans():
    return ravix.get_data("loan_default.csv")


@pytest.fixture(scope="module")
def other_models():
    data = pd.DataFrame({"x": np.arange(12.0), "y": [1, 3, 2, 5, 4, 6, 8, 7, 9, 12, 10, 11]})
    return {"ols": ravix.ols("y ~ x", data=data), "poisson": ravix.poisson("y ~ x", data=data)}


# B1. anova_test()

@pytest.mark.parametrize("equal_var, f, df2, p", [
    (False, 26.2921, 64.13, 3.30e-11),
    (True, 10.8771, 138, 1.85e-06),
])
def test_anova_targets(equal_var, f, df2, p, strategies):
    result = ravix.anova_test("Revenue ~ Strategy", data=strategies,
                              equal_var=equal_var, return_dict=True)
    assert result["test_statistic"] == pytest.approx(f, abs=5e-5)
    assert (result["df1"], round(result["df2"], 2)) == (3, df2)
    assert result["p_value"] == pytest.approx(p, rel=2e-3)

    summary = strategies.groupby("Strategy")["Revenue"].agg(["count", "mean", "std"])
    np.testing.assert_allclose(result["groups"].to_numpy(float), summary.to_numpy(float))
    assert list(result["groups"].index) == list("ABCD")


def test_anova_matches_scipy_and_t_test(strategies):
    samples = [group for _, group in strategies.groupby("Strategy")["Revenue"]]
    result = ravix.anova_test("Revenue ~ Strategy", strategies, equal_var=True, return_dict=True)
    expected = stats.f_oneway(*samples)
    assert result["test_statistic"] == pytest.approx(expected[0])
    assert result["p_value"] == pytest.approx(expected[1])

    two = strategies[strategies["Strategy"].isin(["A", "D"])]
    for equal_var in (False, True):
        anova = ravix.anova_test("Revenue ~ Strategy", two, equal_var=equal_var, return_dict=True)
        t = ravix.t_test("Revenue ~ Strategy", two, equal_var=equal_var, return_dict=True)
        assert anova["test_statistic"] == pytest.approx(t["test_statistic"] ** 2)
        assert anova["p_value"] == pytest.approx(t["p_value"])
        assert anova["df2"] == pytest.approx(t["df"])


def test_anova_printed_output(strategies, capsys):
    assert ravix.anova_test("Revenue ~ Strategy", data=strategies) is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "One-Way ANOVA (Welch)"
    assert lines[2].split() == ["Strategy", "n", "Mean", "Std.", "Dev."]
    assert lines[3].split() == ["A", "36", "114783.3889", "82772.8145"]
    assert lines[-5:] == ["Test Statistic      : 26.2921", "df                  : 3, 64.13",
                          "p-value             : 3.3e-11",
                          "Result              : Reject H0 (p < 0.05)", "=" * 55]

    ravix.anova_test("Revenue ~ Strategy", data=strategies, equal_var=True, alpha=1e-6)
    output = capsys.readouterr().out
    assert output.startswith("One-Way ANOVA (Equal Variances)")
    assert "df                  : 3, 138\n" in output
    assert "Fail to reject H0 (p >= 1e-06)" in output


@pytest.mark.parametrize("function", [ravix.anova_test, ravix.tukey])
def test_group_functions_drop_missing_values_and_follow_category_order(function, strategies):
    data = strategies.copy()
    data["Strategy"] = pd.Categorical(data["Strategy"], categories=["D", "C", "B", "A", "E"])
    data["Revenue"] = data["Revenue"].astype(float)
    data.loc[0, "Revenue"] = np.nan
    data.loc[1, "Strategy"] = None
    result = function("Revenue ~ Strategy", data=data, return_dict=True)
    if function is ravix.anova_test:
        assert list(result["groups"].index) == ["D", "C", "B", "A"]
        assert result["groups"]["n"].sum() == 140
    else:
        assert list(result["comparisons"]["group1"]) == ["D", "D", "D", "C", "C", "B"]


@pytest.mark.parametrize("function", [ravix.anova_test, ravix.tukey])
def test_group_function_errors(function):
    data = pd.DataFrame({"y": [1.0, 2, 4, 3, 5, 9], "g": list("aabbcc"), "one": "a",
                         "single": list("aabbbc"), "text": list("uvwxyz")})
    for formula, message in [("y ~ one", "at least 2 groups"), ("text ~ g", "must be numeric"),
                             ("y ~ other", "not found"), ("y", "must have the form"),
                             ("y ~ single", "Group 'c' needs at least 2")]:
        with pytest.raises(ValueError, match=message):
            function(formula, data=data)
    with pytest.raises(ValueError, match="requires a dataframe"):
        function("y ~ g")
    with pytest.raises(ValueError, match="no variation"):
        function("y ~ g", data=data.assign(y=[0.3] * 6))
    assert function("y ~ single", data=data, equal_var=True, return_dict=True)
    with pytest.raises(ValueError, match="between 0 and 1"):
        function("y ~ g", data, **({"alpha": 5} if function is ravix.anova_test else {"level": 95}))


# B2. tukey()

@pytest.mark.parametrize("equal_var, method, lower, upper, p", [
    (False, "Games-Howell", 1927.1, 76704.5, 0.0362),
    (True, "Tukey HSD", -7295.5, 85927.0, 0.130),
])
def test_tukey_targets(equal_var, method, lower, upper, p, strategies, capsys):
    options = dict(data=strategies, equal_var=equal_var)
    result = ravix.tukey("Revenue ~ Strategy", return_dict=True, **options)
    assert (result["method"], result["level"], len(result["comparisons"])) == (method, 0.95, 6)
    row = result["comparisons"].set_index(["group1", "group2"]).loc[("A", "D")]
    assert row["difference"] == pytest.approx(39315.8, abs=0.05)
    assert row["lower"] == pytest.approx(lower, abs=0.06)
    assert row["upper"] == pytest.approx(upper, abs=0.06)
    assert row["p_value"] == pytest.approx(p, abs=5e-4)

    assert ravix.tukey("Revenue ~ Strategy", **options) is None
    output = capsys.readouterr().out
    assert output.startswith(f"Pairwise Comparisons ({method})\n")
    assert re.search(r"^A - D +39315\.7603 ", output, re.MULTILINE)
    assert "95% CI Lower" in output and "< 0.0001" in output


@pytest.mark.parametrize("equal_var", [False, True])
def test_tukey_with_two_groups_matches_t_test(equal_var, strategies):
    """With two groups there is nothing to adjust for."""
    two = strategies[strategies["Strategy"].isin(["A", "D"])]
    options = dict(data=two, equal_var=equal_var, return_dict=True)
    row = ravix.tukey("Revenue ~ Strategy", level=0.9, **options)["comparisons"].iloc[0]
    interval = ravix.t_ci("Revenue ~ Strategy", level=0.9, **options)
    assert row["lower"] == pytest.approx(interval["lower"], rel=1e-5)
    assert row["upper"] == pytest.approx(interval["upper"], rel=1e-5)
    assert row["p_value"] == pytest.approx(
        ravix.t_test("Revenue ~ Strategy", **options)["p_value"], rel=1e-5)


# B3. Odds ratios

def test_odds_targets(churn):
    odds = churn.summary(out="odds", format="df")
    assert list(odds.columns) == ["Odds Ratio", "95% CI Lower", "95% CI Upper"]
    assert odds.loc["Salary"].round(4).tolist() == [0.7581, 0.7182, 0.8002]


def test_odds_options(churn, capsys):
    table = churn.summary(out="confint", level=0.9, format="df")
    expected = np.exp(table)
    for options in ({"level": 0.9}, {"alpha": 0.1}):
        odds = ravix.summary(churn, out="odds", format="df", **options)
        assert list(odds.columns)[1:] == ["90% CI Lower", "90% CI Upper"]
        np.testing.assert_allclose(odds, expected)
    assert churn.summary(out="odds") is None
    output = capsys.readouterr().out
    assert output.startswith("Odds Ratios:\n")
    assert re.search(r"Salary +0\.758111 +0\.718231 +0\.800206", output)
    latex = churn.summary(out="odds", level=0.995, format="latex")
    assert r"99.5\% CI Lower" in latex and r"\toprule" in latex


def test_odds_names_the_modeled_category(loans, capsys):
    ravix.logistic("Loan_Default ~ Credit_Score", data=loans).summary(out="odds")
    assert "Modeling: P(Loan_Default = 'Yes')" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["ols", "poisson"])
def test_odds_rejects_other_models(kind, other_models):
    for format in ("text", "latex", "df"):
        with pytest.raises(ValueError, match="only for logistic regression"):
            other_models[kind].summary(out="odds", format=format)


# B4. confusion() and roc()

def test_confusion_targets(churn, capsys):
    result = ravix.confusion(churn, return_dict=True)
    counts = [result[key] for key in ("true_negatives", "false_positives",
                                      "false_negatives", "true_positives")]
    assert counts == [336, 18, 21, 125]
    assert result["matrix"].to_numpy().tolist() == [[336, 18], [21, 125]]
    assert result["accuracy"] == pytest.approx(461 / 500)
    assert result["sensitivity"] == pytest.approx(125 / 146)
    assert result["specificity"] == pytest.approx(336 / 354)
    assert result["precision"] == pytest.approx(125 / 143)

    assert ravix.confusion(churn) is None
    output = capsys.readouterr().out
    assert "Modeled as 1        : Churn = 1\n" in output
    assert re.search(r"^0 +336 +18$", output, re.MULTILINE)
    assert re.search(r"^1 +21 +125$", output, re.MULTILINE)
    for line in ("Accuracy            : 0.9220", "Sensitivity         : 0.8562",
                 "Specificity         : 0.9492", "Precision           : 0.8741"):
        assert line in output


def test_confusion_labels_text_categories(loans, capsys):
    model = ravix.logistic("Loan_Default ~ Credit_Score", data=loans)
    result = ravix.confusion(model, cutoff=0.2, return_dict=True)
    assert result["modeled"] == "Yes"
    assert list(result["matrix"].index) == list(result["matrix"].columns) == ["No", "Yes"]
    predicted = np.where(model.predict(loans) >= 0.2, "Yes", "No")
    expected = pd.crosstab(loans["Loan_Default"], predicted)
    assert result["matrix"].to_numpy().tolist() == expected.to_numpy().tolist()

    ravix.confusion(model)    # no fitted probability reaches 0.5
    output = capsys.readouterr().out
    assert "Loan_Default = Yes" in output
    assert "Precision           : Undefined" in output


def test_confusion_cutoff_is_inclusive():
    data = pd.DataFrame({"x": [0, 0, 1, 1], "y": [0, 1, 0, 1]})
    model = ravix.logistic("y ~ x", data=data)
    probability = float(model.fittedvalues.min())
    result = ravix.confusion(model, cutoff=probability, return_dict=True)
    assert result["false_positives"] + result["true_positives"] == 4
    for cutoff in (-0.1, 1.5):
        with pytest.raises(ValueError, match="between 0 and 1"):
            ravix.confusion(model, cutoff=cutoff)


def test_confusion_accepts_selected_models():
    data = ravix.get_data("salary_churn.csv")
    expected = ravix.confusion(ravix.logistic("Churn ~ Salary", data=data), return_dict=True)
    for select in (ravix.bsr, ravix.stepwise):
        model = select("Churn ~ Salary", data=data, method="logistic")
        assert ravix.confusion(model, return_dict=True)["accuracy"] == expected["accuracy"]


def test_roc(churn, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    fig, ax = ravix.roc(churn, show=False)
    assert not shown and ax.figure is fig
    assert ax.get_legend().get_texts()[0].get_text() == "AUC = 0.9717"
    curve = ax.lines[1]
    assert (curve.get_xdata()[0], curve.get_ydata()[0]) == (0, 0)
    assert (curve.get_xdata()[-1], curve.get_ydata()[-1]) == (1, 1)
    plt.close(fig)

    assert ravix.roc(churn) is None
    assert len(shown) == 1 and not plt.get_fignums()


@pytest.mark.parametrize("function", [ravix.confusion, ravix.roc])
def test_classification_rejects_other_models(function, other_models):
    for model in other_models.values():
        with pytest.raises(TypeError, match="requires a fitted logistic"):
            function(model)


# B5. compare() for logistic models

@pytest.fixture(scope="module")
def nested(loans):
    return (ravix.logistic("Loan_Default ~ Credit_Score", data=loans),
            ravix.logistic("Loan_Default ~ Credit_Score + Debt_to_Income_Ratio", data=loans))


def test_compare_logistic_target(nested):
    table = ravix.compare(*nested, format="df")
    assert table.loc["Full", "Chi-Square"] == pytest.approx(32.8354, abs=5e-5)
    assert table.loc["Full", "df Difference"] == 1
    assert table.loc["Full", "p-value"] == pytest.approx(1.00e-08, rel=5e-3)
    pd.testing.assert_frame_equal(table, ravix.compare(*nested[::-1], format="df"))


def test_compare_logistic_output(nested, capsys):
    assert ravix.compare(*nested) is None
    output = capsys.readouterr().out
    assert "Reduced: Loan_Default ~ Credit_Score\n" in output
    assert "32.8354   1.00e-08 ***" in output
    assert "Likelihood-ratio test" in output and "Partial F-test" not in output
    assert "Chi-Square & p-value" in ravix.compare(*nested, format="latex")


def test_compare_logistic_with_several_terms(loans):
    """The degrees of freedom count every dummy column."""
    predictor = next(c for c in loans if loans[c].dtype.kind not in "iuf"
                     and c != "Loan_Default" and 2 < loans[c].nunique() < 8)
    table = ravix.compare(
        ravix.logistic("Loan_Default ~ Credit_Score", data=loans),
        ravix.logistic(f"Loan_Default ~ Credit_Score + {predictor}", data=loans), format="df")
    assert table.loc["Full", "df Difference"] == loans[predictor].nunique() - 1


def test_compare_rejects_unsuitable_models(nested, loans, other_models):
    data = pd.DataFrame({"x": np.arange(8.0), "z": [1, 0, 2, 1, 3, 1, 0, 2],
                         "y": [0, 0, 1, 0, 1, 0, 1, 1]})
    with pytest.raises(TypeError, match="same type"):
        ravix.compare(ravix.ols("y ~ x", data=data), ravix.logistic("y ~ x + z", data=data))
    with pytest.raises(TypeError, match="OLS and logistic models only"):
        ravix.compare(other_models["poisson"], other_models["poisson"])
    with pytest.raises(ValueError, match="not nested"):
        ravix.compare(ravix.logistic("y ~ x", data=data),
                      ravix.logistic("y ~ z + z^2", data=data))
    with pytest.raises(ValueError, match="likelihood-ratio test requires"):
        ravix.compare(nested[0], nested[0])
    incomplete = loans.copy()
    incomplete["Debt_to_Income_Ratio"] = incomplete["Debt_to_Income_Ratio"].astype(float)
    incomplete.loc[:4, "Debt_to_Income_Ratio"] = np.nan
    with pytest.raises(ValueError, match="different numbers of"):
        ravix.compare(nested[0], ravix.logistic(
            "Loan_Default ~ Credit_Score + Debt_to_Income_Ratio", data=incomplete))


# B6. Plots for logistic models

def test_plot_logistic_model_draws_binned_residuals(churn, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    fig, ax = ravix.plot(churn, show=False)
    assert not shown and ax.figure is fig
    assert ax.get_title() == "Binned Residual Plot"

    # 500 observations in 22 bins of about equal size
    points = np.asarray(ax.collections[0].get_offsets())
    assert len(points) == 22
    order = np.argsort(churn.fittedvalues.to_numpy(), kind="stable")
    residual = (churn.model.endog - churn.fittedvalues.to_numpy())[order]
    assert points[0, 1] == pytest.approx(residual[:23].mean())
    p = churn.fittedvalues.to_numpy()[order][:23]
    assert points[0, 0] == pytest.approx(p.mean())
    upper, lower = [line.get_ydata() for line in ax.lines[1:3]]
    assert upper[0] == pytest.approx(2 * np.sqrt((p * (1 - p)).mean() / 23))
    np.testing.assert_allclose(upper, -np.asarray(lower))
    plt.close(fig)

    assert ravix.plot(churn) is None
    assert len(shown) == 1 and not plt.get_fignums()


def test_plot_logistic_model_keeps_equal_probabilities_together():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"g": rng.choice(list("abc"), 300), "y": rng.integers(0, 2, 300)})
    _, ax = ravix.plot(ravix.logistic("y ~ g", data=data), title="T", xlab="X", ylab="Y",
                       color="green", figsize=(5, 4), show=False)
    assert len(ax.collections[0].get_offsets()) == 3
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("T", "X", "Y")
    assert tuple(ax.figure.get_size_inches()) == (5, 4)


def test_plot_logistic_model_small_sample_and_residual_types():
    data = pd.DataFrame({"x": [0, 1, 2, 3, 4], "y": [0, 1, 0, 1, 1]})
    model = ravix.logistic("y ~ x", data=data)
    _, ax = ravix.plot(model, show=False)
    assert len(ax.collections[0].get_offsets()) == 2
    with pytest.raises(ValueError, match="only res='resid'"):
        ravix.plot(model, res="deviance")


@pytest.mark.parametrize("function", [ravix.hist, ravix.qq])
def test_normality_plots_reject_logistic_models(function, churn):
    with pytest.raises(TypeError, match=r"not an assumption of logistic regression. "
                                        r"Use plot\(model\) instead"):
        function(churn)
    assert not plt.get_fignums()


# Missing values in tests and intervals

@pytest.fixture
def incomplete_groups():
    data = pd.DataFrame({"y": np.arange(12.0) ** 1.5, "x": np.arange(12.0), "g": list("ab") * 6,
                         "unused": np.nan})
    data["g"] = data["g"].astype(object)
    data.loc[[0, 1], "y"] = np.nan
    data.loc[[1, 5], "g"] = None    # row 1 is missing both
    return data


@pytest.mark.parametrize("function, options", [
    (ravix.anova_test, {}),
    (ravix.anova_test, {"equal_var": True}),
    (ravix.tukey, {}),
    (ravix.t_test, {}),
    (ravix.t_ci, {}),
    (ravix.z_test, {"sigma": 2}),
    (ravix.z_ci, {"sigma": 2}),
])
def test_group_functions_print_the_number_of_rows_dropped(function, options,
                                                          incomplete_groups, capsys):
    function("y ~ g", data=incomplete_groups, **options)
    output = capsys.readouterr().out
    assert output.startswith(ROWS_DROPPED.format(3))

    # Otherwise the same as complete data, for which nothing is added
    function("y ~ g", data=incomplete_groups[["y", "g"]].dropna(), **options)
    assert capsys.readouterr().out == output[len(ROWS_DROPPED.format(3)):]

    # Nothing is printed with return_dict=True
    assert function("y ~ g", data=incomplete_groups, return_dict=True, **options)
    assert capsys.readouterr().out == ""


def test_samples_print_the_number_of_values_or_pairs_dropped(incomplete_groups, capsys):
    y, x = incomplete_groups["y"], incomplete_groups["x"].where(incomplete_groups["x"] != 7)
    for arguments, message in [
        ((y,), "2 missing values dropped."),
        ((x,), "1 missing value dropped."),
        ((y, x), "3 missing values dropped."),
    ]:
        ravix.t_ci(*arguments)
        assert capsys.readouterr().out.splitlines()[0] == message
    ravix.t_test(y, x, paired=True)
    assert capsys.readouterr().out.startswith("3 pairs dropped due to missing values.\n")
    ravix.t_test(mu=50, xbar=52, s=8, n=30)
    assert capsys.readouterr().out.startswith("One-Sample t-Test")


# Infinite values in models

@pytest.mark.parametrize("fit, response", [
    (ravix.ols, "y"),
    (ravix.poisson, "count"),
    (ravix.logistic, "b"),
    (ravix.bsr, "y"),
    (ravix.stepwise, "y"),
    (ravix.vif, "y"),
])
@pytest.mark.parametrize("terms", ["x + z", "x*g + z", "z + x^2"])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_predictor_raises_a_clear_error(fit, response, terms, value):
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.normal(size=(60, 3)), columns=["x", "y", "z"])
    data["g"], data["b"], data["count"] = list("abc") * 20, [0, 1] * 30, rng.poisson(3, 60)
    data["unused"] = np.inf
    formula = f"{response} ~ {terms}"
    fit(formula, data=data)    # an unused column does not matter
    data.loc[5, "x"] = value
    with pytest.raises(ValueError, match="Variable 'x' contains infinite values"):
        fit(formula, data=data)
    data["x"] = data["x"].replace(value, np.nan)    # the advice in the message
    fit(formula, data=data)


@pytest.mark.parametrize("fit", [ravix.ols, ravix.poisson, ravix.bsr, ravix.stepwise])
def test_infinite_response_raises_a_clear_error(fit):
    """ols() and stepwise() used to return infinite coefficients."""
    data = pd.DataFrame({"x": np.arange(12.0), "z": [1, 0, 2] * 4, "y": np.arange(1.0, 13)})
    data.loc[3, "y"] = np.inf
    with pytest.raises(ValueError, match="Variable 'y' contains infinite values"):
        fit("y ~ x + z", data=data)


def test_infinite_value_in_a_dropped_row_does_not_matter(capsys):
    data = pd.DataFrame({"x": np.arange(12.0), "z": [1.0, 0, 2] * 4, "y": np.arange(1.0, 13) ** 2})
    data.loc[3, ["x", "z"]] = [np.inf, np.nan]
    assert ravix.ols("y ~ x + z", data=data).nobs == 11
    assert capsys.readouterr().out == "1 row dropped due to missing values.\n"


# Plots for Poisson models

@pytest.mark.parametrize("options, attribute, name", [
    ({}, "resid_pearson", "Pearson"),
    ({"res": "pearson"}, "resid_pearson", "Pearson"),
    ({"res": "deviance"}, "resid_deviance", "Deviance"),
    ({"res": "response"}, "resid_response", "Response"),
])
def test_plot_poisson_model(options, attribute, name, other_models, monkeypatch):
    model = other_models["poisson"]
    fig, ax = ravix.plot(model, show=False, **options)
    points = np.asarray(ax.collections[0].get_offsets())
    np.testing.assert_allclose(points[:, 0], model.fittedvalues)
    np.testing.assert_allclose(points[:, 1], getattr(model, attribute))
    assert ax.get_title() == f"{name} Residual Plot"
    assert ax.get_ylabel() == f"{name} Residuals"
    plt.close(fig)

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    assert ravix.plot(model, title="T", **options) is None
    assert not plt.get_fignums()


@pytest.mark.parametrize("function", [ravix.hist, ravix.qq])
def test_normality_plots_reject_poisson_models(function, other_models):
    with pytest.raises(TypeError, match=r"not an assumption of Poisson regression. "
                                        r"Use plot\(model\) instead"):
        function(other_models["poisson"])
    assert not plt.get_fignums()


# shapiro(), ncv(), and bp()

@pytest.mark.parametrize("function, check", [
    (ravix.shapiro, "are normally distributed"),
    (ravix.ncv, "have constant variance"),
    (ravix.bp, "have constant variance"),
])
@pytest.mark.parametrize("kind", ["logistic", "Poisson"])
def test_ols_diagnostics_reject_other_models(function, check, kind, churn, other_models):
    model = churn if kind == "logistic" else other_models["poisson"]
    with pytest.raises(TypeError, match=f"residuals {check}, which is not an assumption of "
                                        f"{kind} regression"):
        function(model)
    assert function(other_models["ols"], return_dict=True)["p_value"] <= 1


@pytest.mark.parametrize("kind", ["logistic", "Poisson"])
def test_box_cox_rejects_other_models(kind, churn):
    # Positive counts, which box_cox() used to accept
    data = pd.DataFrame({"x": np.arange(12.0), "y": [1, 3, 2, 5, 4, 6, 8, 7, 9, 12, 10, 11]})
    model = churn if kind == "logistic" else ravix.poisson("y ~ x", data=data)
    with pytest.raises(TypeError, match=f"not an assumption of {kind} regression"):
        ravix.box_cox(model, show=False)
    assert not plt.get_fignums()
    assert ravix.box_cox(ravix.ols("y ~ x", data=data), show=False)


def box_cox_lambdas(formula, data):
    """Best lambda and confidence limits shown in the plot."""
    _, ax = ravix.box_cox(ravix.ols(formula, data=data), show=False)
    labels = [text.get_text().split(": ") for text in ax.get_legend().get_texts()[1:]]
    assert [label for label, _ in labels] == ["95% CI Lower", "Best Lambda", "95% CI Upper"]
    return [float(value) for _, value in labels]


@pytest.mark.parametrize("dataset, formula, expected", [
    ("price_size", "Price ~ Size", [0.8758, 0.9347, 0.9904]),
    ("price_size", "Price ~ Size + 0", [1.1453, 1.1712, 1.1970]),
    ("marketing_toys", "Sales ~ Marketing", [0.7230, 0.9043, 1.0864]),
    ("job_changes", "Salary ~ Jobs + Education", [0.0770, 0.5879, 1.0614]),
    ("charges", "Charges ~ Age + BMI + Smoke", [-0.7608, -0.6370, -0.5152]),
])
def test_box_cox_matches_boxcox_in_r(dataset, formula, expected):
    """Expected values are from boxCox() in the R package car 3.1-2."""
    data = ravix.get_data(f"{dataset}.csv")
    assert box_cox_lambdas(formula, data) == pytest.approx(expected, abs=1.01e-4)


def test_box_cox_depends_on_the_predictors():
    """box_cox() used to look only at the response, and would choose about 0 here."""
    x = np.linspace(1, 10, 200)
    noise = np.random.default_rng(0).normal(size=200)
    data = pd.DataFrame({"x": x, "y": np.exp(x) + noise, "ex": np.exp(x)})
    assert box_cox_lambdas("y ~ ex", data[data["y"] > 0])[1] == pytest.approx(1, abs=0.05)
    data["twice"] = 2 * data["ex"]    # collinear predictors do not matter
    assert box_cox_lambdas("y ~ ex + twice", data) == box_cox_lambdas("y ~ ex", data)
    data["y"] *= 1e6    # nor do the units
    assert box_cox_lambdas("y ~ ex", data)[1] == pytest.approx(1, abs=0.05)


def test_box_cox_edge_cases():
    data = pd.DataFrame({"x": [1.0, 2, 3, 4], "same": 5.0, "line": [2.0, 4, 6, 8],
                         "steep": [1.0, 2.1, 3.0, 4.1]})
    with pytest.raises(ValueError, match="constant"):
        ravix.box_cox(ravix.ols("same ~ x", data=data))
    for response in ("line", "steep"):    # a perfect fit, and a very small sample
        assert ravix.box_cox(ravix.ols(f"{response} ~ x", data=data), show=False)


@pytest.mark.parametrize("convert", [
    lambda v: pd.Series(v, dtype=float),
    lambda v: pd.Series(v, dtype="Float64"),
    lambda v: pd.DataFrame({"v": v}),
    lambda v: np.array(v, dtype=float),
    list,
])
def test_shapiro_drops_missing_values(convert, capsys):
    """A missing value used to give a p-value of NaN and the result "Non-normal"."""
    complete = [2.1, 3.4, 2.8, 3.9, 3.1, 2.6, 3.3]
    ravix.shapiro(complete)
    expected = capsys.readouterr().out
    assert "Normal (p >= 0.05)" in expected and "dropped" not in expected

    ravix.shapiro(convert([None, *complete, None]))
    assert capsys.readouterr().out == "2 missing values dropped.\n" + expected
    result = ravix.shapiro(convert([*complete, None]), return_dict=True)
    assert capsys.readouterr().out == ""
    assert (result["test_statistic"], result["p_value"]) == tuple(stats.shapiro(complete))


@pytest.mark.parametrize("values, message", [
    ([1, 2, np.inf, 4], "infinite values"),
    (["a", "b", "c"], "must be numeric"),
])
def test_shapiro_rejects_unusable_values(values, message):
    with pytest.raises(ValueError, match=message):
        ravix.shapiro(values)


@pytest.mark.parametrize("name", ["anova_test", "tukey", "confusion", "roc"])
def test_new_functions_are_exported(name):
    assert name in ravix.__all__ and callable(getattr(ravix, name))


# ======================================================================
# Hypothesis tests and confidence intervals
# ======================================================================

ALTERNATIVES = ["two-sided", "less", "greater"]
rng = np.random.default_rng(1)
X = rng.normal(52, 8, 30)
Y = rng.normal(48, 12, 22)
Z = X + rng.normal(1, 3, 30)

DESIGNS = [
    ((X,), {}, lambda alt: stats.ttest_1samp(X, 0, alternative=alt)),
    ((X, Z), {"paired": True}, lambda alt: stats.ttest_rel(X, Z, alternative=alt)),
    ((X, Y), {}, lambda alt: stats.ttest_ind(X, Y, equal_var=False, alternative=alt)),
    ((X, Y), {"equal_var": True}, lambda alt: stats.ttest_ind(X, Y, alternative=alt)),
]


@pytest.mark.parametrize("args, kwargs, scipy_test", DESIGNS)
@pytest.mark.parametrize("alt", ALTERNATIVES)
def test_t_test_matches_scipy(args, kwargs, scipy_test, alt):
    r = ravix.t_test(*args, **kwargs, alternative=alt, return_dict=True)
    e = scipy_test(alt)
    np.testing.assert_allclose([r["test_statistic"], r["p_value"], r["df"]],
                               [e.statistic, e.pvalue, e.df])


@pytest.mark.parametrize("args, kwargs, scipy_test", DESIGNS)
@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_t_ci_matches_scipy(args, kwargs, scipy_test, level):
    r = ravix.t_ci(*args, **kwargs, level=level, return_dict=True)
    e = scipy_test("two-sided").confidence_interval(level)
    np.testing.assert_allclose([r["lower"], r["upper"]], [e.low, e.high])
    assert r["upper"] - r["estimate"] == pytest.approx(r["margin_of_error"])


def test_null_values():
    assert ravix.t_test(X, mu=50, return_dict=True)["p_value"] == pytest.approx(
        stats.ttest_1samp(X, 50).pvalue)
    assert ravix.t_test(X, Y, mu=2, return_dict=True)["p_value"] == pytest.approx(
        stats.ttest_ind(X - 2, Y, equal_var=False).pvalue)


@pytest.mark.parametrize("f", [ravix.t_test, ravix.t_ci])
def test_formula_and_group_order(f, capsys):
    df = pd.DataFrame({"spend": np.r_[X, Y], "group": ["B"] * 30 + ["A"] * 22})
    r = f("spend ~ group", data=df, return_dict=True)
    assert r["estimate"] == pytest.approx(Y.mean() - X.mean())
    assert f("spend ~ group", df, return_dict=True) == r
    f("spend ~ group", data=df)
    assert "Difference          : A - B\n" in capsys.readouterr().out
    df["group"] = pd.Categorical(df["group"], ["B", "A", "unused"])
    r = f("spend ~ group", data=df, return_dict=True)
    assert r["estimate"] == pytest.approx(X.mean() - Y.mean())
    f("spend ~ group", data=df)
    assert "Difference          : B - A\n" in capsys.readouterr().out
    f(pd.Series(X, name="before"), pd.Series(Z, name="after"), paired=True)
    assert "Difference          : before - after\n" in capsys.readouterr().out
    f(X)
    assert "Difference" not in capsys.readouterr().out


def test_missing_values():
    x, z = X.copy(), Z.copy()
    x[0] = z[1] = np.nan
    assert ravix.t_test(x, mu=50, return_dict=True)["n"] == 29
    assert ravix.z_ci(x, sigma=8, return_dict=True)["n"] == 29
    r = ravix.t_test(x, z, paired=True, return_dict=True)
    assert r["n"] == 28
    assert r["p_value"] == pytest.approx(stats.ttest_rel(X[2:], Z[2:]).pvalue)


def test_z_hand_computed():
    # z = (52 - 50) / (8 / sqrt(64)) = 2; p = 2(1 - 0.97725) = 0.0455
    r = ravix.z_test(xbar=52, n=64, mu=50, sigma=8, return_dict=True)
    assert r["test_statistic"] == pytest.approx(2)
    assert r["p_value"] == pytest.approx(0.0455, abs=1e-4)
    # 52 +/- 1.96 * 1
    r = ravix.z_ci(xbar=52, n=64, sigma=8, return_dict=True)
    assert (r["lower"], r["upper"]) == pytest.approx((50.04, 53.96), abs=1e-3)


def test_z_data_matches_summary_statistics():
    summary = dict(xbar=X.mean(), n=30, sigma=8, return_dict=True)
    assert ravix.z_test(X, mu=50, sigma=8, return_dict=True) == pytest.approx(
        ravix.z_test(mu=50, **summary))
    assert ravix.z_ci(X, sigma=8, return_dict=True) == pytest.approx(ravix.z_ci(**summary))


@pytest.mark.parametrize("alt", ALTERNATIVES)
def test_prop_test(alt):
    r = ravix.prop_test(58, 100, p=0.5, alternative=alt, return_dict=True)
    names = {"less": "smaller", "greater": "larger"}
    z, p = proportions_ztest(58, 100, 0.5, names.get(alt, alt), prop_var=0.5)
    assert r["test_statistic"] == pytest.approx(1.6)
    assert r["test_statistic"] == pytest.approx(z)
    assert r["p_value"] == pytest.approx(p)


@pytest.mark.parametrize("count, n", [(58, 100), (0, 20), (20, 20), (1, 15), (900, 1000)])
@pytest.mark.parametrize("method, other", [("wilson", "wilson"), ("simple", "normal")])
def test_prop_ci_matches_statsmodels(count, n, method, other):
    r = ravix.prop_ci(count, n, level=0.9, method=method, return_dict=True)
    np.testing.assert_allclose([r["lower"], r["upper"]],
                               proportion_confint(count, n, 0.1, other), atol=1e-12)


def test_prop_ci_defaults_to_wilson_and_simple_matches_hand_calculation():
    assert ravix.prop_ci(58, 100, return_dict=True)["method"] == "wilson"
    # 0.58 +/- 1.96 * sqrt(0.58 * 0.42 / 100)
    r = ravix.prop_ci(58, 100, method="simple", return_dict=True)
    assert (r["lower"], r["upper"]) == pytest.approx((0.4833, 0.6767), abs=1e-4)


def test_wilson_endpoints_are_where_prop_test_changes_its_decision():
    r = ravix.prop_ci(58, 100, return_dict=True)
    for p in (r["lower"], r["upper"]):
        assert ravix.prop_test(58, 100, p=p, return_dict=True)["p_value"] == pytest.approx(0.05)


CALLS = [
    (ravix.t_test, (X,), {"mu": 50}), (ravix.z_test, (X,), {"mu": 50, "sigma": 8}),
    (ravix.prop_test, (58, 100), {"p": 0.5}), (ravix.t_ci, (X,), {}),
    (ravix.z_ci, (X,), {"sigma": 8}), (ravix.prop_ci, (58, 100), {}),
]


@pytest.mark.parametrize("f, args, kwargs", CALLS)
def test_print_or_return_never_both(f, args, kwargs, capsys):
    assert f(*args, **kwargs) is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == lines[-1] == "=" * 55
    assert all(line[20:22] == ": " for line in lines[2:-1])
    assert isinstance(f(*args, **kwargs, return_dict=True), dict)
    assert capsys.readouterr().out == ""


def test_one_sample_test_layout_matches_shapiro(capsys):
    def labels(call):
        call()
        return [line.split(":")[0] for line in capsys.readouterr().out.splitlines()[1:]]
    expected = labels(lambda: ravix.shapiro(X))
    expected.insert(1, "Tail                ")    # the only other line
    for f, args, kwargs in CALLS[:3]:
        assert labels(lambda: f(*args, **kwargs)) == expected


@pytest.mark.parametrize("call, message", [
    (lambda: ravix.z_test(X, mu=50), "use t_test"),
    (lambda: ravix.z_ci(X), "use t_ci"),
    (lambda: ravix.z_test(xbar=5, sigma=1), "xbar, sigma, and n"),
    (lambda: ravix.z_ci(X, xbar=5, n=3, sigma=1), "not both"),
    (lambda: ravix.t_test(X, 50), "use mu="),
    (lambda: ravix.t_test([0.1] * 6, mu=1), "no variation"),
    (lambda: ravix.t_ci([5]), "at least 2"),
    (lambda: ravix.t_test(X, Y, paired=True), "same length"),
    (lambda: ravix.t_test(X, alternative="larger"), "alternative"),
    (lambda: ravix.t_ci(X, level=95), "such as 0.95"),
    (lambda: ravix.t_test("a ~ g", data=pd.DataFrame({"a": [1, 2, 3], "g": list("abc")})), "found 3"),
    (lambda: ravix.t_test("a ~ h", data=pd.DataFrame({"a": [1]})), "not found"),
    (lambda: ravix.prop_test(0.58, 100, p=0.5), "whole number"),
    (lambda: ravix.prop_test(58, 100, p=1), "between 0 and 1"),
    (lambda: ravix.t_test(xbar=5, n=9), "xbar, s, and n"),
    (lambda: ravix.t_test(X, s=8), "omit xbar, s, and n"),
    (lambda: ravix.t_test(xbar=[5, 6], s=2, n=[9, 9]), "same number of samples"),
    (lambda: ravix.t_test(xbar=5, s=0, n=9), "s must be positive"),
    (lambda: ravix.t_test(xbar=5, s=1, n=1), "at least 2"),
    (lambda: ravix.t_test(xbar=5, s=1, n=9, paired=True), "for the differences"),
    (lambda: ravix.t_test(X, equal_var=True), "two independent"),
    (lambda: ravix.z_test(X, sigma=[8, 6]), "two independent"),
    (lambda: ravix.z_test(X, 50, sigma=8), "use mu="),
    (lambda: ravix.t_test(), "either a sample"),
    (lambda: ravix.prop_test(58, 100), "is required"),
    (lambda: ravix.prop_test([58, 45], [100, 100], p=0.5), "Omit p"),
    (lambda: ravix.prop_test([58, 45], 100), "same number"),
    (lambda: ravix.prop_test([0, 0], [10, 10]), "no variation"),
    (lambda: ravix.prop_ci(58, 100, method="wald"), "'wilson' or 'simple'"),
])
def test_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("ev", [True, False])
@pytest.mark.parametrize("f", [ravix.t_test, ravix.t_ci])
def test_t_summary_statistics_match_data(f, ev):
    one = dict(xbar=X.mean(), s=X.std(ddof=1), n=30)
    two = dict(xbar=[X.mean(), Y.mean()], s=[X.std(ddof=1), Y.std(ddof=1)], n=[30, 22])
    for data, summary, kw in [((X,), one, {}), ((X, Y), two, {"equal_var": ev})]:
        a, b = f(*data, **kw, return_dict=True), f(**summary, **kw, return_dict=True)
        for k in a.keys() - {"group1", "group2"}:
            assert a[k] == pytest.approx(b[k])


def test_two_sample_z():
    # se = sqrt(8^2/64 + 6^2/12) = 2; z = (54 - 50) / 2 = 2
    kw = dict(xbar=[54, 50], sigma=[8, 6], n=[64, 12], return_dict=True)
    assert ravix.z_test(**kw)["test_statistic"] == pytest.approx(2)
    r = ravix.z_ci(**kw)
    assert (r["lower"], r["upper"]) == pytest.approx((0.08, 7.92), abs=1e-3)
    df = pd.DataFrame({"spend": np.r_[X, Y], "group": ["A"] * 30 + ["B"] * 22})
    a = ravix.z_test("spend ~ group", data=df, sigma=[8, 12], return_dict=True)
    assert a["test_statistic"] == pytest.approx(
        (X.mean() - Y.mean()) / np.sqrt(64 / 30 + 144 / 22))
    assert ravix.z_test(X, Y, sigma=8, return_dict=True)["std_error"] == pytest.approx(
        8 * np.sqrt(1 / 30 + 1 / 22))


def test_paired_z_equals_one_sample_z_on_differences():
    a = ravix.z_test(X, Z, sigma=3, paired=True, return_dict=True)
    b = ravix.z_test(X - Z, mu=0, sigma=3, return_dict=True)
    assert a["p_value"] == pytest.approx(b["p_value"])


def test_t_and_z_arguments_match():
    names = lambda f: list(inspect.signature(f).parameters)
    for t, z in [(ravix.t_test, ravix.z_test), (ravix.t_ci, ravix.z_ci)]:
        expected = ["sigma" if a == "s" else a for a in names(t) if a != "equal_var"]
        assert names(z) == expected


@pytest.mark.parametrize("alt", ALTERNATIVES)
def test_two_proportion_test(alt):
    r = ravix.prop_test([58, 45], [100, 90], alternative=alt, return_dict=True)
    names = {"less": "smaller", "greater": "larger"}
    z, p = proportions_ztest([58, 45], [100, 90], alternative=names.get(alt, alt))
    assert (r["test_statistic"], r["p_value"]) == pytest.approx((z, p))


@pytest.mark.parametrize("count, n", [([58, 45], [100, 90]), ([0, 3], [20, 25]), ([1, 14], [15, 15])])
@pytest.mark.parametrize("method, other", [("wilson", "newcomb"), ("simple", "wald")])
def test_two_proportion_ci(count, n, method, other):
    r = ravix.prop_ci(count, n, method=method, return_dict=True)
    e = confint_proportions_2indep(count[0], n[0], count[1], n[1], method=other)
    np.testing.assert_allclose([r["lower"], r["upper"]], np.clip(e, -1, 1), atol=1e-10)


def test_lists_tuples_arrays_and_series_are_equivalent():
    results = [
        (ravix.t_test(xbar=c([52, 48]), s=c([8, 12]), n=c([30, 22]), return_dict=True),
         ravix.z_ci(xbar=c([52, 48]), sigma=c([8, 12]), n=c([30, 22]), return_dict=True),
         ravix.prop_test(c([58, 45]), c([100, 90]), return_dict=True),
         ravix.prop_ci(c([58, 45]), c([100, 90]), return_dict=True))
        for c in (list, tuple, np.array, pd.Series)
    ]
    assert all(r == results[0] for r in results)


ONE_SAMPLE = [(ravix.t_test, (X,), {}), (ravix.t_test, (), dict(xbar=52, s=8, n=30)),
              (ravix.z_test, (X,), dict(sigma=8)), (ravix.z_test, (), dict(xbar=52, sigma=8, n=30))]
NO_WARNING = [(f, a, {**k, "mu": 0}) for f, a, k in ONE_SAMPLE] + [
    (ravix.t_test, (X, Y), {}), (ravix.t_test, (X, Z), dict(paired=True)),
    (ravix.t_test, (), dict(xbar=[52, 48], s=[8, 12], n=[30, 22])),
    (ravix.z_test, (X, Y), dict(sigma=8)), (ravix.z_test, (X, Z), dict(sigma=3, paired=True)),
]


@pytest.mark.parametrize("f, args, kwargs", ONE_SAMPLE)
def test_omitted_mu_warns_for_one_sample(f, args, kwargs):
    with pytest.warns(UserWarning, match="testing H0: mu = 0") as record:
        r = f(*args, **kwargs, return_dict=True)
    assert record[0].filename == __file__
    assert r == f(*args, **kwargs, mu=0, return_dict=True)


@pytest.mark.parametrize("f, args, kwargs", NO_WARNING)
def test_no_mu_warning_otherwise(f, args, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f(*args, **kwargs, return_dict=True)


def test_package_docstring():
    assert ravix.__doc__.strip().startswith("Ravix Package")


# chisq_test()

@pytest.mark.parametrize("table", [[[30, 20], [25, 45]], [[20, 30, 25], [35, 15, 40], [12, 18, 22]]])
def test_chisq_independence_matches_scipy(table):
    r = ravix.chisq_test(table, return_dict=True)
    e = stats.chi2_contingency(table, correction=False)
    assert (r["test_statistic"], r["p_value"], r["df"]) == pytest.approx(
        (e.statistic, e.pvalue, e.dof))
    np.testing.assert_allclose(r["expected"], e.expected_freq)


def test_chisq_yates_matches_scipy():
    r = ravix.chisq_test([[30, 20], [25, 45]], correct=True, return_dict=True)
    e = stats.chi2_contingency([[30, 20], [25, 45]], correction=True)
    assert (r["test_statistic"], r["p_value"]) == pytest.approx((e.statistic, e.pvalue))


def test_chisq_equals_squared_z_from_prop_test():
    c = ravix.chisq_test([[58, 42], [45, 55]], return_dict=True)
    z = ravix.prop_test([58, 45], [100, 100], return_dict=True)
    assert c["test_statistic"] == pytest.approx(z["test_statistic"] ** 2)
    assert c["p_value"] == pytest.approx(z["p_value"])


def test_chisq_goodness_of_fit():
    # expected 40, 35, 25: 25/40 + 9/35 + 4/25 = 1.0421
    r = ravix.chisq_test([45, 32, 23], p=[0.40, 0.35, 0.25], return_dict=True)
    assert r["test_statistic"] == pytest.approx(1.0421, abs=1e-4)
    assert r["df"] == 2 and r["n"] == 100
    np.testing.assert_allclose(r["expected"], [40, 35, 25])
    e = stats.chisquare([45, 32, 23])
    r = ravix.chisq_test([45, 32, 23], return_dict=True)
    assert (r["test_statistic"], r["p_value"]) == pytest.approx((e.statistic, e.pvalue))


def test_chisq_keeps_labels_and_matches_p_by_label():
    df = pd.DataFrame({"region": list("NNNSSS") * 10, "churn": list("YNNYYN") * 10})
    table = pd.crosstab(df.region, df.churn)
    expected = ravix.chisq_test(table, return_dict=True)["expected"]
    assert expected.index.equals(table.index) and expected.columns.equals(table.columns)

    counts = pd.Series([45, 32, 23], index=["b", "a", "c"])
    by_list = ravix.chisq_test(counts, p=[0.40, 0.35, 0.25], return_dict=True)
    by_label = ravix.chisq_test(counts, p={"a": 0.35, "b": 0.40, "c": 0.25}, return_dict=True)
    assert by_label["test_statistic"] == pytest.approx(by_list["test_statistic"])
    assert list(by_label["expected"].index) == ["b", "a", "c"]
    one_column = ravix.chisq_test(counts.to_frame(), p=[0.40, 0.35, 0.25], return_dict=True)
    assert one_column["test_statistic"] == pytest.approx(by_list["test_statistic"])


def test_chisq_warns_for_small_expected_counts():
    with pytest.warns(UserWarning, match="below 5") as record:
        ravix.chisq_test([[3, 2], [4, 6]], return_dict=True)
    assert record[0].filename == __file__


def test_chisq_layout_matches_t_test(capsys):
    assert ravix.chisq_test([[30, 20], [25, 45]]) is None
    chisq = capsys.readouterr().out.splitlines()
    ravix.t_test(X, mu=50)
    t = [line for line in capsys.readouterr().out.splitlines() if not line.startswith("Tail")]
    assert [a.split(":")[0] for a in chisq[1:]] == [a.split(":")[0] for a in t[1:]]
    assert chisq[0] == "Chi-Square Test of Independence"


@pytest.mark.parametrize("call, message", [
    (lambda: ravix.chisq_test([45, 32, 23], p=[40, 35, 25]), "sum to 1"),
    (lambda: ravix.chisq_test([45, 32, 23], p=[0.5, 0.5]), "each of the 3"),
    (lambda: ravix.chisq_test([[30, 20], [25, 45]], p=[0.5, 0.5]), "only to a goodness-of-fit"),
    (lambda: ravix.chisq_test([0.45, 0.32, 0.23]), "not percentages"),
    (lambda: ravix.chisq_test([[30, 0], [25, 0]]), "no counts"),
    (lambda: ravix.chisq_test([[30, 20, 50], [25, 45, 70], [55, 65, 120]]), "totals"),
    (lambda: ravix.chisq_test(["a", "b"]), "crosstab"),
    (lambda: ravix.chisq_test([45]), "at least 2"),
    (lambda: ravix.chisq_test([45, 32, 23], correct=True), "2x2"),
])
def test_chisq_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_chisq_equal_counts_are_not_mistaken_for_totals():
    assert ravix.chisq_test([[10, 10], [10, 10]], return_dict=True)["p_value"] == pytest.approx(1)


@pytest.mark.parametrize("f", [ravix.t_test, ravix.t_ci])
def test_two_sample_t_defaults_to_welch_and_names_the_method(f, capsys):
    default, pooled = f(X, Y, return_dict=True), f(X, Y, equal_var=True, return_dict=True)
    assert default == f(X, Y, equal_var=False, return_dict=True)
    assert default["df"] != pooled["df"] == len(X) + len(Y) - 2
    f(X, Y)
    assert "(Welch)" in capsys.readouterr().out.splitlines()[0]
    f(X, Y, equal_var=True)
    assert "(Pooled)" in capsys.readouterr().out.splitlines()[0]


# Three groups with unequal sample sizes and variances

group_rng = np.random.default_rng(7)
GROUPS = {"a": group_rng.normal(10, 1, 8), "b": group_rng.normal(12, 4, 15), "c": group_rng.normal(9, 9, 6)}
DATA = pd.DataFrame({"y": np.concatenate(list(GROUPS.values())),
                     "g": np.repeat(list(GROUPS), [len(v) for v in GROUPS.values()])})


def printed(function, args, kwargs, capsys):
    """Printed 'label : value' lines as a dictionary."""
    assert function(*args, **kwargs) is None
    lines = capsys.readouterr().out.splitlines()
    return {line[:20].strip(): line[22:] for line in lines if line[20:22] == ": "}


# Printed output

TESTS = [
    (ravix.t_test, (X,), {"mu": 49}),
    (ravix.t_test, (X, Y), {}),
    (ravix.t_test, (X, Y), {"equal_var": True, "alternative": "greater"}),
    (ravix.t_test, (X, Z), {"paired": True}),
    (ravix.z_test, (X,), {"mu": 49, "sigma": 8}),
    (ravix.z_test, (X, Y), {"sigma": [8, 12]}),
    (ravix.prop_test, (45, 100), {"p": 0.5}),
    (ravix.prop_test, ([45, 50], [100, 90]), {}),
    (ravix.chisq_test, ([[30, 20], [25, 45]],), {}),
    (ravix.chisq_test, ([45, 32, 23],), {"p": [0.40, 0.35, 0.25]}),
    (ravix.anova_test, ("y ~ g", DATA), {}),
    (ravix.anova_test, ("y ~ g", DATA), {"equal_var": True}),
]


@pytest.mark.parametrize("function, args, kwargs", TESTS)
def test_printed_test_matches_dictionary(function, args, kwargs, capsys):
    result = function(*args, **kwargs, return_dict=True)
    p_value = result["p_value"]
    output = printed(function, args, kwargs, capsys)
    assert output["Test Statistic"] == f"{result['test_statistic']:.4f}"
    assert output["p-value"] == f"{p_value:.4g}"

    # The decision changes on either side of the p-value
    for alpha, decision in [(p_value * 0.9, "Fail to reject H0 (p >= "),
                            (p_value + (1 - p_value) * 0.1, "Reject H0 (p < ")]:
        output = printed(function, args, {**kwargs, "alpha": alpha}, capsys)
        assert output["Result"] == f"{decision}{alpha})"


INTERVALS = [
    (ravix.t_ci, (X,), {}, "Sample Mean"),
    (ravix.t_ci, (X, Y), {}, "Mean Difference"),
    (ravix.t_ci, (X, Z), {"paired": True}, "Mean Difference"),
    (ravix.z_ci, (X,), {"sigma": 8}, "Sample Mean"),
    (ravix.z_ci, (X, Y), {"sigma": 8}, "Mean Difference"),
    (ravix.prop_ci, (58, 100), {}, "Sample Proportion"),
    (ravix.prop_ci, (58, 100), {"method": "simple"}, "Sample Proportion"),
    (ravix.prop_ci, ([58, 45], [100, 90]), {}, "Sample Difference"),
    (ravix.prop_ci, ([58, 45], [100, 90]), {"method": "simple"}, "Sample Difference"),
]


@pytest.mark.parametrize("function, args, kwargs, label", INTERVALS)
@pytest.mark.parametrize("level, title", [(0.95, "95% CI"), (0.9, "90% CI"), (0.995, "99.5% CI")])
def test_printed_interval_matches_dictionary(function, args, kwargs, label, level, title, capsys):
    kwargs = {**kwargs, "level": level}
    result = function(*args, **kwargs, return_dict=True)
    output = printed(function, args, kwargs, capsys)
    assert output[label] == f"{result['estimate']:.4f}"
    assert output[title] == f"({result['lower']:.4f}, {result['upper']:.4f})"
    assert ("Margin of Error" in output) == ("margin_of_error" in result)
    if "margin_of_error" in result:
        assert output["Margin of Error"] == f"{result['margin_of_error']:.4f}"
    assert ("Difference" in output) == ("Difference" in label)


@pytest.mark.parametrize("equal_var", [False, True])
def test_printed_tukey_matches_dictionary(equal_var, capsys):
    options = dict(data=DATA, equal_var=equal_var, level=0.9)
    comparisons = ravix.tukey("y ~ g", return_dict=True, **options)["comparisons"]
    ravix.tukey("y ~ g", **options)
    lines = capsys.readouterr().out.splitlines()
    assert "90% CI Lower" in lines[2] and "90% CI Upper" in lines[2]
    for line, row in zip(lines[3:6], comparisons.itertuples()):
        p_value = "< 0.0001" if row.p_value < 0.0001 else f"{row.p_value:.4f}"
        assert re.split(r"  +", line) == [
            f"{row.group1} - {row.group2}", f"{row.difference:.4f}",
            f"{row.lower:.4f}", f"{row.upper:.4f}", p_value]


# Independent calculations with unequal sample sizes and variances

def test_welch_anova_matches_statsmodels():
    result = ravix.anova_test("y ~ g", DATA, return_dict=True)
    expected = anova_oneway(list(GROUPS.values()), use_var="unequal", welch_correction=True)
    assert result["test_statistic"] == pytest.approx(expected.statistic)
    assert (result["df1"], result["df2"]) == pytest.approx((expected.df_num, expected.df_denom))
    assert result["p_value"] == pytest.approx(expected.pvalue)


@pytest.mark.parametrize("equal_var", [False, True])
def test_every_pairwise_comparison(equal_var):
    table = ravix.tukey("y ~ g", DATA, equal_var=equal_var, return_dict=True)["comparisons"]
    assert list(zip(table["group1"], table["group2"])) == [("a", "b"), ("a", "c"), ("b", "c")]
    df_error = len(DATA) - 3
    mse = sum(((v - v.mean()) ** 2).sum() for v in GROUPS.values()) / df_error
    for row in table.itertuples():
        first, second = GROUPS[row.group1], GROUPS[row.group2]
        difference = first.mean() - second.mean()
        if equal_var:    # Tukey-Kramer
            std_error = np.sqrt(mse * (1 / len(first) + 1 / len(second)))
            df = df_error
        else:            # Games-Howell uses each pair's Welch t-test
            welch = stats.ttest_ind(first, second, equal_var=False)
            std_error, df = difference / welch.statistic, welch.df
        q = np.abs(difference) / std_error * np.sqrt(2)
        margin = stats.studentized_range.ppf(0.95, 3, df) * std_error / np.sqrt(2)
        assert row.difference == pytest.approx(difference)
        assert (row.lower, row.upper) == pytest.approx((difference - margin, difference + margin))
        assert row.p_value == pytest.approx(stats.studentized_range.sf(q, 3, df))


# Returned details, small samples, and input limits

def test_returned_group_details():
    for function, options in [(ravix.t_test, {}), (ravix.t_ci, {}),
                              (ravix.z_test, {"sigma": 5}), (ravix.z_ci, {"sigma": 5})]:
        r = function("y ~ g", DATA[DATA["g"] != "c"], return_dict=True, **options)
        assert (r["group1"], r["group2"], r["n1"], r["n2"]) == ("a", "b", 8, 15)
        assert (r["xbar1"], r["xbar2"]) == pytest.approx(
            (GROUPS["a"].mean(), GROUPS["b"].mean()))
        assert r["estimate"] == pytest.approx(r["xbar1"] - r["xbar2"])
    for function in (ravix.prop_test, ravix.prop_ci):
        r = function([58, 45], [100, 90], return_dict=True)
        assert (r["n1"], r["n2"], r["phat1"], r["phat2"]) == pytest.approx((100, 90, 0.58, 0.5))
        assert function(58, 100, return_dict=True, **(
            {"p": 0.5} if function is ravix.prop_test else {}))["n"] == 100


def test_smallest_samples():
    assert ravix.t_test([1, 3], mu=0, return_dict=True)["p_value"] == pytest.approx(
        stats.ttest_1samp([1, 3], 0).pvalue)
    assert ravix.t_ci(xbar=2, s=1, n=2, return_dict=True)["df"] == 1
    assert ravix.z_test([5], mu=3, sigma=1, return_dict=True)["test_statistic"] == pytest.approx(2)
    assert ravix.chisq_test([60, 40], return_dict=True)["test_statistic"] == pytest.approx(4)


def test_dataframe_column_is_accepted():
    frame = pd.DataFrame({"x": X, "z": Z})
    assert ravix.t_test(frame[["x"]], mu=50, return_dict=True) == ravix.t_test(
        X, mu=50, return_dict=True)
    with pytest.raises(ValueError, match="single column"):
        ravix.t_test(frame, mu=50)


def test_expected_counts_of_exactly_5_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ravix.chisq_test([4, 6], return_dict=True)
    with pytest.warns(UserWarning, match="below 5"):
        ravix.chisq_test([4, 5], return_dict=True)


def test_only_one_set_of_totals_is_not_rejected():
    table = [[10, 20, 30], [15, 25, 35], [25, 45, 65]]    # last row is a sum, last column is not
    assert ravix.chisq_test(table, return_dict=True)["df"] == 4


@pytest.mark.parametrize("call, message", [
    (lambda: ravix.t_test(X, mu=50, alpha=0), "alpha"),
    (lambda: ravix.t_test(X, mu=50, alpha=1), "alpha"),
    (lambda: ravix.t_ci(X, level=0), "level"),
    (lambda: ravix.t_ci(X, level=1), "level"),
    (lambda: ravix.t_ci(xbar=5, s=1, n=9.5), "whole number"),
    (lambda: ravix.t_ci(xbar=[1, 2, 3], s=[1, 1, 1], n=[5, 5, 5]), "xbar must be one number"),
    (lambda: ravix.t_ci([1, np.inf, 3]), "infinite"),
    (lambda: ravix.t_ci(["a", "b"]), "numeric"),
    (lambda: ravix.z_ci(X, sigma=0), "sigma must be positive"),
    (lambda: ravix.prop_test(58, 100, p=0), "between 0 and 1"),
    (lambda: ravix.prop_test(101, 100, p=0.5), "between 0 and n"),
    (lambda: ravix.prop_ci([1, 2, 3], [9, 9, 9]), "one or two samples"),
    (lambda: ravix.chisq_test([45, -1]), "whole numbers"),
    (lambda: ravix.chisq_test([45, np.nan]), "missing or infinite"),
    (lambda: ravix.chisq_test([0, 0]), "nonzero"),
    (lambda: ravix.chisq_test([45, 55], p=[0, 1]), "greater than 0"),
    (lambda: ravix.chisq_test([45, 55], p=[0.5, 0.6]), "sum to 1"),
    (lambda: ravix.chisq_test(pd.Series([45, 55], index=["a", "b"]), p={"a": 0.5, "c": 0.5}),
     "labels of p"),
])
def test_input_limits(call, message):
    with pytest.raises(ValueError, match=message):
        call()
