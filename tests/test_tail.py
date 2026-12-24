"""Tests for the tail and alternative arguments of the hypothesis tests."""

import inspect

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import ravix

X = np.array([5.1, 4.8, 6.2, 5.9, 5.5, 6.8, 4.9, 6.1])
Y = np.array([4.2, 5.0, 4.4, 5.3, 3.9, 4.8, 5.1])
DATA = pd.DataFrame({"y": [*X, *Y], "g": ["a"] * len(X) + ["b"] * len(Y)})

# Each test, with its p-value function
TESTS = [
    pytest.param(lambda **k: ravix.t_test(X, mu=5, **k), stats.t(7), id="t one-sample"),
    pytest.param(lambda **k: ravix.t_test(X, Y, equal_var=True, **k), stats.t(13), id="t pooled"),
    pytest.param(lambda **k: ravix.t_test(X[:7], Y, paired=True, **k), stats.t(6), id="t paired"),
    pytest.param(lambda **k: ravix.t_test(formula="y ~ g", data=DATA, equal_var=True, **k),
                 stats.t(13), id="t formula"),
    pytest.param(lambda **k: ravix.t_test(mu=50, xbar=48, s=8, n=30, **k), stats.t(29),
                 id="t summary"),
    pytest.param(lambda **k: ravix.z_test(X, mu=5, sigma=1, **k), stats.norm, id="z one-sample"),
    pytest.param(lambda **k: ravix.z_test(X, Y, sigma=1, **k), stats.norm, id="z two-sample"),
    pytest.param(lambda **k: ravix.prop_test(42, 100, p=0.5, **k), stats.norm, id="proportion"),
    pytest.param(lambda **k: ravix.prop_test([58, 45], [100, 90], **k), stats.norm,
                 id="two proportions"),
]
RIGHT = [{"tail": "right"}, {"alternative": "greater"}, {"alternative": ">"}]
LEFT = [{"tail": "left"}, {"alternative": "less"}, {"alternative": "<"}]
TWO = [{"tail": "two"}, {"tail": "2"}, {"tail": 2}, {"tail": np.int64(2)},
       {"alternative": "two-sided"}, {"alternative": "!="}, {}]


@pytest.mark.parametrize("test, dist", TESTS)
def test_every_spelling_gives_the_same_p_value(test, dist):
    for spellings, p_value in [
        (RIGHT, dist.sf),
        (LEFT, dist.cdf),
        (TWO, lambda statistic: 2 * dist.sf(abs(statistic))),
    ]:
        for options in spellings:
            result = test(return_dict=True, **options)
            assert result["p_value"] == pytest.approx(p_value(result["test_statistic"]))


@pytest.mark.parametrize("test, dist", TESTS)
def test_tail_errors(test, dist):
    for tail in ("Right", "upper", "greater", ">", 1, 3, True, 2.5, ["right"]):
        with pytest.raises(ValueError, match="tail must be 'right', 'left', or 'two'"):
            test(tail=tail)
    for alternative in ("right", "two", "2", 2, ">=", "=", ["less"]):
        with pytest.raises(ValueError, match="alternative must be"):
            test(alternative=alternative)
    for alternative in ("greater", "less", "two-sided"):    # even if they agree
        with pytest.raises(ValueError, match="either tail or alternative, not both"):
            test(tail="right", alternative=alternative)


def test_direction_of_each_tail():
    """The sample mean is above mu, so the right-tailed p-value is the small one."""
    p = {tail: ravix.t_test(X, mu=5, tail=tail, return_dict=True)["p_value"]
         for tail in ("right", "left", "two")}
    assert p["right"] < 0.05 < p["left"]
    assert p["two"] == pytest.approx(2 * p["right"])
    assert p["right"] + p["left"] == pytest.approx(1)


@pytest.mark.parametrize("test, dist", TESTS)
def test_printed_output_names_the_tail(test, dist, capsys):
    for spellings, name in [(RIGHT, "Right"), (LEFT, "Left"), (TWO, "Two")]:
        for options in spellings:
            test(**options)
            lines = capsys.readouterr().out.splitlines()
            tail = f"Tail                : {name}"
            assert lines.count(tail) == 1
            assert lines[lines.index(tail) + 1].startswith("Test Statistic      : ")


def test_printed_p_value_uses_the_tail(capsys):
    ravix.prop_test(58, 100, p=0.5)
    assert "p-value             : 0.1096" in capsys.readouterr().out
    ravix.prop_test(58, 100, p=0.5, tail="right")
    assert "p-value             : 0.0548" in capsys.readouterr().out


def test_tail_can_be_supplied_by_position_but_alternative_cannot():
    expected = ravix.prop_test(58, 100, p=0.5, tail="left", return_dict=True)
    assert ravix.prop_test(58, 100, 0.5, "left", return_dict=True) == expected
    assert ravix.prop_test(58, 100, 0.5, alternative="less", return_dict=True) == expected
    with pytest.raises(ValueError, match="tail must be 'right', 'left', or 'two'"):
        ravix.prop_test(58, 100, 0.5, "less")
    with pytest.raises(ValueError, match="tail must be 'right', 'left', or 'two'"):
        ravix.prop_test(58, 100, 0.5, "greater")
    assert ravix.prop_test(58, 100, 0.5, alternative="greater", return_dict=True)


@pytest.mark.parametrize("value", ["greater", "less", "two-sided", ">", "<", "!="])
def test_tail_error_suggests_alternative(value):
    message = f"tail must be 'right', 'left', or 'two', or use alternative='{value}'."
    for call in (lambda: ravix.prop_test(58, 100, 0.5, value), lambda: ravix.t_test(X, tail=value),
                 lambda: ravix.z_test(X, sigma=1, tail=value)):
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == message
    ravix.prop_test(58, 100, 0.5, alternative=value)    # the suggestion works

    with pytest.raises(ValueError) as error:    # not suggested for other values
        ravix.prop_test(58, 100, 0.5, "upper")
    assert str(error.value) == "tail must be 'right', 'left', or 'two'."


@pytest.mark.parametrize("name", ["t_test", "z_test", "prop_test"])
def test_argument_order(name):
    arguments = list(inspect.signature(getattr(ravix, name)).parameters)
    assert arguments[arguments.index("tail") + 1] == "alpha"
    assert arguments[-1] == "alternative"


def test_every_test_with_a_direction_has_both_arguments():
    found = {name for name in ravix.stats.__all__
             if {"tail", "alternative"} & set(inspect.signature(getattr(ravix, name)).parameters)}
    assert found == {"t_test", "z_test", "prop_test"}
    for name in found:
        assert {"tail", "alternative"} <= set(inspect.signature(getattr(ravix, name)).parameters)
