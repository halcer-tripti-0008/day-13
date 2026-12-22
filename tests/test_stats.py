"""Uncertainty: bootstrap intervals, sign test and paired differences."""

from __future__ import annotations

import math

import pytest

from src import stats


def test_bootstrap_interval_brackets_the_mean():
    values = [0.71, 0.73, 0.75, 0.72, 0.74]
    low, high = stats.bootstrap_ci(values, resamples=500, seed=1)
    assert low <= stats.mean(values) <= high
    assert low < high


def test_bootstrap_interval_is_deterministic():
    values = [0.1, 0.2, 0.4, 0.5]
    assert stats.bootstrap_ci(values, resamples=300, seed=7) == stats.bootstrap_ci(
        values, resamples=300, seed=7
    )


def test_bootstrap_interval_widens_with_spread():
    tight = [0.50, 0.51, 0.49, 0.50, 0.51]
    wide = [0.30, 0.70, 0.40, 0.60, 0.50]
    tight_low, tight_high = stats.bootstrap_ci(tight, resamples=800, seed=2)
    wide_low, wide_high = stats.bootstrap_ci(wide, resamples=800, seed=2)
    assert (wide_high - wide_low) > (tight_high - tight_low)


def test_bootstrap_rejects_bad_input():
    with pytest.raises(ValueError):
        stats.bootstrap_ci([])
    with pytest.raises(ValueError):
        stats.bootstrap_ci([1.0], confidence=1.5)


@pytest.mark.parametrize(
    "wins,losses,expected",
    [(5, 0, 0.0625), (0, 5, 0.0625), (4, 1, 0.375), (3, 2, 1.0), (0, 0, 1.0)],
)
def test_sign_test_known_values(wins, losses, expected):
    assert stats.sign_test_p(wins, losses) == pytest.approx(expected)


def test_sign_test_cannot_reach_005_with_five_seeds():
    assert stats.sign_test_p(5, 0) > 0.05


def test_paired_comparison_is_antisymmetric():
    treatment = [0.80, 0.82, 0.79, 0.83, 0.81]
    control = [0.70, 0.72, 0.69, 0.73, 0.71]
    forward = stats.paired_comparison(treatment, control, resamples=400, seed=3)
    backward = stats.paired_comparison(control, treatment, resamples=400, seed=3)
    assert forward["mean_difference"] == pytest.approx(-backward["mean_difference"])
    assert forward["wins"] == backward["losses"] == 5
    assert forward["consistent_direction"] is True
    assert forward["ci_low"] > 0.0


def test_paired_comparison_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        stats.paired_comparison([1.0, 2.0], [1.0])


def test_summarise_reports_spread():
    payload = stats.summarise([1.0, 2.0, 3.0])
    assert payload["mean"] == pytest.approx(2.0)
    assert payload["std"] == pytest.approx(1.0)
    assert payload["n"] == 3.0


def test_learning_curve_slope_is_positive_when_labels_help():
    slope = stats.learning_curve_slope([(40, 0.70), (160, 0.76), (640, 0.80)])
    assert slope > 0
    assert math.isfinite(slope)
    with pytest.raises(ValueError):
        stats.learning_curve_slope([(40, 0.7)])
