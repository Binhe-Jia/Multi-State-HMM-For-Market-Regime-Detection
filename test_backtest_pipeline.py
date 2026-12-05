"""Tests for user-selected held-out backtesting windows."""

import numpy as np
import pandas as pd
import pytest
from pydtmc import HiddenMarkovModel

from backtest_pipeline import (
    DEFAULT_DEFENSIVE_TICKER,
    build_argument_parser,
    run_backtesting_pipeline,
    select_test_window,
)
from strategy import StrategyConfig


def test_vscode_run_defaults_do_not_require_command_line_arguments():
    arguments = build_argument_parser().parse_args([])

    assert arguments.defensive_ticker == DEFAULT_DEFENSIVE_TICKER
    assert arguments.portfolio == "portfolio_test.csv"


def test_select_test_window_uses_inclusive_bounds():
    dates = pd.date_range("2024-01-01", periods=10, freq="B")

    result = select_test_window(
        dates,
        test_start="2024-01-04",
        test_end="2024-01-10",
    )

    assert (result >= pd.Timestamp("2024-01-04")).all()
    assert (result <= pd.Timestamp("2024-01-10")).all()


def test_select_test_window_rejects_training_or_future_dates():
    dates = pd.date_range("2024-01-02", periods=10, freq="B")

    with pytest.raises(ValueError, match="precedes"):
        select_test_window(dates, test_start="2023-12-01")
    with pytest.raises(ValueError, match="exceeds"):
        select_test_window(dates, test_end="2025-01-01")


def test_backtesting_pipeline_runs_custom_strategy_and_window():
    dates = pd.date_range("2023-12-18", periods=14, freq="B")
    risky_prices = 50.0 * np.cumprod(
        [
            1.0, 0.99, 1.01, 0.98, 1.03, 1.01, 0.99,
            1.02, 0.97, 1.01, 1.02, 0.99, 1.01, 1.02,
        ]
    )
    close_prices = pd.DataFrame(
        {
            "^GSPTSE": 100.0 * np.cumprod([1.0] + [1.001] * 13),
            "RY.TO": risky_prices,
        },
        index=dates,
    )
    defensive_prices = pd.Series(
        100.0 * np.cumprod([1.0] + [1.0002] * 13),
        index=dates,
    )
    observation_dates = dates[1:]
    training_dates = observation_dates[:7]
    test_dates = observation_dates[7:]
    symbols = ["negative", "neutral", "positive"]
    training_symbols = pd.Series(
        [
            "negative", "neutral", "positive", "negative",
            "neutral", "positive", "neutral",
        ],
        index=training_dates,
    )
    test_symbols = pd.Series(
        ["negative", "neutral", "positive", "neutral", "negative", "positive"],
        index=test_dates,
    )
    probabilities = pd.DataFrame(
        {
            "low": np.linspace(0.85, 0.25, len(observation_dates)),
            "high": np.linspace(0.15, 0.75, len(observation_dates)),
        },
        index=observation_dates,
    )
    model = HiddenMarkovModel(
        np.array([[0.95, 0.05], [0.05, 0.95]]),
        np.array([[0.15, 0.70, 0.15], [0.40, 0.20, 0.40]]),
        ["low", "high"],
        symbols,
    )
    pipeline_results = {
        "data": {
            "portfolio": pd.DataFrame({"ticker": ["RY.TO"], "weight": [1.0]}),
            "close_prices": close_prices,
            "training_symbols": training_symbols,
            "test_symbols": test_symbols,
        },
        "model": model,
        "decoding": {
            "training_filtered_probabilities": probabilities.loc[training_dates],
            "test_filtered_probabilities": probabilities.loc[test_dates],
        },
    }
    custom_strategy = StrategyConfig(
        name="continuous_with_band",
        rule="continuous",
        high_risk_state="high",
        minimum_rebalance_change=0.05,
    )
    requested_dates = test_dates[1:5]

    results = run_backtesting_pipeline(
        pipeline_results=pipeline_results,
        defensive_prices=defensive_prices,
        test_start=requested_dates[0],
        test_end=requested_dates[-1],
        strategy_configs=[custom_strategy],
    )

    assert list(results["strategies"]) == ["continuous_with_band"]
    assert results["daily_results"].index.equals(requested_dates)
    assert set(results["performance_table"]["strategy"]) == {
        "continuous_with_band",
        "risky_buy_and_hold",
        "defensive_buy_and_hold",
        "static_allocation",
    }
