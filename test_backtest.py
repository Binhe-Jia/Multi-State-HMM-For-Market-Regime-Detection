"""Tests for causal HMM allocation rules and portfolio accounting."""

import numpy as np
import pandas as pd
from pydtmc import HiddenMarkovModel

from backtest import (
    apply_execution_lag,
    calculate_performance_metrics,
    calculate_strategy_returns,
    calculate_turnover_and_transaction_costs,
    create_continuous_target_weights,
    create_target_risky_weights,
    create_volatility_target_weights,
    forecast_next_state_probabilities,
    forecast_observation_probabilities,
    run_backtest,
)


def test_next_state_forecast_multiplies_filtered_probabilities_by_transition():
    probabilities = pd.DataFrame(
        [[0.7, 0.3], [0.2, 0.8]],
        columns=["low", "high"],
    )
    transition = pd.DataFrame(
        [[0.9, 0.1], [0.2, 0.8]],
        index=["low", "high"],
        columns=["low", "high"],
    )

    result = forecast_next_state_probabilities(probabilities, transition)

    np.testing.assert_allclose(
        result.to_numpy(),
        probabilities.to_numpy() @ transition.to_numpy(),
    )
    np.testing.assert_allclose(result.sum(axis=1), 1.0)


def test_continuous_rule_scales_between_risk_on_and_risk_off_weights():
    probabilities = pd.DataFrame(
        {"low": [1.0, 0.5, 0.0], "high": [0.0, 0.5, 1.0]}
    )

    weights = create_continuous_target_weights(
        probabilities,
        "high",
        minimum_risky_weight=0.2,
        maximum_risky_weight=1.0,
    )

    np.testing.assert_allclose(weights, [1.0, 0.6, 0.2])


def test_binary_rule_uses_risk_off_weight_at_threshold():
    probabilities = pd.DataFrame(
        {"low": [0.6, 0.5, 0.4], "high": [0.4, 0.5, 0.6]}
    )

    weights = create_target_risky_weights(
        probabilities,
        "high",
        threshold=0.5,
        risk_on_weight=1.0,
        risk_off_weight=0.2,
    )

    np.testing.assert_allclose(weights, [1.0, 0.2, 0.2])


def test_observation_forecast_uses_emission_matrix():
    state_probabilities = pd.DataFrame(
        [[0.75, 0.25]],
        columns=["low", "high"],
    )
    emission = pd.DataFrame(
        [[0.1, 0.8, 0.1], [0.4, 0.2, 0.4]],
        index=["low", "high"],
        columns=["negative", "neutral", "positive"],
    )

    result = forecast_observation_probabilities(
        state_probabilities,
        emission,
    )

    np.testing.assert_allclose(
        result.to_numpy(),
        state_probabilities.to_numpy() @ emission.to_numpy(),
    )


def test_volatility_targeting_returns_forecast_and_bounded_weight():
    probabilities = pd.DataFrame(
        [[0.25, 0.5, 0.25], [0.45, 0.1, 0.45]],
        columns=["negative", "neutral", "positive"],
    )
    moments = pd.DataFrame(
        {
            "mean": [-0.02, 0.0, 0.02],
            "second_moment": [0.0005, 0.00001, 0.0005],
            "count": [20, 20, 20],
        },
        index=["negative", "neutral", "positive"],
    )

    result = create_volatility_target_weights(
        probabilities,
        moments,
        target_annual_volatility=0.15,
        minimum_risky_weight=0.2,
        maximum_risky_weight=1.0,
    )

    assert (result["predicted_annual_volatility"] > 0.0).all()
    assert result["target_risky_weight"].between(0.2, 1.0).all()
    assert result.loc[1, "target_risky_weight"] <= result.loc[0, "target_risky_weight"]


def test_execution_lag_and_costs_are_causal():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    targets = pd.Series([1.0, 0.2, 0.2, 1.0], index=dates)

    implemented = apply_execution_lag(targets, delay_days=1)
    costs = calculate_turnover_and_transaction_costs(
        implemented,
        transaction_cost_bps=10.0,
    )

    assert np.isnan(implemented.iloc[0])
    np.testing.assert_allclose(implemented.iloc[1:], [1.0, 0.2, 0.2])
    np.testing.assert_allclose(costs["turnover"].iloc[1:], [0.0, 0.8, 0.0])
    np.testing.assert_allclose(
        costs["transaction_cost"].iloc[1:],
        [0.0, 0.0008, 0.0],
    )


def test_strategy_return_is_weighted_return_less_cost():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    result = calculate_strategy_returns(
        risky_returns=pd.Series([0.10, -0.10], index=dates),
        defensive_returns=pd.Series([0.02, 0.02], index=dates),
        implemented_weights=pd.Series([0.5, 0.25], index=dates),
        transaction_costs=pd.Series([0.001, 0.002], index=dates),
    )

    expected_gross = np.array([0.06, -0.01])
    expected_net = expected_gross - np.array([0.001, 0.002])
    np.testing.assert_allclose(result["gross_strategy_return"], expected_gross)
    np.testing.assert_allclose(result["net_strategy_return"], expected_net)
    np.testing.assert_allclose(
        result["strategy_wealth"],
        np.cumprod(1.0 + expected_net),
    )


def test_performance_metrics_calculate_drawdown_from_wealth_path():
    returns = pd.Series([0.10, -0.20, 0.05])

    metrics = calculate_performance_metrics(returns)

    wealth = (1.0 + returns).cumprod()
    expected_drawdown = (wealth / wealth.cummax() - 1.0).min()
    assert metrics["number_of_observations"] == 3
    assert np.isclose(metrics["maximum_drawdown"], expected_drawdown)


def test_run_backtest_returns_all_three_strategies():
    dates = pd.date_range("2023-12-20", periods=11, freq="B")
    market_prices = 100.0 * np.cumprod(
        [1.0, 0.99, 1.01, 0.98, 1.03, 1.01, 0.99, 1.02, 0.97, 1.01, 1.02]
    )
    risky_prices = 50.0 * np.cumprod(
        [1.0, 0.98, 1.02, 0.97, 1.04, 1.01, 0.98, 1.03, 0.96, 1.02, 1.01]
    )
    defensive_prices = pd.Series(
        100.0 * np.cumprod([1.0] + [1.0002] * 10),
        index=dates,
        name="defensive",
    )
    close_prices = pd.DataFrame(
        {"^GSPTSE": market_prices, "RY.TO": risky_prices},
        index=dates,
    )
    observation_dates = dates[1:]
    training_dates = observation_dates[:6]
    test_dates = observation_dates[6:]
    symbols = ["negative", "neutral", "positive"]
    training_symbols = pd.Series(
        ["negative", "neutral", "positive", "negative", "neutral", "positive"],
        index=training_dates,
        name="observation",
    )
    test_symbols = pd.Series(
        ["negative", "neutral", "positive", "neutral"],
        index=test_dates,
        name="observation",
    )
    probabilities = pd.DataFrame(
        {
            "low": np.linspace(0.8, 0.3, len(observation_dates)),
            "high": np.linspace(0.2, 0.7, len(observation_dates)),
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

    results = run_backtest(
        pipeline_results,
        defensive_prices,
        high_risk_state="high",
    )

    assert set(results["strategies"]) == {
        "continuous",
        "binary",
        "volatility_target",
    }
    assert set(results["performance_table"]["strategy"]) == {
        "continuous",
        "binary",
        "volatility_target",
        "risky_buy_and_hold",
        "defensive_buy_and_hold",
        "static_allocation",
    }
    assert results["daily_results"].index.equals(test_dates)
