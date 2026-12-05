"""Tests for trading rules and rebalancing policy."""

import numpy as np
import pandas as pd

from strategy import (
    StrategyConfig,
    apply_rebalancing_policy,
    default_strategy_configs,
    generate_strategy_signals,
)


def test_default_strategy_configs_include_primary_and_comparisons():
    configs = default_strategy_configs("high")

    assert [config.name for config in configs] == [
        "continuous",
        "binary",
        "volatility_target",
    ]
    assert all(config.high_risk_state == "high" for config in configs)


def test_rebalancing_policy_applies_no_trade_band_and_change_cap():
    targets = pd.Series([0.80, 0.77, 0.30, 0.90])

    result = apply_rebalancing_policy(
        targets,
        minimum_rebalance_change=0.05,
        maximum_rebalance_change=0.20,
    )

    # 0.77 is within the no-trade band around 0.80. Larger desired changes are
    # limited to twenty percentage points per signal date.
    np.testing.assert_allclose(result, [0.80, 0.80, 0.60, 0.80])


def test_generate_continuous_signals_uses_next_state_probability():
    probabilities = pd.DataFrame(
        {"low": [0.8, 0.3], "high": [0.2, 0.7]},
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    transition = pd.DataFrame(
        [[0.9, 0.1], [0.2, 0.8]],
        index=["low", "high"],
        columns=["low", "high"],
    )
    config = StrategyConfig(
        name="primary",
        rule="continuous",
        high_risk_state="high",
    )

    result = generate_strategy_signals(
        probabilities,
        transition,
        config,
    )

    predicted_high = probabilities.to_numpy() @ transition.to_numpy()[:, 1]
    expected_weights = 1.0 - 0.8 * predicted_high
    np.testing.assert_allclose(
        result["signal_table"]["predicted_high_risk_probability"],
        predicted_high,
    )
    np.testing.assert_allclose(
        result["signal_table"]["target_risky_weight"],
        expected_weights,
    )
