"""Tests for the teammate-owned simulator and its separate diagnostics layer."""

import numpy as np
import pandas as pd
import pytest
from pydtmc import HiddenMarkovModel

from monte_carlo import sim_hmm
from monte_carlo_testing import (
    MonteCarloTestConfig,
    run_monte_carlo_diagnostics,
    save_monte_carlo_diagnostics,
)
from monte_carlo_backtest import (
    MonteCarloBacktestConfig,
    build_empirical_return_pools,
    run_monte_carlo_backtest,
    simulate_strategy_path,
)


@pytest.fixture
def example_model() -> HiddenMarkovModel:
    """Return a small persistent HMM that does not require market downloads."""
    return HiddenMarkovModel(
        np.array(
            [
                [0.94, 0.06],
                [0.08, 0.92],
            ]
        ),
        np.array(
            [
                [0.15, 0.55, 0.30],
                [0.45, 0.20, 0.35],
            ]
        ),
        states=["low", "high"],
        symbols=["negative", "neutral", "positive"],
    )


def test_sim_hmm_is_reproducible_and_uses_known_labels(example_model):
    first = sim_hmm(
        model=example_model,
        initial_state="low",
        steps=100,
        seed=348,
    )
    second = sim_hmm(
        model=example_model,
        initial_state="low",
        steps=100,
        seed=348,
    )

    # PyDTMC returns the initial observation plus one result per transition.
    assert len(first) == 101
    assert first == second
    assert {state for state, _ in first} <= {"low", "high"}
    assert {symbol for _, symbol in first} <= {
        "negative",
        "neutral",
        "positive",
    }


def test_diagnostics_reproduce_fitted_probabilities(example_model):
    results = run_monte_carlo_diagnostics(
        model=example_model,
        config=MonteCarloTestConfig(
            number_of_paths=30,
            transitions_per_path=500,
            random_seed=348,
            initial_state="low",
            standard_error_limit=6.0,
        ),
    )

    assert results["summary"]["reproducibility_passed"]
    assert results["summary"]["transition_frequency_test_passed"]
    assert results["summary"]["emission_frequency_test_passed"]
    assert results["summary"]["all_core_tests_passed"]
    assert len(results["path_summary"]) == 30
    assert set(results["state_diagnostics"]["state"]) == {"low", "high"}


def test_diagnostics_can_be_saved(example_model, tmp_path):
    results = run_monte_carlo_diagnostics(
        model=example_model,
        config=MonteCarloTestConfig(
            number_of_paths=5,
            transitions_per_path=100,
            random_seed=348,
            standard_error_limit=10.0,
        ),
    )

    paths = save_monte_carlo_diagnostics(results, tmp_path)

    assert paths
    assert all(path.is_file() for path in paths.values())
    assert paths["summary"].name == "monte_carlo_test_summary.json"


@pytest.fixture
def example_return_inputs():
    dates = pd.date_range("2023-01-02", periods=12, freq="B")
    symbols = pd.Series(
        [
            "negative",
            "neutral",
            "positive",
            "negative",
            "neutral",
            "positive",
            "negative",
            "neutral",
            "positive",
            "negative",
            "neutral",
            "positive",
        ],
        index=dates,
    )
    risky_returns = pd.Series(
        [
            -0.018,
            0.001,
            0.014,
            -0.012,
            0.002,
            0.011,
            -0.021,
            0.000,
            0.017,
            -0.009,
            0.003,
            0.013,
        ],
        index=dates,
    )
    defensive_returns = pd.Series(
        [
            0.0010,
            0.0002,
            -0.0003,
            0.0008,
            0.0001,
            -0.0002,
            0.0011,
            0.0002,
            -0.0004,
            0.0007,
            0.0001,
            -0.0002,
        ],
        index=dates,
    )
    symbol_names = ["negative", "neutral", "positive"]
    pools = build_empirical_return_pools(
        symbols,
        risky_returns,
        defensive_returns,
        symbol_names,
    )
    grouped = pd.DataFrame(
        {
            "observation": symbols,
            "risky_return": risky_returns,
        }
    ).groupby("observation")["risky_return"]
    moments = grouped.agg(mean="mean", count="count")
    moments["second_moment"] = grouped.apply(
        lambda values: np.mean(values**2)
    )
    return pools, moments.loc[symbol_names]


def test_simulated_path_flows_into_existing_strategies(
    example_model,
    example_return_inputs,
):
    pools, moments = example_return_inputs
    result = simulate_strategy_path(
        model=example_model,
        return_pools=pools,
        symbol_return_moments=moments,
        config=MonteCarloBacktestConfig(
            number_of_paths=1,
            trading_days_per_path=30,
            number_of_sample_paths=1,
        ),
        hmm_seed=348,
        return_seed=349,
    )

    assert set(result["strategy_results"]) == {
        "continuous",
        "binary",
        "volatility_target",
    }
    assert len(result["hidden_states"]) == 31
    assert len(result["sampled_returns"]) == 31
    for strategy_result in result["strategy_results"].values():
        assert len(strategy_result["daily_results"]) == 30


def test_monte_carlo_backtest_returns_tidy_path_metrics(
    example_model,
    example_return_inputs,
):
    pools, moments = example_return_inputs
    results = run_monte_carlo_backtest(
        model=example_model,
        return_pools=pools,
        symbol_return_moments=moments,
        config=MonteCarloBacktestConfig(
            number_of_paths=3,
            trading_days_per_path=30,
            number_of_sample_paths=1,
            random_seed=348,
        ),
    )

    assert len(results["path_metrics"]) == 18
    assert results["path_metrics"]["path_number"].nunique() == 3
    assert set(results["summary"]["strategy"]) == {
        "continuous",
        "binary",
        "volatility_target",
        "risky_buy_and_hold",
        "defensive_buy_and_hold",
        "static_allocation",
    }
    assert results["sample_paths"]["path_number"].nunique() == 1


def main() -> int:
    """Allow this test file to be run directly as well as through pytest."""
    return pytest.main([__file__])


if __name__ == "__main__":
    raise SystemExit(main())
