"""Trading-signal and rebalancing rules for the HMM portfolio strategy.

This module decides *what the target allocation should be*. It deliberately
does not calculate realized strategy returns, transaction costs, performance
statistics, or output files; those responsibilities remain in ``backtest.py``.

Timing convention
-----------------
For each date t, the module receives filtered probabilities based on
observations available through t. It first forecasts the state at t+1 using
the transition matrix. The returned target is therefore a decision made at t
for the next trading period. ``backtest.apply_execution_lag`` later aligns that
decision with the realized return date.

Available rules
---------------
``continuous``
    Linearly reduce risky exposure as the predicted high-risk probability rises.

``binary``
    Switch between risk-on and risk-off weights at a fixed probability threshold.

``volatility_target``
    Use transition and emission probabilities plus training-period return
    moments to forecast volatility and scale exposure toward a volatility target.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from backtest import (
    create_continuous_target_weights,
    create_target_risky_weights,
    create_volatility_target_weights,
    forecast_next_state_probabilities,
    forecast_observation_probabilities,
)


@dataclass(frozen=True)
class StrategyConfig:
    """All choices required to reproduce one allocation rule.

    ``minimum_rebalance_change`` is a no-trade band measured in risky-weight
    units. For example, 0.05 ignores desired changes smaller than five
    percentage points. ``maximum_rebalance_change`` optionally caps how far the
    target may move at one signal date.
    """

    name: str
    rule: str
    high_risk_state: str
    threshold: float = 0.50
    risk_on_weight: float = 1.00
    risk_off_weight: float = 0.20
    target_annual_volatility: float = 0.10
    minimum_rebalance_change: float = 0.00
    maximum_rebalance_change: float | None = None


def validate_strategy_config(config: StrategyConfig) -> None:
    """Validate a strategy definition before examining realized returns."""
    if not config.name.strip():
        raise ValueError("Strategy name cannot be empty.")
    allowed_rules = {"continuous", "binary", "volatility_target"}
    if config.rule not in allowed_rules:
        raise ValueError(f"Unknown strategy rule: {config.rule}")
    if not config.high_risk_state.strip():
        raise ValueError("High-risk state cannot be empty.")
    if not 0.0 <= config.threshold <= 1.0:
        raise ValueError("Threshold must lie in [0, 1].")
    if not 0.0 <= config.risk_off_weight <= config.risk_on_weight <= 1.0:
        raise ValueError(
            "Require 0 <= risk_off_weight <= risk_on_weight <= 1."
        )
    if config.target_annual_volatility <= 0.0:
        raise ValueError("Target annual volatility must be positive.")
    if not 0.0 <= config.minimum_rebalance_change <= 1.0:
        raise ValueError("Minimum rebalance change must lie in [0, 1].")
    if config.maximum_rebalance_change is not None:
        if not 0.0 < config.maximum_rebalance_change <= 1.0:
            raise ValueError("Maximum rebalance change must lie in (0, 1].")
        if (
            config.maximum_rebalance_change
            < config.minimum_rebalance_change
        ):
            raise ValueError(
                "Maximum rebalance change cannot be smaller than the "
                "minimum rebalance change."
            )


def default_strategy_configs(
    high_risk_state: str,
) -> list[StrategyConfig]:
    """Return the project's prespecified primary and comparison strategies."""
    return [
        StrategyConfig(
            name="continuous",
            rule="continuous",
            high_risk_state=high_risk_state,
        ),
        StrategyConfig(
            name="binary",
            rule="binary",
            high_risk_state=high_risk_state,
        ),
        StrategyConfig(
            name="volatility_target",
            rule="volatility_target",
            high_risk_state=high_risk_state,
        ),
    ]


def apply_rebalancing_policy(
    raw_target_weights: pd.Series,
    minimum_rebalance_change: float = 0.0,
    maximum_rebalance_change: float | None = None,
    initial_risky_weight: float | None = None,
) -> pd.Series:
    """Apply a no-trade band and optional step-size cap to target weights.

    The function processes signals chronologically. A desired change smaller
    than ``minimum_rebalance_change`` is ignored. A larger change is capped at
    ``maximum_rebalance_change`` when a cap is supplied. No future target is
    inspected, so the policy is safe for historical and simulated backtests.

    The first target is accepted directly unless ``initial_risky_weight`` is
    supplied, in which case the same band and cap are applied relative to that
    starting allocation.
    """
    if raw_target_weights.empty:
        raise ValueError("Raw target weights are empty.")
    if raw_target_weights.index.has_duplicates:
        raise ValueError("Raw target weights contain duplicate dates.")
    if not raw_target_weights.index.is_monotonic_increasing:
        raise ValueError("Raw target weights are not chronological.")
    values = pd.to_numeric(raw_target_weights, errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Raw target weights must be finite.")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("Raw target weights must lie in [0, 1].")
    if not 0.0 <= minimum_rebalance_change <= 1.0:
        raise ValueError("Minimum rebalance change must lie in [0, 1].")
    if maximum_rebalance_change is not None:
        if not 0.0 < maximum_rebalance_change <= 1.0:
            raise ValueError("Maximum rebalance change must lie in (0, 1].")
    if initial_risky_weight is not None:
        if not 0.0 <= initial_risky_weight <= 1.0:
            raise ValueError("Initial risky weight must lie in [0, 1].")

    adjusted_values = []
    previous_weight = initial_risky_weight
    for desired_weight in values.to_numpy(dtype=float):
        if previous_weight is None:
            new_weight = desired_weight
        else:
            desired_change = desired_weight - previous_weight
            if abs(desired_change) < minimum_rebalance_change:
                new_weight = previous_weight
            elif maximum_rebalance_change is not None:
                capped_change = np.clip(
                    desired_change,
                    -maximum_rebalance_change,
                    maximum_rebalance_change,
                )
                new_weight = previous_weight + capped_change
            else:
                new_weight = desired_weight
        new_weight = float(np.clip(new_weight, 0.0, 1.0))
        adjusted_values.append(new_weight)
        previous_weight = new_weight

    return pd.Series(
        adjusted_values,
        index=raw_target_weights.index,
        name="target_risky_weight",
    )


def generate_strategy_signals(
    filtered_probabilities: pd.DataFrame,
    transition_matrix: np.ndarray | pd.DataFrame,
    config: StrategyConfig,
    emission_matrix: np.ndarray | pd.DataFrame | None = None,
    symbol_names: list[str] | None = None,
    symbol_return_moments: pd.DataFrame | None = None,
    initial_risky_weight: float | None = None,
) -> dict:
    """Generate forecasts and target weights for one strategy configuration.

    Returns a dictionary with a date-indexed ``signal_table`` and the full
    configuration. The table always contains filtered and predicted high-risk
    probabilities, raw targets, and rebalanced targets. Volatility targeting
    additionally includes predicted return and volatility.
    """
    validate_strategy_config(config)
    if config.high_risk_state not in filtered_probabilities.columns:
        raise ValueError(
            f"Unknown high-risk state: {config.high_risk_state}"
        )

    predicted_states = forecast_next_state_probabilities(
        filtered_probabilities,
        transition_matrix,
    )
    predicted_observations = None
    volatility_forecast = None

    if config.rule == "continuous":
        raw_targets = create_continuous_target_weights(
            predicted_states,
            config.high_risk_state,
            minimum_risky_weight=config.risk_off_weight,
            maximum_risky_weight=config.risk_on_weight,
        )
    elif config.rule == "binary":
        raw_targets = create_target_risky_weights(
            predicted_states,
            config.high_risk_state,
            config.threshold,
            config.risk_on_weight,
            config.risk_off_weight,
        )
    else:
        if emission_matrix is None or symbol_return_moments is None:
            raise ValueError(
                "Volatility targeting requires an emission matrix and "
                "symbol return moments."
            )
        predicted_observations = forecast_observation_probabilities(
            predicted_states,
            emission_matrix,
            symbol_names,
        )
        volatility_forecast = create_volatility_target_weights(
            predicted_observations,
            symbol_return_moments,
            config.target_annual_volatility,
            minimum_risky_weight=config.risk_off_weight,
            maximum_risky_weight=config.risk_on_weight,
        )
        raw_targets = volatility_forecast["target_risky_weight"]

    target_weights = apply_rebalancing_policy(
        raw_targets,
        minimum_rebalance_change=config.minimum_rebalance_change,
        maximum_rebalance_change=config.maximum_rebalance_change,
        initial_risky_weight=initial_risky_weight,
    )

    signal_table = pd.DataFrame(
        {
            "filtered_high_risk_probability": filtered_probabilities[
                config.high_risk_state
            ],
            "predicted_high_risk_probability": predicted_states[
                config.high_risk_state
            ],
            "raw_target_risky_weight": raw_targets,
            "target_risky_weight": target_weights,
        }
    )
    if volatility_forecast is not None:
        signal_table["predicted_return"] = volatility_forecast[
            "predicted_return"
        ]
        signal_table["predicted_annual_volatility"] = volatility_forecast[
            "predicted_annual_volatility"
        ]

    return {
        "name": config.name,
        "rule": config.rule,
        "signal_table": signal_table,
        "predicted_state_probabilities": predicted_states,
        "predicted_observation_probabilities": predicted_observations,
        "config": asdict(config),
    }
