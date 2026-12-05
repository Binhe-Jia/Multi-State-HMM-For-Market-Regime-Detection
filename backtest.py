"""Backtest causal allocation rules built from filtered HMM probabilities.

The module implements three strategies:

``continuous``
    Primary rule. Risky exposure decreases linearly with the one-step-ahead
    probability of the high-risk hidden state.

``binary``
    Benchmark rule. Risky exposure switches between two fixed levels when the
    predicted high-risk probability crosses a threshold.

``volatility_target``
    Robustness rule. The transition and emission matrices produce next-period
    symbol probabilities, which are combined with training-period return
    moments to forecast volatility and scale risky exposure.

Only filtered probabilities may enter a trading rule. A signal calculated
through date t is shifted before it is applied to realized returns.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _validate_index(obj: pd.Series | pd.DataFrame, object_name: str) -> None:
    """Validate the ordering and uniqueness required by time-series logic."""
    if obj.empty:
        raise ValueError(f"{object_name} is empty.")
    if obj.index.has_duplicates:
        raise ValueError(f"{object_name} contains duplicate dates.")
    if not obj.index.is_monotonic_increasing:
        raise ValueError(f"{object_name} dates are not chronological.")


def _validate_probability_table(
    probabilities: pd.DataFrame,
    table_name: str,
) -> None:
    """Validate a table containing one probability distribution per row."""
    _validate_index(probabilities, table_name)
    values = probabilities.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{table_name} contains nonfinite values.")
    if ((values < -1e-12) | (values > 1.0 + 1e-12)).any():
        raise ValueError(f"{table_name} contains values outside [0, 1].")
    if not np.allclose(values.sum(axis=1), 1.0):
        raise ValueError(f"Rows of {table_name} must sum to one.")


def validate_backtest_inputs(
    risky_returns: pd.Series,
    defensive_returns: pd.Series,
    filtered_probabilities: pd.DataFrame,
    high_risk_state: str,
) -> None:
    """Validate aligned returns and filtered state probabilities."""
    _validate_index(risky_returns, "Risky returns")
    _validate_index(defensive_returns, "Defensive returns")
    _validate_probability_table(
        filtered_probabilities,
        "Filtered probabilities",
    )

    if high_risk_state not in filtered_probabilities.columns:
        raise ValueError(
            f"High-risk state is not a probability column: {high_risk_state}"
        )

    for values, name in (
        (risky_returns, "Risky returns"),
        (defensive_returns, "Defensive returns"),
    ):
        clean = values.dropna().to_numpy(dtype=float)
        if clean.size == 0 or not np.isfinite(clean).all():
            raise ValueError(f"{name} contains no valid finite observations.")

    common_index = risky_returns.index.intersection(defensive_returns.index)
    common_index = common_index.intersection(filtered_probabilities.index)
    if common_index.empty:
        raise ValueError("Backtest inputs have no common dates.")


def calculate_risky_portfolio_returns(
    close_prices: pd.DataFrame,
    portfolio: pd.DataFrame,
) -> pd.Series:
    """Construct buy-and-hold simple returns from initial portfolio weights.

    Each weight is treated as the fraction of initial wealth invested in the
    corresponding ticker. Positions then drift with their asset prices without
    cost-free daily rebalancing.
    """
    _validate_index(close_prices, "Close prices")
    required_columns = {"ticker", "weight"}
    missing_columns = required_columns - set(portfolio.columns)
    if missing_columns:
        raise ValueError(f"Missing portfolio columns: {missing_columns}")
    if portfolio.empty:
        raise ValueError("Portfolio is empty.")

    tickers = portfolio["ticker"].astype(str).tolist()
    if len(tickers) != len(set(tickers)):
        raise ValueError("Portfolio contains duplicate tickers.")
    missing_tickers = set(tickers) - set(close_prices.columns)
    if missing_tickers:
        raise ValueError(f"Closing prices are missing: {missing_tickers}")

    weights = pd.to_numeric(portfolio["weight"], errors="coerce").to_numpy()
    if not np.isfinite(weights).all() or (weights < 0.0).any():
        raise ValueError("Portfolio weights must be finite and nonnegative.")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to one.")

    prices = close_prices.loc[:, tickers].astype(float).dropna(how="any")
    if prices.empty or (prices <= 0.0).any().any():
        raise ValueError("Portfolio prices must be positive and nonempty.")

    normalized_prices = prices / prices.iloc[0]
    portfolio_wealth = normalized_prices @ weights
    returns = portfolio_wealth.pct_change(fill_method=None).dropna()
    returns.name = "risky_return"
    return returns


def calculate_defensive_returns(
    defensive_prices: pd.Series,
) -> pd.Series:
    """Convert defensive adjusted prices into daily simple returns."""
    _validate_index(defensive_prices, "Defensive prices")
    prices = pd.to_numeric(defensive_prices, errors="coerce").dropna()
    if prices.empty or (prices <= 0.0).any():
        raise ValueError("Defensive prices must be positive and nonempty.")
    returns = prices.pct_change(fill_method=None).dropna()
    returns.name = "defensive_return"
    return returns


def forecast_next_state_probabilities(
    filtered_probabilities: pd.DataFrame,
    transition_matrix: np.ndarray | pd.DataFrame,
) -> pd.DataFrame:
    """Calculate ``P(X[t+1] | observations through t) = alpha[t] A``."""
    _validate_probability_table(
        filtered_probabilities,
        "Filtered probabilities",
    )
    states = list(filtered_probabilities.columns)

    if isinstance(transition_matrix, pd.DataFrame):
        if set(transition_matrix.index) != set(states):
            raise ValueError("Transition matrix state rows do not match.")
        if set(transition_matrix.columns) != set(states):
            raise ValueError("Transition matrix state columns do not match.")
        matrix = transition_matrix.loc[states, states].to_numpy(dtype=float)
    else:
        matrix = np.asarray(transition_matrix, dtype=float)

    expected_shape = (len(states), len(states))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Transition matrix shape {matrix.shape} does not match "
            f"{expected_shape}."
        )
    if not np.isfinite(matrix).all() or (matrix < 0.0).any():
        raise ValueError("Transition matrix contains invalid probabilities.")
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Transition matrix rows must sum to one.")

    predicted = filtered_probabilities.to_numpy(dtype=float) @ matrix
    predicted = np.clip(predicted, 0.0, 1.0)
    predicted /= predicted.sum(axis=1, keepdims=True)
    result = pd.DataFrame(
        predicted,
        index=filtered_probabilities.index,
        columns=states,
    )
    result.columns.name = filtered_probabilities.columns.name
    return result


def forecast_observation_probabilities(
    predicted_state_probabilities: pd.DataFrame,
    emission_matrix: np.ndarray | pd.DataFrame,
    symbol_names: list[str] | None = None,
) -> pd.DataFrame:
    """Calculate next-symbol probabilities as ``P(X[t+1]) B``."""
    _validate_probability_table(
        predicted_state_probabilities,
        "Predicted state probabilities",
    )
    states = list(predicted_state_probabilities.columns)

    if isinstance(emission_matrix, pd.DataFrame):
        if set(emission_matrix.index) != set(states):
            raise ValueError("Emission matrix state rows do not match.")
        symbols = list(emission_matrix.columns)
        matrix = emission_matrix.loc[states, symbols].to_numpy(dtype=float)
    else:
        matrix = np.asarray(emission_matrix, dtype=float)
        if symbol_names is None:
            raise ValueError("symbol_names are required for a NumPy matrix.")
        symbols = list(symbol_names)

    expected_shape = (len(states), len(symbols))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Emission matrix shape {matrix.shape} does not match "
            f"{expected_shape}."
        )
    if not np.isfinite(matrix).all() or (matrix < 0.0).any():
        raise ValueError("Emission matrix contains invalid probabilities.")
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Emission matrix rows must sum to one.")

    predicted = predicted_state_probabilities.to_numpy(dtype=float) @ matrix
    predicted = np.clip(predicted, 0.0, 1.0)
    predicted /= predicted.sum(axis=1, keepdims=True)
    return pd.DataFrame(
        predicted,
        index=predicted_state_probabilities.index,
        columns=symbols,
    )


def create_target_risky_weights(
    predicted_state_probabilities: pd.DataFrame,
    high_risk_state: str,
    threshold: float,
    risk_on_weight: float = 1.0,
    risk_off_weight: float = 0.2,
) -> pd.Series:
    """Create the binary threshold-rule target weights."""
    _validate_probability_table(
        predicted_state_probabilities,
        "Predicted state probabilities",
    )
    if high_risk_state not in predicted_state_probabilities.columns:
        raise ValueError(f"Unknown high-risk state: {high_risk_state}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must lie in [0, 1].")
    if not 0.0 <= risk_off_weight <= risk_on_weight <= 1.0:
        raise ValueError("Require 0 <= risk_off_weight <= risk_on_weight <= 1.")

    high_probability = predicted_state_probabilities[high_risk_state]
    weights = pd.Series(
        np.where(
            high_probability < threshold,
            risk_on_weight,
            risk_off_weight,
        ),
        index=high_probability.index,
        dtype=float,
        name="target_risky_weight",
    )
    return weights


def create_continuous_target_weights(
    predicted_state_probabilities: pd.DataFrame,
    high_risk_state: str,
    minimum_risky_weight: float = 0.2,
    maximum_risky_weight: float = 1.0,
) -> pd.Series:
    """Scale risky exposure linearly with predicted high-risk probability.

    ``w = w_max - (w_max - w_min) * P(next state is high risk)``.
    """
    _validate_probability_table(
        predicted_state_probabilities,
        "Predicted state probabilities",
    )
    if high_risk_state not in predicted_state_probabilities.columns:
        raise ValueError(f"Unknown high-risk state: {high_risk_state}")
    if not 0.0 <= minimum_risky_weight <= maximum_risky_weight <= 1.0:
        raise ValueError("Require 0 <= minimum <= maximum <= 1.")

    high_probability = predicted_state_probabilities[high_risk_state]
    weights = maximum_risky_weight - (
        maximum_risky_weight - minimum_risky_weight
    ) * high_probability
    weights.name = "target_risky_weight"
    return weights.astype(float)


def calculate_symbol_return_moments(
    training_symbols: pd.Series,
    risky_returns: pd.Series,
    symbol_names: list[str],
) -> pd.DataFrame:
    """Estimate risky-return mean and second moment within each symbol bin."""
    _validate_index(training_symbols, "Training symbols")
    _validate_index(risky_returns, "Risky returns")
    if len(symbol_names) != len(set(symbol_names)) or not symbol_names:
        raise ValueError("Symbol names must be nonempty and unique.")

    aligned = pd.concat(
        [
            training_symbols.rename("observation"),
            risky_returns.rename("risky_return"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("No aligned training symbols and risky returns.")
    aligned["observation"] = aligned["observation"].astype(str)
    unknown = set(aligned["observation"]) - set(symbol_names)
    if unknown:
        raise ValueError(f"Unknown training symbols: {unknown}")

    grouped = aligned.groupby("observation", observed=True)["risky_return"]
    moments = grouped.agg(mean="mean", count="count")
    moments["second_moment"] = grouped.apply(lambda values: np.mean(values**2))
    moments = moments.reindex(symbol_names)
    if moments[["mean", "second_moment", "count"]].isna().any().any():
        missing = moments.index[moments["count"].isna()].tolist()
        raise ValueError(f"No training returns for symbols: {missing}")
    moments.index.name = "observation"
    return moments[["mean", "second_moment", "count"]]


def create_volatility_target_weights(
    predicted_observation_probabilities: pd.DataFrame,
    symbol_return_moments: pd.DataFrame,
    target_annual_volatility: float,
    minimum_risky_weight: float = 0.2,
    maximum_risky_weight: float = 1.0,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Forecast volatility from emissions and create volatility-target weights."""
    _validate_probability_table(
        predicted_observation_probabilities,
        "Predicted observation probabilities",
    )
    if target_annual_volatility <= 0.0:
        raise ValueError("Target annual volatility must be positive.")
    if trading_days_per_year <= 0:
        raise ValueError("Trading days per year must be positive.")
    if not 0.0 <= minimum_risky_weight <= maximum_risky_weight <= 1.0:
        raise ValueError("Require 0 <= minimum <= maximum <= 1.")

    symbols = list(predicted_observation_probabilities.columns)
    required_columns = {"mean", "second_moment"}
    if not required_columns.issubset(symbol_return_moments.columns):
        raise ValueError(f"Return moments require columns: {required_columns}")
    if not set(symbols).issubset(symbol_return_moments.index):
        raise ValueError("Return moments are missing observation symbols.")
    moments = symbol_return_moments.loc[symbols]

    probabilities = predicted_observation_probabilities.to_numpy(dtype=float)
    means = moments["mean"].to_numpy(dtype=float)
    second_moments = moments["second_moment"].to_numpy(dtype=float)
    predicted_mean = probabilities @ means
    predicted_second_moment = probabilities @ second_moments
    predicted_variance = np.maximum(
        predicted_second_moment - predicted_mean**2,
        0.0,
    )
    predicted_annual_volatility = np.sqrt(
        predicted_variance * trading_days_per_year
    )

    raw_weights = np.divide(
        target_annual_volatility,
        predicted_annual_volatility,
        out=np.full_like(predicted_annual_volatility, maximum_risky_weight),
        where=predicted_annual_volatility > 0.0,
    )
    target_weights = np.clip(
        raw_weights,
        minimum_risky_weight,
        maximum_risky_weight,
    )
    return pd.DataFrame(
        {
            "predicted_return": predicted_mean,
            "predicted_annual_volatility": predicted_annual_volatility,
            "target_risky_weight": target_weights,
        },
        index=predicted_observation_probabilities.index,
    )


def apply_execution_lag(
    target_weights: pd.Series,
    delay_days: int = 1,
) -> pd.Series:
    """Shift target weights so information at t affects only later returns."""
    _validate_index(target_weights, "Target weights")
    if not isinstance(delay_days, int) or delay_days < 1:
        raise ValueError("Execution delay must be a positive integer.")
    if ((target_weights < 0.0) | (target_weights > 1.0)).any():
        raise ValueError("Target weights must lie in [0, 1].")
    implemented = target_weights.shift(delay_days)
    implemented.name = "implemented_risky_weight"
    return implemented


def calculate_turnover_and_transaction_costs(
    implemented_weights: pd.Series,
    transaction_cost_bps: float,
) -> pd.DataFrame:
    """Calculate one-way turnover and proportional transaction costs."""
    _validate_index(implemented_weights, "Implemented weights")
    if transaction_cost_bps < 0.0 or not np.isfinite(transaction_cost_bps):
        raise ValueError("Transaction cost must be finite and nonnegative.")

    valid_weights = implemented_weights.dropna()
    if valid_weights.empty:
        raise ValueError("Implemented weights contain no usable observations.")
    if ((valid_weights < 0.0) | (valid_weights > 1.0)).any():
        raise ValueError("Implemented weights must lie in [0, 1].")

    turnover = implemented_weights.diff().abs()
    first_valid = implemented_weights.first_valid_index()
    turnover.loc[first_valid] = 0.0
    costs = turnover * float(transaction_cost_bps) / 10_000.0
    return pd.DataFrame(
        {
            "turnover": turnover,
            "transaction_cost": costs,
        },
        index=implemented_weights.index,
    )


def calculate_strategy_returns(
    risky_returns: pd.Series,
    defensive_returns: pd.Series,
    implemented_weights: pd.Series,
    transaction_costs: pd.Series,
    initial_wealth: float = 1.0,
) -> pd.DataFrame:
    """Calculate gross/net strategy returns and cumulative wealth."""
    if initial_wealth <= 0.0:
        raise ValueError("Initial wealth must be positive.")
    aligned = pd.concat(
        [
            risky_returns.rename("risky_return"),
            defensive_returns.rename("defensive_return"),
            implemented_weights.rename("implemented_risky_weight"),
            transaction_costs.rename("transaction_cost"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("No aligned observations for strategy returns.")
    if not np.isfinite(aligned.to_numpy(dtype=float)).all():
        raise ValueError("Strategy inputs contain nonfinite values.")

    weight = aligned["implemented_risky_weight"]
    aligned["gross_strategy_return"] = (
        weight * aligned["risky_return"]
        + (1.0 - weight) * aligned["defensive_return"]
    )
    aligned["net_strategy_return"] = (
        aligned["gross_strategy_return"] - aligned["transaction_cost"]
    )
    if (aligned["net_strategy_return"] <= -1.0).any():
        raise ValueError("A net strategy return is less than or equal to -100%.")
    aligned["strategy_wealth"] = initial_wealth * (
        1.0 + aligned["net_strategy_return"]
    ).cumprod()
    return aligned


def build_benchmark_returns(
    risky_returns: pd.Series,
    defensive_returns: pd.Series,
    static_risky_weight: float = 0.6,
) -> pd.DataFrame:
    """Construct risky, defensive, and static-allocation benchmarks."""
    if not 0.0 <= static_risky_weight <= 1.0:
        raise ValueError("Static risky weight must lie in [0, 1].")
    aligned = pd.concat(
        [
            risky_returns.rename("risky_buy_and_hold"),
            defensive_returns.rename("defensive_buy_and_hold"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("Benchmark returns have no common dates.")
    aligned["static_allocation"] = (
        static_risky_weight * aligned["risky_buy_and_hold"]
        + (1.0 - static_risky_weight) * aligned["defensive_buy_and_hold"]
    )
    return aligned


def calculate_performance_metrics(
    returns: pd.Series,
    risk_free_returns: pd.Series | None = None,
    trading_days_per_year: int = 252,
) -> dict[str, float]:
    """Calculate total/annual return, volatility, Sharpe, and drawdown."""
    clean_returns = pd.to_numeric(returns, errors="coerce").dropna()
    if clean_returns.empty:
        raise ValueError("Return series is empty.")
    if not np.isfinite(clean_returns.to_numpy()).all():
        raise ValueError("Return series contains nonfinite values.")
    if (clean_returns <= -1.0).any():
        raise ValueError("Return series contains a loss of at least 100%.")
    if trading_days_per_year <= 0:
        raise ValueError("Trading days per year must be positive.")

    wealth = (1.0 + clean_returns).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    annualized_return = float(
        wealth.iloc[-1] ** (trading_days_per_year / len(clean_returns)) - 1.0
    )
    annualized_volatility = float(
        clean_returns.std(ddof=1) * np.sqrt(trading_days_per_year)
    )

    if risk_free_returns is None:
        excess_returns = clean_returns
    else:
        excess_returns = pd.concat(
            [clean_returns, risk_free_returns],
            axis=1,
            join="inner",
        ).dropna()
        excess_returns = excess_returns.iloc[:, 0] - excess_returns.iloc[:, 1]
    excess_std = excess_returns.std(ddof=1)
    sharpe_ratio = (
        float(
            np.sqrt(trading_days_per_year)
            * excess_returns.mean()
            / excess_std
        )
        if np.isfinite(excess_std) and excess_std > 0.0
        else np.nan
    )

    drawdown = wealth / wealth.cummax() - 1.0
    maximum_drawdown = float(drawdown.min())
    return {
        "number_of_observations": int(len(clean_returns)),
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "maximum_drawdown": maximum_drawdown,
    }


def evaluate_target_weights(
    risky_returns: pd.Series,
    defensive_returns: pd.Series,
    target_weights: pd.Series,
    transaction_cost_bps: float,
    execution_delay_days: int,
    static_risky_weight: float,
    initial_wealth: float,
    evaluation_index: pd.Index | None,
) -> dict:
    """Apply accounting and metrics to an already constructed target series."""
    implemented = apply_execution_lag(target_weights, execution_delay_days)
    turnover_costs = calculate_turnover_and_transaction_costs(
        implemented,
        transaction_cost_bps,
    )
    daily_results = calculate_strategy_returns(
        risky_returns,
        defensive_returns,
        implemented,
        turnover_costs["transaction_cost"],
        initial_wealth=initial_wealth,
    )
    daily_results["target_risky_weight"] = target_weights.reindex(
        daily_results.index
    )
    daily_results["turnover"] = turnover_costs["turnover"].reindex(
        daily_results.index
    )

    benchmarks = build_benchmark_returns(
        risky_returns,
        defensive_returns,
        static_risky_weight,
    ).reindex(daily_results.index)

    if evaluation_index is not None:
        selected = daily_results.index.intersection(evaluation_index)
        daily_results = daily_results.loc[selected].copy()
        benchmarks = benchmarks.loc[selected].copy()
        if daily_results.empty:
            raise ValueError("No strategy observations fall in the evaluation period.")

    metric_series = {
        "gross_strategy": daily_results["gross_strategy_return"],
        "net_strategy": daily_results["net_strategy_return"],
        **{column: benchmarks[column] for column in benchmarks.columns},
    }
    metric_rows = []
    for name, series in metric_series.items():
        row = {"strategy": name, **calculate_performance_metrics(series)}
        if name == "net_strategy":
            row["total_turnover"] = float(daily_results["turnover"].sum())
            row["total_transaction_cost"] = float(
                daily_results["transaction_cost"].sum()
            )
        else:
            row["total_turnover"] = np.nan
            row["total_transaction_cost"] = np.nan
        metric_rows.append(row)

    return {
        "daily_results": daily_results,
        "benchmark_returns": benchmarks,
        "performance_table": pd.DataFrame(metric_rows),
    }


def evaluate_strategy(
    risky_returns: pd.Series,
    defensive_returns: pd.Series,
    filtered_probabilities: pd.DataFrame,
    transition_matrix: np.ndarray | pd.DataFrame,
    high_risk_state: str,
    strategy_type: str = "continuous",
    threshold: float = 0.5,
    risk_on_weight: float = 1.0,
    risk_off_weight: float = 0.2,
    transaction_cost_bps: float = 5.0,
    execution_delay_days: int = 1,
    static_risky_weight: float = 0.6,
    initial_wealth: float = 1.0,
    emission_matrix: np.ndarray | pd.DataFrame | None = None,
    symbol_names: list[str] | None = None,
    symbol_return_moments: pd.DataFrame | None = None,
    target_annual_volatility: float = 0.10,
    evaluation_index: pd.Index | None = None,
) -> dict:
    """Evaluate one allocation rule using a common causal accounting engine."""
    validate_backtest_inputs(
        risky_returns,
        defensive_returns,
        filtered_probabilities,
        high_risk_state,
    )
    predicted_states = forecast_next_state_probabilities(
        filtered_probabilities,
        transition_matrix,
    )

    predicted_observations = None
    volatility_forecast = None
    if strategy_type == "continuous":
        targets = create_continuous_target_weights(
            predicted_states,
            high_risk_state,
            minimum_risky_weight=risk_off_weight,
            maximum_risky_weight=risk_on_weight,
        )
    elif strategy_type == "binary":
        targets = create_target_risky_weights(
            predicted_states,
            high_risk_state,
            threshold,
            risk_on_weight,
            risk_off_weight,
        )
    elif strategy_type == "volatility_target":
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
            target_annual_volatility,
            minimum_risky_weight=risk_off_weight,
            maximum_risky_weight=risk_on_weight,
        )
        targets = volatility_forecast["target_risky_weight"]
    else:
        raise ValueError(
            "strategy_type must be continuous, binary, or volatility_target."
        )

    results = evaluate_target_weights(
        risky_returns,
        defensive_returns,
        targets,
        transaction_cost_bps,
        execution_delay_days,
        static_risky_weight,
        initial_wealth,
        evaluation_index,
    )
    daily_results = results["daily_results"]
    daily_results["filtered_high_risk_probability"] = (
        filtered_probabilities[high_risk_state].reindex(daily_results.index)
    )
    daily_results["predicted_high_risk_probability"] = (
        predicted_states[high_risk_state].reindex(daily_results.index)
    )
    if volatility_forecast is not None:
        daily_results["predicted_return"] = volatility_forecast[
            "predicted_return"
        ].reindex(daily_results.index)
        daily_results["predicted_annual_volatility"] = volatility_forecast[
            "predicted_annual_volatility"
        ].reindex(daily_results.index)

    results.update(
        {
            "strategy_type": strategy_type,
            "predicted_state_probabilities": predicted_states,
            "predicted_observation_probabilities": predicted_observations,
            "settings": {
                "strategy_type": strategy_type,
                "high_risk_state": high_risk_state,
                "threshold": threshold,
                "risk_on_weight": risk_on_weight,
                "risk_off_weight": risk_off_weight,
                "transaction_cost_bps": transaction_cost_bps,
                "execution_delay_days": execution_delay_days,
                "static_risky_weight": static_risky_weight,
                "initial_wealth": initial_wealth,
                "target_annual_volatility": target_annual_volatility,
            },
        }
    )
    return results


def run_backtest(
    pipeline_results: dict,
    defensive_prices: pd.Series,
    high_risk_state: str,
    threshold: float = 0.5,
    risk_on_weight: float = 1.0,
    risk_off_weight: float = 0.2,
    transaction_cost_bps: float = 5.0,
    execution_delay_days: int = 1,
    static_risky_weight: float = 0.6,
    initial_wealth: float = 1.0,
    target_annual_volatility: float = 0.10,
) -> dict:
    """Run continuous, binary, and volatility-target rules out of sample."""
    required_top_level = {"data", "model", "decoding"}
    if not required_top_level.issubset(pipeline_results):
        raise ValueError(
            f"Pipeline results require keys: {required_top_level}"
        )
    data = pipeline_results["data"]
    decoding = pipeline_results["decoding"]
    model = pipeline_results["model"]

    risky_returns = calculate_risky_portfolio_returns(
        data["close_prices"],
        data["portfolio"],
    )
    defensive_returns = calculate_defensive_returns(defensive_prices)
    filtered_probabilities = pd.concat(
        [
            decoding["training_filtered_probabilities"],
            decoding["test_filtered_probabilities"],
        ]
    ).sort_index()
    if filtered_probabilities.index.has_duplicates:
        raise ValueError("Combined filtered probabilities contain duplicates.")

    state_names = list(model.states)
    symbol_names = list(model.symbols)
    transition_matrix = pd.DataFrame(
        model.p,
        index=state_names,
        columns=state_names,
    )
    emission_matrix = pd.DataFrame(
        model.e,
        index=state_names,
        columns=symbol_names,
    )
    symbol_return_moments = calculate_symbol_return_moments(
        data["training_symbols"],
        risky_returns,
        symbol_names,
    )
    test_index = data["test_symbols"].index

    strategy_results = {}
    for strategy_type in ("continuous", "binary", "volatility_target"):
        strategy_results[strategy_type] = evaluate_strategy(
            risky_returns=risky_returns,
            defensive_returns=defensive_returns,
            filtered_probabilities=filtered_probabilities,
            transition_matrix=transition_matrix,
            high_risk_state=high_risk_state,
            strategy_type=strategy_type,
            threshold=threshold,
            risk_on_weight=risk_on_weight,
            risk_off_weight=risk_off_weight,
            transaction_cost_bps=transaction_cost_bps,
            execution_delay_days=execution_delay_days,
            static_risky_weight=static_risky_weight,
            initial_wealth=initial_wealth,
            emission_matrix=emission_matrix,
            symbol_names=symbol_names,
            symbol_return_moments=symbol_return_moments,
            target_annual_volatility=target_annual_volatility,
            evaluation_index=test_index,
        )

    daily_parts = []
    performance_rows = []
    for strategy_name, result in strategy_results.items():
        selected_columns = [
            "target_risky_weight",
            "implemented_risky_weight",
            "turnover",
            "transaction_cost",
            "net_strategy_return",
            "strategy_wealth",
            "predicted_high_risk_probability",
        ]
        available = [
            column
            for column in selected_columns
            if column in result["daily_results"].columns
        ]
        renamed = result["daily_results"][available].add_prefix(
            f"{strategy_name}_"
        )
        daily_parts.append(renamed)

        strategy_metrics = result["performance_table"].loc[
            result["performance_table"]["strategy"] == "net_strategy"
        ].copy()
        strategy_metrics["strategy"] = strategy_name
        performance_rows.append(strategy_metrics)

    first_result = strategy_results["continuous"]
    benchmark_returns = first_result["benchmark_returns"]
    for benchmark_name in benchmark_returns.columns:
        performance_rows.append(
            pd.DataFrame(
                [
                    {
                        "strategy": benchmark_name,
                        **calculate_performance_metrics(
                            benchmark_returns[benchmark_name]
                        ),
                        "total_turnover": np.nan,
                        "total_transaction_cost": np.nan,
                    }
                ]
            )
        )

    daily_results = pd.concat(daily_parts, axis=1)
    performance_table = pd.concat(performance_rows, ignore_index=True)
    settings = {
        "high_risk_state": high_risk_state,
        "threshold": threshold,
        "risk_on_weight": risk_on_weight,
        "risk_off_weight": risk_off_weight,
        "transaction_cost_bps": transaction_cost_bps,
        "execution_delay_days": execution_delay_days,
        "static_risky_weight": static_risky_weight,
        "initial_wealth": initial_wealth,
        "target_annual_volatility": target_annual_volatility,
        "test_start": str(test_index.min()),
        "test_end": str(test_index.max()),
    }
    return {
        "strategies": strategy_results,
        "daily_results": daily_results,
        "benchmark_returns": benchmark_returns,
        "performance_table": performance_table,
        "symbol_return_moments": symbol_return_moments,
        "settings": settings,
    }


def save_backtest_outputs(
    results: dict,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save daily results, benchmarks, metrics, moments, and settings."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "daily_results": output_dir / "daily_results.csv",
        "benchmark_returns": output_dir / "benchmark_returns.csv",
        "performance_table": output_dir / "performance_metrics.csv",
        "symbol_return_moments": output_dir / "symbol_return_moments.csv",
        "summary": output_dir / "backtest_summary.json",
    }
    results["daily_results"].to_csv(
        paths["daily_results"],
        index_label="date",
    )
    results["benchmark_returns"].to_csv(
        paths["benchmark_returns"],
        index_label="date",
    )
    results["performance_table"].to_csv(
        paths["performance_table"],
        index=False,
    )
    results["symbol_return_moments"].to_csv(
        paths["symbol_return_moments"],
        index_label="observation",
    )
    paths["summary"].write_text(
        json.dumps(results["settings"], indent=4, default=str),
        encoding="utf-8",
    )
    return paths
