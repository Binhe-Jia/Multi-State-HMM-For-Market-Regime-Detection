"""Backtest the existing strategies on paths from ``monte_carlo.sim_hmm``.

The teammate-owned ``monte_carlo.py`` remains unchanged. This module supplies
the integration that its categorical simulator does not provide:

1. Fit the project's discrete HMM with ``pipeline.run_pipeline``.
2. Call ``monte_carlo.sim_hmm`` to generate hidden states and symbols.
3. Map each simulated symbol to a jointly sampled historical risky/defensive
   return pair from the training sample.
4. Re-filter the simulated symbols with the fitted HMM. The strategy never
   receives the simulated true hidden states.
5. Reuse ``backtest.evaluate_strategy`` for continuous, binary, and
   volatility-target allocation rules.
6. Save path-level metrics, cross-path summaries, and a small set of detailed
   sample paths.

The return layer is an empirical conditional bootstrap, not a Gaussian return
model. Sampling risky and defensive returns from the same historical row
preserves their observed within-day dependence conditional on the symbol. It
does not preserve all serial dependence within a symbol category.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydtmc import HiddenMarkovModel

from backtest import (
    calculate_defensive_returns,
    calculate_risky_portfolio_returns,
    calculate_symbol_return_moments,
    evaluate_strategy,
)
from backtest_pipeline import download_defensive_prices
from config import (
    CANDIDATE_MODELS,
    INTERVAL,
    MARKET_TICKER,
    PERIOD,
    POSSIBLE_SYMBOLS,
    RANDOM_SEED,
    SPLIT_DATE,
)
from hmm import get_filtered_probabilities
from monte_carlo import sim_hmm
from pipeline import run_pipeline


@dataclass(frozen=True)
class MonteCarloBacktestConfig:
    """Reproducible simulation and strategy settings.

    ``trading_days_per_path`` is passed to ``sim_hmm`` as its ``steps``
    argument. PyDTMC returns the initial state-symbol pair plus one pair per
    transition. The one-day execution lag then leaves approximately the
    requested number of realized strategy returns.
    """

    number_of_paths: int = 100
    trading_days_per_path: int = 252
    random_seed: int = RANDOM_SEED
    initial_state: str | None = None
    number_of_sample_paths: int = 5
    threshold: float = 0.50
    risk_on_weight: float = 1.00
    risk_off_weight: float = 0.20
    target_annual_volatility: float = 0.10
    transaction_cost_bps: float = 5.0
    execution_delay_days: int = 1
    static_risky_weight: float = 0.60
    initial_wealth: float = 1.0


# ---------------------------------------------------------------------------
# VS CODE RUN SETTINGS
# ---------------------------------------------------------------------------
DEFAULT_PORTFOLIO_PATH = "portfolio.csv"
DEFAULT_DEFENSIVE_TICKER = "CASH.TO"
DEFAULT_NUMBER_OF_STATES = 2
DEFAULT_CONFIG = MonteCarloBacktestConfig()
DEFAULT_OUTPUT_DIR = "outputs/tables/monte_carlo_backtest"
STRATEGY_TYPES = ("continuous", "binary", "volatility_target")


def validate_backtest_config(
    model: HiddenMarkovModel,
    config: MonteCarloBacktestConfig,
) -> str:
    """Validate simulation settings and return the selected initial state."""
    states = list(model.states)
    if config.number_of_paths <= 0:
        raise ValueError("number_of_paths must be positive.")
    if config.trading_days_per_path < 2:
        raise ValueError("trading_days_per_path must be at least two.")
    if not 0 <= config.number_of_sample_paths <= config.number_of_paths:
        raise ValueError(
            "number_of_sample_paths must lie between zero and number_of_paths."
        )
    if not 0.0 <= config.threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1].")
    if not 0.0 <= config.risk_off_weight <= config.risk_on_weight <= 1.0:
        raise ValueError(
            "Require 0 <= risk_off_weight <= risk_on_weight <= 1."
        )
    if config.target_annual_volatility <= 0.0:
        raise ValueError("target_annual_volatility must be positive.")
    if config.transaction_cost_bps < 0.0:
        raise ValueError("transaction_cost_bps cannot be negative.")
    if config.execution_delay_days < 1:
        raise ValueError("execution_delay_days must be at least one.")
    if not 0.0 <= config.static_risky_weight <= 1.0:
        raise ValueError("static_risky_weight must lie in [0, 1].")
    if config.initial_wealth <= 0.0:
        raise ValueError("initial_wealth must be positive.")

    initial_state = config.initial_state or states[0]
    if initial_state not in states:
        raise ValueError(f"Unknown initial state: {initial_state}")
    return initial_state


def build_empirical_return_pools(
    training_symbols: pd.Series,
    risky_returns: pd.Series,
    defensive_returns: pd.Series,
    symbol_names: list[str],
) -> dict[str, pd.DataFrame]:
    """Group complete historical risky/defensive return pairs by symbol.

    Only training-period dates are used. Sampling complete rows rather than
    sampling each asset separately preserves the observed contemporaneous
    relationship between the risky and defensive sleeves.
    """
    if training_symbols.empty:
        raise ValueError("Training symbols are empty.")
    if not symbol_names or len(symbol_names) != len(set(symbol_names)):
        raise ValueError("symbol_names must be nonempty and unique.")

    aligned = pd.concat(
        [
            training_symbols.rename("observation").astype(str),
            risky_returns.rename("risky_return"),
            defensive_returns.rename("defensive_return"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError(
            "No complete training dates align symbols, risky returns, and "
            "defensive returns."
        )
    numeric_values = aligned[["risky_return", "defensive_return"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(numeric_values).all():
        raise ValueError("Aligned training returns contain nonfinite values.")
    if (numeric_values <= -1.0).any():
        raise ValueError("A training return is less than or equal to -100%.")

    unknown_symbols = set(aligned["observation"]) - set(symbol_names)
    if unknown_symbols:
        raise ValueError(f"Unknown training symbols: {unknown_symbols}")

    pools: dict[str, pd.DataFrame] = {}
    for symbol in symbol_names:
        pool = aligned.loc[
            aligned["observation"] == symbol,
            ["risky_return", "defensive_return"],
        ].copy()
        if pool.empty:
            raise ValueError(
                f"No complete historical return pairs for symbol: {symbol}"
            )
        pools[symbol] = pool.reset_index(drop=True)
    return pools


def summarize_return_pools(
    return_pools: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Describe the empirical distributions used by the bootstrap layer."""
    rows = []
    for symbol, pool in return_pools.items():
        correlation = pool["risky_return"].corr(pool["defensive_return"])
        rows.append(
            {
                "symbol": symbol,
                "number_of_return_pairs": len(pool),
                "mean_risky_return": pool["risky_return"].mean(),
                "risky_return_volatility": pool["risky_return"].std(ddof=1),
                "mean_defensive_return": pool["defensive_return"].mean(),
                "defensive_return_volatility": pool[
                    "defensive_return"
                ].std(ddof=1),
                "risky_defensive_correlation": correlation,
            }
        )
    return pd.DataFrame(rows)


def sample_joint_returns(
    simulated_symbols: pd.Series,
    return_pools: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample one complete risky/defensive return pair for every symbol."""
    if simulated_symbols.empty:
        raise ValueError("Simulated symbols are empty.")
    rows = []
    for symbol in simulated_symbols.astype(str):
        if symbol not in return_pools:
            raise ValueError(f"No return pool for simulated symbol: {symbol}")
        pool = return_pools[symbol]
        row_number = int(rng.integers(0, len(pool)))
        sampled = pool.iloc[row_number]
        rows.append(
            {
                "risky_return": float(sampled["risky_return"]),
                "defensive_return": float(sampled["defensive_return"]),
            }
        )
    return pd.DataFrame(rows, index=simulated_symbols.index)


def simulate_strategy_path(
    model: HiddenMarkovModel,
    return_pools: dict[str, pd.DataFrame],
    symbol_return_moments: pd.DataFrame,
    config: MonteCarloBacktestConfig,
    hmm_seed: int,
    return_seed: int,
) -> dict:
    """Generate one path and evaluate every existing strategy on it.

    The returned true hidden states are retained only for diagnostics and sample
    path displays. Strategy signals are calculated exclusively from filtered
    probabilities obtained from the simulated symbols.
    """
    initial_state = validate_backtest_config(model, config)
    state_names = list(model.states)
    symbol_names = list(model.symbols)
    simulated = sim_hmm(
        model=model,
        initial_state=initial_state,
        steps=config.trading_days_per_path,
        seed=hmm_seed,
    )
    expected_length = config.trading_days_per_path + 1
    if len(simulated) != expected_length:
        raise ValueError(
            f"Expected {expected_length} simulated pairs, received "
            f"{len(simulated)}."
        )

    index = pd.RangeIndex(len(simulated), name="step")
    hidden_states = pd.Series(
        [state for state, _ in simulated],
        index=index,
        name="true_hidden_state",
    )
    simulated_symbols = pd.Series(
        [symbol for _, symbol in simulated],
        index=index,
        name="observation",
    )
    if set(hidden_states) - set(state_names):
        raise ValueError("Simulation produced an unknown hidden state.")
    if set(simulated_symbols) - set(symbol_names):
        raise ValueError("Simulation produced an unknown observation symbol.")

    filtered_probabilities = get_filtered_probabilities(
        model,
        simulated_symbols,
    )
    sampled_returns = sample_joint_returns(
        simulated_symbols,
        return_pools,
        np.random.default_rng(return_seed),
    )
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
    high_risk_state = state_names[-1]

    strategy_results: dict[str, dict] = {}
    for strategy_type in STRATEGY_TYPES:
        strategy_results[strategy_type] = evaluate_strategy(
            risky_returns=sampled_returns["risky_return"],
            defensive_returns=sampled_returns["defensive_return"],
            filtered_probabilities=filtered_probabilities,
            transition_matrix=transition_matrix,
            high_risk_state=high_risk_state,
            strategy_type=strategy_type,
            threshold=config.threshold,
            risk_on_weight=config.risk_on_weight,
            risk_off_weight=config.risk_off_weight,
            transaction_cost_bps=config.transaction_cost_bps,
            execution_delay_days=config.execution_delay_days,
            static_risky_weight=config.static_risky_weight,
            initial_wealth=config.initial_wealth,
            emission_matrix=emission_matrix,
            symbol_names=symbol_names,
            symbol_return_moments=symbol_return_moments,
            target_annual_volatility=config.target_annual_volatility,
        )

    return {
        "hidden_states": hidden_states,
        "simulated_symbols": simulated_symbols,
        "sampled_returns": sampled_returns,
        "filtered_probabilities": filtered_probabilities,
        "strategy_results": strategy_results,
        "hmm_seed": hmm_seed,
        "return_seed": return_seed,
    }


def _collect_path_metrics(
    path_number: int,
    path_result: dict,
) -> list[dict]:
    """Create one tidy metric row per strategy and benchmark for one path."""
    rows = []
    strategy_results = path_result["strategy_results"]
    for strategy_name, result in strategy_results.items():
        metrics = result["performance_table"].loc[
            result["performance_table"]["strategy"] == "net_strategy"
        ].iloc[0].to_dict()
        metrics.update(
            {
                "path_number": path_number,
                "strategy": strategy_name,
                "hmm_seed": path_result["hmm_seed"],
                "return_seed": path_result["return_seed"],
            }
        )
        rows.append(metrics)

    first_result = strategy_results[STRATEGY_TYPES[0]]
    for benchmark_name in (
        "risky_buy_and_hold",
        "defensive_buy_and_hold",
        "static_allocation",
    ):
        metrics = first_result["performance_table"].loc[
            first_result["performance_table"]["strategy"] == benchmark_name
        ].iloc[0].to_dict()
        metrics.update(
            {
                "path_number": path_number,
                "strategy": benchmark_name,
                "hmm_seed": path_result["hmm_seed"],
                "return_seed": path_result["return_seed"],
            }
        )
        rows.append(metrics)
    return rows


def _build_sample_path(
    path_number: int,
    path_result: dict,
) -> pd.DataFrame:
    """Combine latent diagnostics, observable data, and strategy results."""
    frame = pd.concat(
        [
            path_result["hidden_states"],
            path_result["simulated_symbols"],
            path_result["sampled_returns"],
            path_result["filtered_probabilities"].add_prefix("filtered_"),
        ],
        axis=1,
    )
    for strategy_name, result in path_result["strategy_results"].items():
        daily = result["daily_results"]
        columns = [
            "implemented_risky_weight",
            "transaction_cost",
            "net_strategy_return",
            "strategy_wealth",
            "predicted_high_risk_probability",
        ]
        available = [column for column in columns if column in daily.columns]
        frame = frame.join(
            daily[available].add_prefix(f"{strategy_name}_"),
            how="left",
        )
    frame.insert(0, "path_number", path_number)
    frame.insert(1, "step", frame.index)
    return frame.reset_index(drop=True)


def summarize_path_metrics(path_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize strategy and benchmark performance across simulated paths."""
    if path_metrics.empty:
        raise ValueError("Path metrics are empty.")
    required_columns = {
        "path_number",
        "strategy",
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "maximum_drawdown",
    }
    missing = required_columns - set(path_metrics.columns)
    if missing:
        raise ValueError(f"Path metrics are missing columns: {missing}")

    total_return_pivot = path_metrics.pivot(
        index="path_number",
        columns="strategy",
        values="total_return",
    )
    drawdown_pivot = path_metrics.pivot(
        index="path_number",
        columns="strategy",
        values="maximum_drawdown",
    )
    rows = []
    for strategy_name, group in path_metrics.groupby("strategy", sort=False):
        total_returns = group["total_return"]
        row = {
            "strategy": strategy_name,
            "number_of_paths": group["path_number"].nunique(),
            "mean_total_return": total_returns.mean(),
            "median_total_return": total_returns.median(),
            "fifth_percentile_total_return": total_returns.quantile(0.05),
            "ninety_fifth_percentile_total_return": total_returns.quantile(0.95),
            "mean_annualized_return": group["annualized_return"].mean(),
            "mean_annualized_volatility": group[
                "annualized_volatility"
            ].mean(),
            "mean_sharpe_ratio": group["sharpe_ratio"].mean(),
            "mean_maximum_drawdown": group["maximum_drawdown"].mean(),
            "fifth_percentile_maximum_drawdown": group[
                "maximum_drawdown"
            ].quantile(0.05),
            "mean_total_turnover": group["total_turnover"].mean(),
            "mean_total_transaction_cost": group[
                "total_transaction_cost"
            ].mean(),
        }
        if strategy_name in STRATEGY_TYPES:
            row["probability_outperform_risky"] = float(
                (
                    total_return_pivot[strategy_name]
                    > total_return_pivot["risky_buy_and_hold"]
                ).mean()
            )
            row["probability_outperform_static"] = float(
                (
                    total_return_pivot[strategy_name]
                    > total_return_pivot["static_allocation"]
                ).mean()
            )
            row["probability_smaller_drawdown_than_risky"] = float(
                (
                    drawdown_pivot[strategy_name]
                    > drawdown_pivot["risky_buy_and_hold"]
                ).mean()
            )
            row["probability_smaller_drawdown_than_static"] = float(
                (
                    drawdown_pivot[strategy_name]
                    > drawdown_pivot["static_allocation"]
                ).mean()
            )
        else:
            row["probability_outperform_risky"] = np.nan
            row["probability_outperform_static"] = np.nan
            row["probability_smaller_drawdown_than_risky"] = np.nan
            row["probability_smaller_drawdown_than_static"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_monte_carlo_backtest(
    model: HiddenMarkovModel,
    return_pools: dict[str, pd.DataFrame],
    symbol_return_moments: pd.DataFrame,
    config: MonteCarloBacktestConfig,
) -> dict:
    """Simulate all paths, run existing strategies, and summarize outcomes."""
    validate_backtest_config(model, config)
    seed_sequence = np.random.SeedSequence(config.random_seed)
    child_sequences = seed_sequence.spawn(config.number_of_paths * 2)
    seeds = [
        int(sequence.generate_state(1, dtype=np.uint32)[0])
        for sequence in child_sequences
    ]

    metric_rows = []
    sample_paths = []
    for path_number in range(config.number_of_paths):
        path_result = simulate_strategy_path(
            model=model,
            return_pools=return_pools,
            symbol_return_moments=symbol_return_moments,
            config=config,
            hmm_seed=seeds[2 * path_number],
            return_seed=seeds[2 * path_number + 1],
        )
        metric_rows.extend(_collect_path_metrics(path_number, path_result))
        if path_number < config.number_of_sample_paths:
            sample_paths.append(_build_sample_path(path_number, path_result))

    path_metrics = pd.DataFrame(metric_rows)
    summary = summarize_path_metrics(path_metrics)
    sample_path_table = (
        pd.concat(sample_paths, ignore_index=True)
        if sample_paths
        else pd.DataFrame()
    )
    return {
        "path_metrics": path_metrics,
        "summary": summary,
        "sample_paths": sample_path_table,
        "return_pool_summary": summarize_return_pools(return_pools),
        "settings": asdict(config),
    }


def save_monte_carlo_backtest_outputs(
    results: dict,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save path metrics, summaries, samples, return pools, and settings."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "path_metrics": output_dir / "path_metrics.csv",
        "summary": output_dir / "monte_carlo_backtest_summary.csv",
        "sample_paths": output_dir / "sample_paths.csv",
        "return_pool_summary": output_dir / "return_pool_summary.csv",
        "settings": output_dir / "monte_carlo_backtest_settings.json",
    }
    results["path_metrics"].to_csv(paths["path_metrics"], index=False)
    results["summary"].to_csv(paths["summary"], index=False)
    results["sample_paths"].to_csv(paths["sample_paths"], index=False)
    results["return_pool_summary"].to_csv(
        paths["return_pool_summary"],
        index=False,
    )
    paths["settings"].write_text(
        json.dumps(results["settings"], indent=4, default=str),
        encoding="utf-8",
    )
    return paths


def print_monte_carlo_backtest_summary(results: dict) -> None:
    """Print cross-path performance and output locations."""
    print("\nMonte Carlo strategy backtest completed.")
    print("\nCross-path summary:")
    print(results["summary"].to_string(index=False))
    if results.get("saved_paths"):
        print("\nSaved outputs:")
        for name, path in results["saved_paths"].items():
            print(f"  {name}: {path}")


def main() -> dict:
    """Fit the model and run the default Monte Carlo strategy experiment."""
    project_root = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output_dir = project_root / DEFAULT_OUTPUT_DIR / timestamp
    number_of_states = DEFAULT_NUMBER_OF_STATES

    print("Fitting the HMM used for Monte Carlo generation and inference...")
    pipeline_results = run_pipeline(
        portfolio_path=project_root / DEFAULT_PORTFOLIO_PATH,
        market_ticker=MARKET_TICKER,
        interval=INTERVAL,
        period=PERIOD,
        split_date=SPLIT_DATE,
        possible_states=CANDIDATE_MODELS[number_of_states],
        possible_symbols=POSSIBLE_SYMBOLS,
        output_root=output_dir / "fitted_model",
    )

    print(f"Downloading defensive asset: {DEFAULT_DEFENSIVE_TICKER}...")
    defensive_prices = download_defensive_prices(
        ticker=DEFAULT_DEFENSIVE_TICKER,
        period=PERIOD,
        interval=INTERVAL,
    )
    data = pipeline_results["data"]
    risky_returns = calculate_risky_portfolio_returns(
        data["close_prices"],
        data["portfolio"],
    )
    defensive_returns = calculate_defensive_returns(defensive_prices)
    return_pools = build_empirical_return_pools(
        training_symbols=data["training_symbols"],
        risky_returns=risky_returns,
        defensive_returns=defensive_returns,
        symbol_names=list(pipeline_results["model"].symbols),
    )
    symbol_return_moments = calculate_symbol_return_moments(
        data["training_symbols"],
        risky_returns,
        list(pipeline_results["model"].symbols),
    )

    print("Simulating paths and running the existing backtest strategies...")
    results = run_monte_carlo_backtest(
        model=pipeline_results["model"],
        return_pools=return_pools,
        symbol_return_moments=symbol_return_moments,
        config=DEFAULT_CONFIG,
    )
    results["settings"].update(
        {
            "portfolio_path": str(project_root / DEFAULT_PORTFOLIO_PATH),
            "defensive_ticker": DEFAULT_DEFENSIVE_TICKER,
            "market_ticker": MARKET_TICKER,
            "period": PERIOD,
            "split_date": SPLIT_DATE,
            "number_of_states": number_of_states,
            "state_names": CANDIDATE_MODELS[number_of_states],
            "symbol_names": POSSIBLE_SYMBOLS,
            "return_generation_method": (
                "joint empirical bootstrap conditional on simulated symbol"
            ),
            "true_hidden_states_used_by_strategy": False,
        }
    )
    results["saved_paths"] = save_monte_carlo_backtest_outputs(
        results,
        output_dir,
    )
    results["output_dir"] = output_dir
    print_monte_carlo_backtest_summary(results)
    return results


if __name__ == "__main__":
    main()
