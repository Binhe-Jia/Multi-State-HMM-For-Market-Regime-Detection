"""Orchestrate strategy generation and historical backtesting.

The project now has three separate layers:

``strategy.py``
    Forecasts risk and defines target allocations and rebalancing rules.

``backtest.py``
    Calculates execution lag, turnover, transaction costs, realized returns,
    benchmarks, wealth, and performance statistics.

``backtest_pipeline.py``
    Connects those layers to ``pipeline.run_pipeline`` output, enforces that a
    user-selected evaluation window lies inside the held-out test period, and
    optionally saves the completed experiment.

The backtesting window is inclusive. A request such as ``test_start='2025-01-01'``
and ``test_end='2025-12-31'`` selects the available trading observations inside
calendar year 2025. The HMM signal is still constructed over the combined
training/test probability history before execution lagging, so the first return
inside the requested window can use information available immediately before
that window.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from backtest import (
    calculate_defensive_returns,
    calculate_performance_metrics,
    calculate_risky_portfolio_returns,
    calculate_symbol_return_moments,
    evaluate_target_weights,
    save_backtest_outputs,
)
from strategy import (
    StrategyConfig,
    default_strategy_configs,
    generate_strategy_signals,
    validate_strategy_config,
)
from config import (
    CANDIDATE_MODELS,
    INTERVAL,
    MARKET_TICKER,
    PERIOD,
    POSSIBLE_SYMBOLS,
    SPLIT_DATE,
)
from pipeline import run_pipeline


# ---------------------------------------------------------------------------
# VS CODE RUN SETTINGS
# ---------------------------------------------------------------------------
# Edit these values, save the file, and click the VS Code Run button. No
# command-line arguments are required. ``CASH.TO`` is an editable project
# default for the defensive sleeve; replace it if the project uses another
# cash, bond, or defensive proxy.

DEFAULT_DEFENSIVE_TICKER = "CASH.TO"
DEFAULT_PORTFOLIO_PATH = "portfolio_test.csv"

# ``None`` uses the complete held-out test period beginning at SPLIT_DATE.
DEFAULT_TEST_START: str | None = None
DEFAULT_TEST_END: str | None = None

DEFAULT_THRESHOLD = 0.50
DEFAULT_RISK_ON_WEIGHT = 1.00
DEFAULT_RISK_OFF_WEIGHT = 0.20
DEFAULT_TARGET_VOLATILITY = 0.10
DEFAULT_MINIMUM_REBALANCE_CHANGE = 0.00
DEFAULT_MAXIMUM_REBALANCE_CHANGE: float | None = None
DEFAULT_TRANSACTION_COST_BPS = 5.0
DEFAULT_EXECUTION_DELAY_DAYS = 1
DEFAULT_STATIC_RISKY_WEIGHT = 0.60
DEFAULT_INITIAL_WEALTH = 1.0
DEFAULT_OUTPUT_DIR = "outputs/tables/backtest"


def select_test_window(
    available_test_dates: pd.Index,
    test_start: str | pd.Timestamp | None = None,
    test_end: str | pd.Timestamp | None = None,
) -> pd.Index:
    """Select an inclusive evaluation window inside the held-out test period.

    The function rejects requests extending into training data or beyond the
    downloaded test sample. Dates do not need to be trading dates; the function
    selects all available observations between the requested boundaries.
    """
    if len(available_test_dates) == 0:
        raise ValueError("The pipeline contains no held-out test dates.")
    if available_test_dates.has_duplicates:
        raise ValueError("Held-out test dates contain duplicates.")
    if not available_test_dates.is_monotonic_increasing:
        available_test_dates = available_test_dates.sort_values()

    available_start = pd.Timestamp(available_test_dates.min())
    available_end = pd.Timestamp(available_test_dates.max())
    requested_start = (
        available_start if test_start is None else pd.Timestamp(test_start)
    )
    requested_end = available_end if test_end is None else pd.Timestamp(test_end)

    if requested_start > requested_end:
        raise ValueError("test_start must not be after test_end.")
    if requested_start < available_start:
        raise ValueError(
            "Requested test_start precedes the held-out test period: "
            f"{available_start.date()}."
        )
    if requested_end > available_end:
        raise ValueError(
            "Requested test_end exceeds the available test period: "
            f"{available_end.date()}."
        )

    mask = (
        (available_test_dates >= requested_start)
        & (available_test_dates <= requested_end)
    )
    selected_dates = available_test_dates[mask]
    if len(selected_dates) < 2:
        raise ValueError(
            "The requested window must contain at least two test observations."
        )
    return selected_dates


def _combine_strategy_outputs(
    strategy_results: dict[str, dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Combine per-strategy audit tables and retain benchmark metrics once."""
    if not strategy_results:
        raise ValueError("No strategy results were produced.")

    daily_parts = []
    performance_rows = []
    first_result = next(iter(strategy_results.values()))

    for strategy_name, result in strategy_results.items():
        daily = result["daily_results"]
        columns_to_keep = [
            "filtered_high_risk_probability",
            "predicted_high_risk_probability",
            "raw_target_risky_weight",
            "target_risky_weight",
            "implemented_risky_weight",
            "turnover",
            "transaction_cost",
            "gross_strategy_return",
            "net_strategy_return",
            "strategy_wealth",
            "predicted_return",
            "predicted_annual_volatility",
        ]
        available_columns = [
            column for column in columns_to_keep if column in daily.columns
        ]
        daily_parts.append(
            daily[available_columns].add_prefix(f"{strategy_name}_")
        )

        net_metrics = result["performance_table"].loc[
            result["performance_table"]["strategy"] == "net_strategy"
        ].copy()
        net_metrics["strategy"] = strategy_name
        performance_rows.append(net_metrics)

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

    return (
        pd.concat(daily_parts, axis=1),
        benchmark_returns,
        pd.concat(performance_rows, ignore_index=True),
    )


def run_backtesting_pipeline(
    pipeline_results: dict,
    defensive_prices: pd.Series,
    test_start: str | pd.Timestamp | None = None,
    test_end: str | pd.Timestamp | None = None,
    strategy_configs: list[StrategyConfig] | None = None,
    high_risk_state: str | None = None,
    transaction_cost_bps: float = 5.0,
    execution_delay_days: int = 1,
    static_risky_weight: float = 0.60,
    initial_wealth: float = 1.0,
    output_dir: str | Path | None = None,
) -> dict:
    """Run user-selected held-out windows through one or more strategies.

    Parameters
    ----------
    pipeline_results:
        In-memory dictionary returned by ``pipeline.run_pipeline``.
    defensive_prices:
        Adjusted closing-price Series for the chosen defensive asset.
    test_start, test_end:
        Optional inclusive boundaries. Both must remain inside the original
        pipeline test period.
    strategy_configs:
        Strategy and rebalancing definitions. When omitted, the continuous,
        binary, and volatility-target defaults are all evaluated.
    high_risk_state:
        Default risk-state label. When omitted, the last model state is used,
        consistent with the project's low-to-high risk ordering.
    output_dir:
        Optional directory. When supplied, the standard backtest CSV and JSON
        outputs are saved automatically.
    """
    required_keys = {"data", "model", "decoding"}
    if not required_keys.issubset(pipeline_results):
        raise ValueError(f"Pipeline results require keys: {required_keys}")
    data = pipeline_results["data"]
    decoding = pipeline_results["decoding"]
    model = pipeline_results["model"]

    state_names = list(model.states)
    symbol_names = list(model.symbols)
    if high_risk_state is None:
        high_risk_state = state_names[-1]
    if high_risk_state not in state_names:
        raise ValueError(f"Unknown high-risk state: {high_risk_state}")

    if strategy_configs is None:
        strategy_configs = default_strategy_configs(high_risk_state)
    if not strategy_configs:
        raise ValueError("At least one strategy configuration is required.")
    strategy_names = [config.name for config in strategy_configs]
    if len(strategy_names) != len(set(strategy_names)):
        raise ValueError("Strategy configuration names must be unique.")
    for config in strategy_configs:
        validate_strategy_config(config)
        if config.high_risk_state not in state_names:
            raise ValueError(
                f"Strategy {config.name} uses an unknown high-risk state: "
                f"{config.high_risk_state}"
            )

    available_test_dates = data["test_symbols"].index
    evaluation_index = select_test_window(
        available_test_dates,
        test_start,
        test_end,
    )

    # Returns are prepared once so every rule sees identical market data.
    risky_returns = calculate_risky_portfolio_returns(
        data["close_prices"],
        data["portfolio"],
    )
    defensive_returns = calculate_defensive_returns(defensive_prices)

    # Concatenating before signal generation preserves the filter distribution
    # across the train/test boundary. Execution lag is applied before the user
    # window is selected, so the first evaluated allocation remains causal.
    filtered_probabilities = pd.concat(
        [
            decoding["training_filtered_probabilities"],
            decoding["test_filtered_probabilities"],
        ]
    ).sort_index()
    if filtered_probabilities.index.has_duplicates:
        raise ValueError("Combined filtered probabilities contain duplicates.")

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

    strategy_results: dict[str, dict] = {}
    for config in strategy_configs:
        signals = generate_strategy_signals(
            filtered_probabilities=filtered_probabilities,
            transition_matrix=transition_matrix,
            config=config,
            emission_matrix=emission_matrix,
            symbol_names=symbol_names,
            symbol_return_moments=symbol_return_moments,
        )
        accounting = evaluate_target_weights(
            risky_returns=risky_returns,
            defensive_returns=defensive_returns,
            target_weights=signals["signal_table"]["target_risky_weight"],
            transaction_cost_bps=transaction_cost_bps,
            execution_delay_days=execution_delay_days,
            static_risky_weight=static_risky_weight,
            initial_wealth=initial_wealth,
            evaluation_index=evaluation_index,
        )

        # Attach signal-time information to the return-time audit table. Raw and
        # final targets are useful for explaining whether the rebalancing band
        # or step-size cap changed a desired trade.
        daily_results = accounting["daily_results"]
        for column in signals["signal_table"].columns:
            daily_results[column] = signals["signal_table"][column].reindex(
                daily_results.index
            )
        strategy_results[config.name] = {
            **accounting,
            **signals,
            "daily_results": daily_results,
        }

    daily_results, benchmark_returns, performance_table = (
        _combine_strategy_outputs(strategy_results)
    )
    settings = {
        "test_start": pd.Timestamp(evaluation_index.min()).date().isoformat(),
        "test_end": pd.Timestamp(evaluation_index.max()).date().isoformat(),
        "available_test_start": pd.Timestamp(
            available_test_dates.min()
        ).date().isoformat(),
        "available_test_end": pd.Timestamp(
            available_test_dates.max()
        ).date().isoformat(),
        "transaction_cost_bps": transaction_cost_bps,
        "execution_delay_days": execution_delay_days,
        "static_risky_weight": static_risky_weight,
        "initial_wealth": initial_wealth,
        "strategies": [result["config"] for result in strategy_results.values()],
    }
    results = {
        "strategies": strategy_results,
        "daily_results": daily_results,
        "benchmark_returns": benchmark_returns,
        "performance_table": performance_table,
        "symbol_return_moments": symbol_return_moments,
        "evaluation_index": evaluation_index,
        "settings": settings,
    }
    if output_dir is not None:
        results["saved_paths"] = save_backtest_outputs(results, output_dir)
    return results


def download_defensive_prices(
    ticker: str,
    period: str,
    interval: str,
) -> pd.Series:
    """Download one defensive asset and normalize yfinance's output shape.

    Depending on the yfinance version, selecting ``Close`` for a single ticker
    may return either a Series or a one-column DataFrame. The backtest requires
    a Series, so this helper handles both cases and validates that prices were
    actually returned.
    """
    if not ticker.strip():
        raise ValueError("Defensive ticker cannot be empty.")
    history = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
    )
    if history.empty or "Close" not in history.columns:
        raise ValueError(f"No defensive closing prices returned for {ticker}.")

    prices = history["Close"]
    if isinstance(prices, pd.DataFrame):
        if ticker in prices.columns:
            prices = prices[ticker]
        elif prices.shape[1] == 1:
            prices = prices.iloc[:, 0]
        else:
            raise ValueError(
                f"Could not identify the defensive price column for {ticker}."
            )
    prices = prices.dropna().copy()
    if prices.empty:
        raise ValueError(f"Defensive closing prices are empty for {ticker}.")
    prices.name = ticker
    return prices


def print_backtest_summary(results: dict) -> None:
    """Print the evaluation window, performance table, and saved file paths."""
    settings = results["settings"]
    print("\nBacktest completed.")
    print(
        "Evaluation window:",
        settings["test_start"],
        "to",
        settings["test_end"],
    )
    print("\nPerformance comparison:")
    print(results["performance_table"].to_string(index=False))

    saved_paths = results.get("saved_paths")
    if saved_paths:
        print("\nSaved outputs:")
        for name, path in saved_paths.items():
            print(f"  {name}: {path}")


def build_argument_parser() -> argparse.ArgumentParser:
    """Define command-line inputs for a reproducible backtest run."""
    parser = argparse.ArgumentParser(
        description=(
            "Fit the project's two-state HMM and run the historical "
            "backtesting strategies on a held-out date window."
        )
    )
    parser.add_argument(
        "--defensive-ticker",
        default=DEFAULT_DEFENSIVE_TICKER,
        help=(
            "Yahoo Finance ticker used for the defensive sleeve. "
            f"Defaults to {DEFAULT_DEFENSIVE_TICKER}."
        ),
    )
    parser.add_argument(
        "--portfolio",
        default=DEFAULT_PORTFOLIO_PATH,
        help="Portfolio CSV path, relative to the project root if not absolute.",
    )
    parser.add_argument(
        "--test-start",
        default=DEFAULT_TEST_START,
        help="Inclusive test start date, for example 2025-01-01.",
    )
    parser.add_argument(
        "--test-end",
        default=DEFAULT_TEST_END,
        help="Inclusive test end date; defaults to the last available date.",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--risk-on-weight",
        type=float,
        default=DEFAULT_RISK_ON_WEIGHT,
    )
    parser.add_argument(
        "--risk-off-weight",
        type=float,
        default=DEFAULT_RISK_OFF_WEIGHT,
    )
    parser.add_argument(
        "--target-volatility",
        type=float,
        default=DEFAULT_TARGET_VOLATILITY,
        help="Annual volatility target used by the robustness strategy.",
    )
    parser.add_argument(
        "--minimum-rebalance-change",
        type=float,
        default=DEFAULT_MINIMUM_REBALANCE_CHANGE,
        help="Ignore desired allocation changes below this amount.",
    )
    parser.add_argument(
        "--maximum-rebalance-change",
        type=float,
        default=DEFAULT_MAXIMUM_REBALANCE_CHANGE,
        help="Optional maximum allocation change at one signal date.",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=DEFAULT_TRANSACTION_COST_BPS,
    )
    parser.add_argument(
        "--execution-delay-days",
        type=int,
        default=DEFAULT_EXECUTION_DELAY_DAYS,
    )
    parser.add_argument(
        "--static-risky-weight",
        type=float,
        default=DEFAULT_STATIC_RISKY_WEIGHT,
    )
    parser.add_argument(
        "--initial-wealth",
        type=float,
        default=DEFAULT_INITIAL_WEALTH,
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory, relative to the project root if not absolute.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict:
    """Run the complete backtest from the command line and print its results."""
    args = build_argument_parser().parse_args(argv)
    project_root = Path(__file__).resolve().parent

    # With no command-line arguments, argparse supplies the editable defaults
    # from the VS CODE RUN SETTINGS section above.
    defensive_ticker = args.defensive_ticker.strip()
    if not defensive_ticker:
        raise ValueError("A defensive ticker is required to run the backtest.")

    portfolio_path = Path(args.portfolio)
    if not portfolio_path.is_absolute():
        portfolio_path = project_root / portfolio_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    print("Running the two-state data and HMM pipeline...")
    pipeline_results = run_pipeline(
        portfolio_path=portfolio_path,
        market_ticker=MARKET_TICKER,
        interval=INTERVAL,
        period=PERIOD,
        split_date=SPLIT_DATE,
        possible_states=CANDIDATE_MODELS[2],
        possible_symbols=POSSIBLE_SYMBOLS,
        output_root=project_root,
    )

    print(f"Downloading defensive asset: {defensive_ticker}...")
    defensive_prices = download_defensive_prices(
        defensive_ticker,
        period=PERIOD,
        interval=INTERVAL,
    )

    high_risk_state = CANDIDATE_MODELS[2][-1]
    shared_config = {
        "high_risk_state": high_risk_state,
        "threshold": args.threshold,
        "risk_on_weight": args.risk_on_weight,
        "risk_off_weight": args.risk_off_weight,
        "target_annual_volatility": args.target_volatility,
        "minimum_rebalance_change": args.minimum_rebalance_change,
        "maximum_rebalance_change": args.maximum_rebalance_change,
    }
    strategy_configs = [
        StrategyConfig(name="continuous", rule="continuous", **shared_config),
        StrategyConfig(name="binary", rule="binary", **shared_config),
        StrategyConfig(
            name="volatility_target",
            rule="volatility_target",
            **shared_config,
        ),
    ]

    print("Running backtest strategies...")
    results = run_backtesting_pipeline(
        pipeline_results=pipeline_results,
        defensive_prices=defensive_prices,
        test_start=args.test_start,
        test_end=args.test_end,
        strategy_configs=strategy_configs,
        high_risk_state=high_risk_state,
        transaction_cost_bps=args.transaction_cost_bps,
        execution_delay_days=args.execution_delay_days,
        static_risky_weight=args.static_risky_weight,
        initial_wealth=args.initial_wealth,
        output_dir=output_dir,
    )
    print_backtest_summary(results)
    return results


if __name__ == "__main__":
    main()
