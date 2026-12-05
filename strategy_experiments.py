"""Compare the illustrative HMM strategies across historical scenarios.

This file is an experiment runner, not a second implementation of the HMM or
backtest. It calls ``pipeline.run_pipeline`` to prepare data and fit the model,
then calls ``backtest_pipeline.run_backtesting_pipeline`` for each requested
evaluation window and portfolio.

Timing convention
-----------------
Every scenario supplies a chronological ``split_date``. The HMM, return bins,
and symbol-level return moments are estimated using observations strictly
before that date. The strategy is then evaluated only inside ``test_start`` and
``test_end``. A stress period therefore remains out of sample as long as its
split date is no later than its test start date.

Direct execution
----------------
Edit the constants in the VS CODE RUN SETTINGS section, save this file, and
click the VS Code Run button. No command-line arguments are required. The
``main`` function saves a consolidated comparison table, individual backtest
outputs, and a failure log under a timestamped run directory.

The strategy exercise is illustrative. It does not replace the project's
primary comparison of two-state and three-state HMM specifications.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import re

import pandas as pd

from backtest_pipeline import (
    download_defensive_prices,
    run_backtesting_pipeline,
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
from strategy import StrategyConfig


@dataclass(frozen=True)
class PortfolioExperiment:
    """Name and CSV path for one risky portfolio specification."""

    name: str
    csv_path: str | Path


@dataclass(frozen=True)
class BacktestScenario:
    """One chronological evaluation window and its data-history setting.

    ``period`` is passed to yfinance, for example ``"10y"`` or ``"max"``.
    ``split_date`` is the first possible out-of-sample date. ``test_start`` and
    ``test_end`` select a smaller inclusive window inside that held-out sample.

    Stress scenarios should normally set ``split_date`` at or immediately
    before the start of the stress window. This prevents the stress observations
    from being used to estimate the HMM that is evaluated on them.
    """

    name: str
    period: str
    split_date: str
    test_start: str | None
    test_end: str | None
    is_stress: bool = False
    description: str = ""


# ---------------------------------------------------------------------------
# VS CODE RUN SETTINGS
# ---------------------------------------------------------------------------
# Both existing CSV files are included to demonstrate portfolio sensitivity.
# Remove either entry when a faster single-portfolio run is preferred.
DEFAULT_PORTFOLIOS = [
    PortfolioExperiment(
        name="concentrated_portfolio",
        csv_path="portfolio.csv",
    ),
    PortfolioExperiment(
        name="expanded_portfolio",
        csv_path="portfolio_test.csv",
    ),
]

# The ordinary 2024 and 2025 windows share the standard 2024 split and reuse
# one fitted model per portfolio. The two stress windows are fitted separately
# using only data available before each stress episode.
DEFAULT_SCENARIOS = [
    BacktestScenario(
        name="complete_standard_holdout",
        period=PERIOD,
        split_date=SPLIT_DATE,
        test_start=None,
        test_end=None,
        description="Complete held-out sample beginning at the project split.",
    ),
    BacktestScenario(
        name="calendar_2024",
        period=PERIOD,
        split_date=SPLIT_DATE,
        test_start="2024-01-01",
        test_end="2024-12-31",
        description="First calendar year of the standard held-out sample.",
    ),
    BacktestScenario(
        name="calendar_2025",
        period=PERIOD,
        split_date=SPLIT_DATE,
        test_start="2025-01-01",
        test_end="2025-12-31",
        description="Second calendar year of the standard held-out sample.",
    ),
    BacktestScenario(
        name="covid_19_stress",
        period="10y",
        split_date="2020-02-19",
        test_start="2020-02-19",
        test_end="2020-06-30",
        is_stress=True,
        description="COVID-19 crash and the initial market recovery.",
    ),
    BacktestScenario(
        name="inflation_rate_hike_stress",
        period="10y",
        split_date="2022-01-01",
        test_start="2022-01-03",
        test_end="2022-12-30",
        is_stress=True,
        description="2022 inflation, rate-hike, and equity drawdown period.",
    ),
]

# XBB.TO is used as a long-history defensive proxy so that the same instrument
# can be evaluated during both recent and COVID-era windows. It is a bond ETF,
# not a literal risk-free asset. Replace it consistently if the report adopts a
# different historical defensive proxy.
DEFAULT_DEFENSIVE_TICKER = "XBB.TO"
DEFAULT_NUMBER_OF_STATES = 2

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
DEFAULT_OUTPUT_DIR = "outputs/strategy_experiments"
DEFAULT_CONTINUE_ON_ERROR = True


def _safe_name(value: str) -> str:
    """Return a filesystem-safe label while preserving readable names."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    safe = safe.strip("._")
    if not safe:
        raise ValueError("Experiment names cannot be empty.")
    return safe


def _resolve_path(path: str | Path, project_root: Path) -> Path:
    """Resolve a user path relative to the directory containing this file."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = project_root / resolved
    return resolved.resolve()


def validate_experiment_settings(
    portfolios: list[PortfolioExperiment],
    scenarios: list[BacktestScenario],
    number_of_states: int,
) -> None:
    """Validate experiment definitions before downloading or fitting data."""
    if not portfolios:
        raise ValueError("At least one portfolio experiment is required.")
    if not scenarios:
        raise ValueError("At least one backtest scenario is required.")
    if number_of_states not in CANDIDATE_MODELS:
        raise ValueError(
            f"No configured state labels for {number_of_states} states."
        )

    portfolio_names = [_safe_name(item.name) for item in portfolios]
    if len(portfolio_names) != len(set(portfolio_names)):
        raise ValueError("Portfolio experiment names must be unique.")

    scenario_names = [_safe_name(item.name) for item in scenarios]
    if len(scenario_names) != len(set(scenario_names)):
        raise ValueError("Backtest scenario names must be unique.")

    for scenario in scenarios:
        if not scenario.period.strip():
            raise ValueError(f"Scenario {scenario.name} has an empty period.")
        split_date = pd.Timestamp(scenario.split_date)
        test_start = (
            split_date
            if scenario.test_start is None
            else pd.Timestamp(scenario.test_start)
        )
        if test_start < split_date:
            raise ValueError(
                f"Scenario {scenario.name} begins before its split date."
            )
        if scenario.test_end is not None:
            test_end = pd.Timestamp(scenario.test_end)
            if test_end < test_start:
                raise ValueError(
                    f"Scenario {scenario.name} ends before it begins."
                )


def build_strategy_configs(high_risk_state: str) -> list[StrategyConfig]:
    """Build the primary rule and two comparison rules from shared settings."""
    shared_settings = {
        "high_risk_state": high_risk_state,
        "threshold": DEFAULT_THRESHOLD,
        "risk_on_weight": DEFAULT_RISK_ON_WEIGHT,
        "risk_off_weight": DEFAULT_RISK_OFF_WEIGHT,
        "target_annual_volatility": DEFAULT_TARGET_VOLATILITY,
        "minimum_rebalance_change": DEFAULT_MINIMUM_REBALANCE_CHANGE,
        "maximum_rebalance_change": DEFAULT_MAXIMUM_REBALANCE_CHANGE,
    }
    return [
        StrategyConfig(
            name="continuous",
            rule="continuous",
            **shared_settings,
        ),
        StrategyConfig(
            name="binary",
            rule="binary",
            **shared_settings,
        ),
        StrategyConfig(
            name="volatility_target",
            rule="volatility_target",
            **shared_settings,
        ),
    ]


def _add_experiment_columns(
    performance_table: pd.DataFrame,
    portfolio: PortfolioExperiment,
    scenario: BacktestScenario,
    settings: dict,
    number_of_states: int,
) -> pd.DataFrame:
    """Attach scenario metadata to one standard backtest performance table."""
    table = performance_table.copy()
    table.insert(0, "portfolio", portfolio.name)
    table.insert(1, "scenario", scenario.name)
    table.insert(2, "is_stress", scenario.is_stress)
    table.insert(3, "number_of_states", number_of_states)
    table.insert(4, "data_period", scenario.period)
    table.insert(5, "split_date", scenario.split_date)
    table.insert(6, "test_start", settings["test_start"])
    table.insert(7, "test_end", settings["test_end"])
    table.insert(8, "description", scenario.description)
    return table


def _save_experiment_summary(
    output_root: Path,
    comparison_table: pd.DataFrame,
    failures: pd.DataFrame,
    portfolios: list[PortfolioExperiment],
    scenarios: list[BacktestScenario],
    number_of_states: int,
    defensive_ticker: str,
) -> dict[str, Path]:
    """Save consolidated results and enough metadata to reproduce the run."""
    output_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "comparison_table": output_root / "strategy_comparison.csv",
        "failures": output_root / "experiment_failures.csv",
        "settings": output_root / "experiment_settings.json",
    }
    comparison_table.to_csv(paths["comparison_table"], index=False)
    failures.to_csv(paths["failures"], index=False)
    settings = {
        "number_of_states": number_of_states,
        "state_names": CANDIDATE_MODELS[number_of_states],
        "possible_symbols": POSSIBLE_SYMBOLS,
        "market_ticker": MARKET_TICKER,
        "interval": INTERVAL,
        "defensive_ticker": defensive_ticker,
        "transaction_cost_bps": DEFAULT_TRANSACTION_COST_BPS,
        "execution_delay_days": DEFAULT_EXECUTION_DELAY_DAYS,
        "static_risky_weight": DEFAULT_STATIC_RISKY_WEIGHT,
        "portfolios": [asdict(item) for item in portfolios],
        "scenarios": [asdict(item) for item in scenarios],
    }
    paths["settings"].write_text(
        json.dumps(settings, indent=4, default=str),
        encoding="utf-8",
    )
    return paths


def run_strategy_experiments(
    portfolios: list[PortfolioExperiment],
    scenarios: list[BacktestScenario],
    project_root: str | Path,
    output_root: str | Path,
    defensive_ticker: str = DEFAULT_DEFENSIVE_TICKER,
    number_of_states: int = DEFAULT_NUMBER_OF_STATES,
    continue_on_error: bool = DEFAULT_CONTINUE_ON_ERROR,
) -> dict:
    """Run every portfolio/scenario combination and consolidate the metrics.

    Fitted pipelines are cached by portfolio, yfinance period, split date, and
    state count. Consequently, several evaluation windows can reuse the same
    causally fitted HMM. Defensive prices are also cached by history period.

    When ``continue_on_error`` is true, a failed scenario is recorded and the
    remaining experiments continue. This is helpful when a ticker lacks enough
    history for an early stress window.
    """
    validate_experiment_settings(portfolios, scenarios, number_of_states)
    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    state_names = CANDIDATE_MODELS[number_of_states]
    high_risk_state = state_names[-1]
    strategy_configs = build_strategy_configs(high_risk_state)

    pipeline_cache: dict[tuple[str, str, str, int], dict] = {}
    defensive_price_cache: dict[tuple[str, str, str], pd.Series] = {}
    performance_tables: list[pd.DataFrame] = []
    failures: list[dict] = []
    completed_runs: dict[str, dict] = {}

    for portfolio in portfolios:
        portfolio_path = _resolve_path(portfolio.csv_path, project_root)
        if not portfolio_path.is_file():
            raise FileNotFoundError(
                f"Portfolio file does not exist: {portfolio_path}"
            )
        portfolio_name = _safe_name(portfolio.name)

        for scenario in scenarios:
            scenario_name = _safe_name(scenario.name)
            run_name = f"{portfolio_name}__{scenario_name}"
            print(f"\nRunning {run_name}...")

            try:
                pipeline_key = (
                    str(portfolio_path),
                    scenario.period,
                    scenario.split_date,
                    number_of_states,
                )
                if pipeline_key not in pipeline_cache:
                    fit_name = _safe_name(
                        f"{scenario.period}_{scenario.split_date}_"
                        f"{number_of_states}_states"
                    )
                    fit_output_root = (
                        output_root
                        / "model_fits"
                        / portfolio_name
                        / fit_name
                    )
                    pipeline_cache[pipeline_key] = run_pipeline(
                        portfolio_path=portfolio_path,
                        market_ticker=MARKET_TICKER,
                        interval=INTERVAL,
                        period=scenario.period,
                        split_date=scenario.split_date,
                        possible_states=state_names,
                        possible_symbols=POSSIBLE_SYMBOLS,
                        output_root=fit_output_root,
                    )
                else:
                    print("Reusing the fitted HMM for this split date.")

                defensive_key = (
                    defensive_ticker,
                    scenario.period,
                    INTERVAL,
                )
                if defensive_key not in defensive_price_cache:
                    defensive_price_cache[defensive_key] = (
                        download_defensive_prices(
                            ticker=defensive_ticker,
                            period=scenario.period,
                            interval=INTERVAL,
                        )
                    )

                backtest_output_dir = (
                    output_root
                    / "backtests"
                    / portfolio_name
                    / scenario_name
                )
                result = run_backtesting_pipeline(
                    pipeline_results=pipeline_cache[pipeline_key],
                    defensive_prices=defensive_price_cache[defensive_key],
                    test_start=scenario.test_start,
                    test_end=scenario.test_end,
                    strategy_configs=strategy_configs,
                    high_risk_state=high_risk_state,
                    transaction_cost_bps=DEFAULT_TRANSACTION_COST_BPS,
                    execution_delay_days=DEFAULT_EXECUTION_DELAY_DAYS,
                    static_risky_weight=DEFAULT_STATIC_RISKY_WEIGHT,
                    initial_wealth=DEFAULT_INITIAL_WEALTH,
                    output_dir=backtest_output_dir,
                )
                performance_tables.append(
                    _add_experiment_columns(
                        result["performance_table"],
                        portfolio,
                        scenario,
                        result["settings"],
                        number_of_states,
                    )
                )
                completed_runs[run_name] = result
                print(
                    "Completed:",
                    result["settings"]["test_start"],
                    "to",
                    result["settings"]["test_end"],
                )
            except Exception as error:
                failure = {
                    "portfolio": portfolio.name,
                    "scenario": scenario.name,
                    "is_stress": scenario.is_stress,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                failures.append(failure)
                print(
                    f"Warning: {run_name} failed with "
                    f"{failure['error_type']}: {failure['error']}"
                )
                if not continue_on_error:
                    raise

    comparison_table = (
        pd.concat(performance_tables, ignore_index=True)
        if performance_tables
        else pd.DataFrame()
    )
    failure_table = pd.DataFrame(
        failures,
        columns=[
            "portfolio",
            "scenario",
            "is_stress",
            "error_type",
            "error",
        ],
    )
    saved_paths = _save_experiment_summary(
        output_root=output_root,
        comparison_table=comparison_table,
        failures=failure_table,
        portfolios=portfolios,
        scenarios=scenarios,
        number_of_states=number_of_states,
        defensive_ticker=defensive_ticker,
    )
    return {
        "comparison_table": comparison_table,
        "failures": failure_table,
        "completed_runs": completed_runs,
        "saved_paths": saved_paths,
        "output_root": output_root,
    }


def print_experiment_summary(results: dict) -> None:
    """Print a compact terminal summary and the consolidated output paths."""
    comparison = results["comparison_table"]
    failures = results["failures"]

    print("\nStrategy experiment run completed.")
    print(f"Completed combinations: {len(results['completed_runs'])}")
    print(f"Failed combinations: {len(failures)}")

    if not comparison.empty:
        summary_columns = [
            "portfolio",
            "scenario",
            "strategy",
            "total_return",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "maximum_drawdown",
        ]
        available_columns = [
            column for column in summary_columns if column in comparison.columns
        ]
        print("\nConsolidated performance comparison:")
        print(comparison[available_columns].to_string(index=False))

    if not failures.empty:
        print("\nFailed experiments:")
        print(failures.to_string(index=False))

    print("\nSaved consolidated outputs:")
    for name, path in results["saved_paths"].items():
        print(f"  {name}: {path}")


def main() -> dict:
    """Run the editable default experiment grid directly from VS Code."""
    project_root = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output_root = project_root / DEFAULT_OUTPUT_DIR / timestamp

    results = run_strategy_experiments(
        portfolios=DEFAULT_PORTFOLIOS,
        scenarios=DEFAULT_SCENARIOS,
        project_root=project_root,
        output_root=output_root,
        defensive_ticker=DEFAULT_DEFENSIVE_TICKER,
        number_of_states=DEFAULT_NUMBER_OF_STATES,
        continue_on_error=DEFAULT_CONTINUE_ON_ERROR,
    )
    print_experiment_summary(results)
    return results


if __name__ == "__main__":
    main()
