"""Validate a fitted HMM using the teammate-owned Monte Carlo simulator.

This module deliberately treats ``monte_carlo.py`` as a read-only dependency.
It imports only ``sim_hmm`` and adds diagnostics around the simulated state and
symbol paths. No simulation logic is copied into or written back to the
teammate-owned module.

The current simulator produces categorical hidden states and observation
symbols. It does not produce numerical risky or defensive returns. Therefore,
the tests in this file evaluate whether simulated paths reproduce the fitted
HMM's transition, emission, persistence, and long-run frequency properties.
They do not claim to be simulated portfolio backtests.

Edit the constants in the VS CODE RUN SETTINGS section and click the VS Code
Run button. ``main`` fits the standard project model, runs the diagnostics, and
saves timestamped CSV and JSON outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydtmc import HiddenMarkovModel

from config import (
    CANDIDATE_MODELS,
    INTERVAL,
    MARKET_TICKER,
    PERIOD,
    POSSIBLE_SYMBOLS,
    RANDOM_SEED,
    SPLIT_DATE,
)
from monte_carlo import sim_hmm
from pipeline import run_pipeline


@dataclass(frozen=True)
class MonteCarloTestConfig:
    """Settings required to reproduce one simulation diagnostic run.

    PyDTMC interprets ``steps`` as the number of transitions after the initial
    state. The teammate's ``sim_hmm`` consequently returns ``steps + 1``
    state-symbol pairs per path. The name ``transitions_per_path`` makes that
    convention explicit without changing the simulator.
    """

    number_of_paths: int = 200
    transitions_per_path: int = 1000
    random_seed: int = RANDOM_SEED
    initial_state: str | None = None
    standard_error_limit: float = 4.0


# ---------------------------------------------------------------------------
# VS CODE RUN SETTINGS
# ---------------------------------------------------------------------------
DEFAULT_PORTFOLIO_PATH = "portfolio.csv"
DEFAULT_NUMBER_OF_STATES = 2
DEFAULT_TEST_CONFIG = MonteCarloTestConfig()
DEFAULT_OUTPUT_DIR = "outputs/tables/monte_carlo_testing"


def validate_test_config(
    model: HiddenMarkovModel,
    config: MonteCarloTestConfig,
) -> str:
    """Validate the diagnostic settings and return the initial state label."""
    states = list(model.states)
    if config.number_of_paths <= 0:
        raise ValueError("number_of_paths must be positive.")
    if config.transitions_per_path <= 0:
        raise ValueError("transitions_per_path must be positive.")
    if config.standard_error_limit <= 0.0:
        raise ValueError("standard_error_limit must be positive.")

    initial_state = config.initial_state or states[0]
    if initial_state not in states:
        raise ValueError(f"Unknown initial state: {initial_state}")
    return initial_state


def calculate_stationary_distribution(
    transition_matrix: np.ndarray,
) -> np.ndarray:
    """Calculate the normalized left eigenvector associated with eigenvalue 1."""
    matrix = np.asarray(transition_matrix, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(matrix.T)
    index = int(np.argmin(np.abs(eigenvalues - 1.0)))
    stationary = np.real(eigenvectors[:, index])
    if stationary.sum() < 0.0:
        stationary = -stationary
    stationary = np.maximum(stationary, 0.0)
    if not np.isfinite(stationary).all() or stationary.sum() <= 0.0:
        raise ValueError("Could not calculate a stationary distribution.")
    return stationary / stationary.sum()


def _run_lengths(states: list[str]) -> list[tuple[str, int]]:
    """Return consecutive regime labels and their realized durations."""
    if not states:
        return []
    durations: list[tuple[str, int]] = []
    current_state = states[0]
    current_length = 1
    for state in states[1:]:
        if state == current_state:
            current_length += 1
        else:
            durations.append((current_state, current_length))
            current_state = state
            current_length = 1
    durations.append((current_state, current_length))
    return durations


def _probability_diagnostics(
    counts: np.ndarray,
    fitted_probabilities: np.ndarray,
    row_names: list[str],
    column_names: list[str],
    probability_name: str,
    standard_error_limit: float,
) -> pd.DataFrame:
    """Compare fitted row probabilities with empirical simulation frequencies."""
    rows = []
    for row_index, row_name in enumerate(row_names):
        row_count = int(counts[row_index].sum())
        for column_index, column_name in enumerate(column_names):
            fitted = float(fitted_probabilities[row_index, column_index])
            empirical = (
                float(counts[row_index, column_index] / row_count)
                if row_count > 0
                else np.nan
            )
            standard_error = (
                float(np.sqrt(fitted * (1.0 - fitted) / row_count))
                if row_count > 0
                else np.nan
            )
            absolute_difference = abs(empirical - fitted)
            if standard_error > 0.0:
                standardized_difference = absolute_difference / standard_error
            elif absolute_difference == 0.0:
                standardized_difference = 0.0
            else:
                standardized_difference = np.inf
            rows.append(
                {
                    "row": row_name,
                    "column": column_name,
                    "fitted_probability": fitted,
                    "empirical_probability": empirical,
                    "absolute_difference": absolute_difference,
                    "standard_error": standard_error,
                    "standardized_difference": standardized_difference,
                    "number_of_trials": row_count,
                    "within_standard_error_limit": bool(
                        standardized_difference <= standard_error_limit
                    ),
                    "probability_type": probability_name,
                }
            )
    return pd.DataFrame(rows)


def run_monte_carlo_diagnostics(
    model: HiddenMarkovModel,
    config: MonteCarloTestConfig,
) -> dict:
    """Simulate many paths and compare their behavior with the fitted HMM.

    True simulated states are used only for model-mechanics diagnostics. No
    allocation or performance rule receives those states.
    """
    initial_state = validate_test_config(model, config)
    state_names = list(model.states)
    symbol_names = list(model.symbols)
    transition_matrix = np.asarray(model.p, dtype=float)
    emission_matrix = np.asarray(model.e, dtype=float)
    state_lookup = {state: index for index, state in enumerate(state_names)}
    symbol_lookup = {
        symbol: index for index, symbol in enumerate(symbol_names)
    }

    transition_counts = np.zeros(
        (len(state_names), len(state_names)),
        dtype=np.int64,
    )
    emission_counts = np.zeros(
        (len(state_names), len(symbol_names)),
        dtype=np.int64,
    )
    state_counts = np.zeros(len(state_names), dtype=np.int64)
    symbol_counts = np.zeros(len(symbol_names), dtype=np.int64)
    durations: dict[str, list[int]] = {state: [] for state in state_names}
    path_rows = []

    seed_sequence = np.random.SeedSequence(config.random_seed)
    child_sequences = seed_sequence.spawn(config.number_of_paths)
    path_seeds = [
        int(sequence.generate_state(1, dtype=np.uint32)[0])
        for sequence in child_sequences
    ]

    reproducibility_sample = sim_hmm(
        model,
        initial_state,
        min(config.transitions_per_path, 100),
        path_seeds[0],
    )
    reproducibility_passed = reproducibility_sample == sim_hmm(
        model,
        initial_state,
        min(config.transitions_per_path, 100),
        path_seeds[0],
    )

    expected_path_length = config.transitions_per_path + 1
    for path_number, path_seed in enumerate(path_seeds):
        simulated = sim_hmm(
            model=model,
            initial_state=initial_state,
            steps=config.transitions_per_path,
            seed=path_seed,
        )
        if len(simulated) != expected_path_length:
            raise ValueError(
                "Unexpected simulator path length: "
                f"expected {expected_path_length}, received {len(simulated)}."
            )

        states = [state for state, _ in simulated]
        symbols = [symbol for _, symbol in simulated]
        unknown_states = set(states) - set(state_names)
        unknown_symbols = set(symbols) - set(symbol_names)
        if unknown_states or unknown_symbols:
            raise ValueError(
                "Simulator returned unknown labels: "
                f"states={unknown_states}, symbols={unknown_symbols}."
            )

        for state, symbol in simulated:
            state_index = state_lookup[state]
            symbol_index = symbol_lookup[symbol]
            state_counts[state_index] += 1
            symbol_counts[symbol_index] += 1
            emission_counts[state_index, symbol_index] += 1

        for previous_state, next_state in zip(states[:-1], states[1:]):
            transition_counts[
                state_lookup[previous_state],
                state_lookup[next_state],
            ] += 1

        path_durations = _run_lengths(states)
        for state, duration in path_durations:
            durations[state].append(duration)

        row = {
            "path_number": path_number,
            "seed": path_seed,
            "number_of_observations": len(simulated),
            "number_of_regimes": len(path_durations),
        }
        for state in state_names:
            row[f"frequency_{state}"] = states.count(state) / len(states)
        path_rows.append(row)

    transition_diagnostics = _probability_diagnostics(
        transition_counts,
        transition_matrix,
        state_names,
        state_names,
        "transition",
        config.standard_error_limit,
    )
    emission_diagnostics = _probability_diagnostics(
        emission_counts,
        emission_matrix,
        state_names,
        symbol_names,
        "emission",
        config.standard_error_limit,
    )

    stationary = calculate_stationary_distribution(transition_matrix)
    total_states = int(state_counts.sum())
    state_diagnostics = pd.DataFrame(
        {
            "state": state_names,
            "stationary_probability": stationary,
            "empirical_probability": state_counts / total_states,
            "absolute_difference": np.abs(
                state_counts / total_states - stationary
            ),
            "number_of_observations": state_counts,
        }
    )

    total_symbols = int(symbol_counts.sum())
    theoretical_symbol_probabilities = stationary @ emission_matrix
    symbol_diagnostics = pd.DataFrame(
        {
            "symbol": symbol_names,
            "stationary_probability": theoretical_symbol_probabilities,
            "empirical_probability": symbol_counts / total_symbols,
            "absolute_difference": np.abs(
                symbol_counts / total_symbols
                - theoretical_symbol_probabilities
            ),
            "number_of_observations": symbol_counts,
        }
    )

    duration_rows = []
    for state_index, state in enumerate(state_names):
        state_durations = np.asarray(durations[state], dtype=float)
        fitted_stay_probability = transition_matrix[state_index, state_index]
        theoretical_duration = (
            1.0 / (1.0 - fitted_stay_probability)
            if fitted_stay_probability < 1.0
            else np.inf
        )
        empirical_duration = (
            float(state_durations.mean())
            if len(state_durations) > 0
            else np.nan
        )
        duration_rows.append(
            {
                "state": state,
                "fitted_stay_probability": fitted_stay_probability,
                "theoretical_expected_duration": theoretical_duration,
                "empirical_mean_duration": empirical_duration,
                "absolute_difference": abs(
                    empirical_duration - theoretical_duration
                ),
                "median_duration": (
                    float(np.median(state_durations))
                    if len(state_durations) > 0
                    else np.nan
                ),
                "number_of_regimes": int(len(state_durations)),
            }
        )
    duration_diagnostics = pd.DataFrame(duration_rows)

    transition_passed = bool(
        transition_diagnostics["within_standard_error_limit"].all()
    )
    emission_passed = bool(
        emission_diagnostics["within_standard_error_limit"].all()
    )
    summary = {
        **asdict(config),
        "initial_state_used": initial_state,
        "observations_per_path": expected_path_length,
        "total_simulated_observations": int(state_counts.sum()),
        "reproducibility_passed": reproducibility_passed,
        "transition_frequency_test_passed": transition_passed,
        "emission_frequency_test_passed": emission_passed,
        "all_core_tests_passed": bool(
            reproducibility_passed and transition_passed and emission_passed
        ),
        "maximum_transition_difference": float(
            transition_diagnostics["absolute_difference"].max()
        ),
        "maximum_emission_difference": float(
            emission_diagnostics["absolute_difference"].max()
        ),
        "maximum_state_frequency_difference": float(
            state_diagnostics["absolute_difference"].max()
        ),
        "maximum_symbol_frequency_difference": float(
            symbol_diagnostics["absolute_difference"].max()
        ),
    }
    return {
        "summary": summary,
        "path_summary": pd.DataFrame(path_rows),
        "transition_diagnostics": transition_diagnostics,
        "emission_diagnostics": emission_diagnostics,
        "state_diagnostics": state_diagnostics,
        "symbol_diagnostics": symbol_diagnostics,
        "duration_diagnostics": duration_diagnostics,
        "transition_counts": pd.DataFrame(
            transition_counts,
            index=state_names,
            columns=state_names,
        ),
        "emission_counts": pd.DataFrame(
            emission_counts,
            index=state_names,
            columns=symbol_names,
        ),
    }


def save_monte_carlo_diagnostics(
    results: dict,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save simulation diagnostics without modifying Monte Carlo source code."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_names = [
        "path_summary",
        "transition_diagnostics",
        "emission_diagnostics",
        "state_diagnostics",
        "symbol_diagnostics",
        "duration_diagnostics",
        "transition_counts",
        "emission_counts",
    ]
    paths: dict[str, Path] = {}
    for table_name in table_names:
        path = output_dir / f"{table_name}.csv"
        index_label = (
            "state"
            if table_name in {"transition_counts", "emission_counts"}
            else None
        )
        results[table_name].to_csv(
            path,
            index=index_label is not None,
            index_label=index_label,
        )
        paths[table_name] = path

    summary_path = output_dir / "monte_carlo_test_summary.json"
    summary_path.write_text(
        json.dumps(results["summary"], indent=4, default=str),
        encoding="utf-8",
    )
    paths["summary"] = summary_path
    return paths


def print_monte_carlo_summary(results: dict) -> None:
    """Print the main diagnostic decisions and fitted-versus-simulated tables."""
    summary = results["summary"]
    print("\nMonte Carlo HMM diagnostics completed.")
    print(
        "Paths and observations:",
        summary["number_of_paths"],
        "x",
        summary["observations_per_path"],
    )
    print("Reproducibility passed:", summary["reproducibility_passed"])
    print(
        "Transition frequencies passed:",
        summary["transition_frequency_test_passed"],
    )
    print(
        "Emission frequencies passed:",
        summary["emission_frequency_test_passed"],
    )
    print("All core tests passed:", summary["all_core_tests_passed"])

    print("\nState-frequency diagnostics:")
    print(results["state_diagnostics"].to_string(index=False))
    print("\nRegime-duration diagnostics:")
    print(results["duration_diagnostics"].to_string(index=False))

    saved_paths = results.get("saved_paths")
    if saved_paths:
        print("\nSaved outputs:")
        for name, path in saved_paths.items():
            print(f"  {name}: {path}")


def main() -> dict:
    """Fit the standard HMM and run Monte Carlo model diagnostics."""
    project_root = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output_dir = project_root / DEFAULT_OUTPUT_DIR / timestamp
    number_of_states = DEFAULT_NUMBER_OF_STATES

    print("Fitting the HMM used by the Monte Carlo diagnostics...")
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

    print("Simulating paths with monte_carlo.sim_hmm...")
    results = run_monte_carlo_diagnostics(
        model=pipeline_results["model"],
        config=DEFAULT_TEST_CONFIG,
    )
    results["summary"].update(
        {
            "portfolio_path": str(project_root / DEFAULT_PORTFOLIO_PATH),
            "market_ticker": MARKET_TICKER,
            "period": PERIOD,
            "split_date": SPLIT_DATE,
            "number_of_states": number_of_states,
            "state_names": CANDIDATE_MODELS[number_of_states],
            "symbol_names": POSSIBLE_SYMBOLS,
        }
    )
    results["saved_paths"] = save_monte_carlo_diagnostics(
        results,
        output_dir,
    )
    results["output_dir"] = output_dir
    print_monte_carlo_summary(results)
    return results


if __name__ == "__main__":
    main()
