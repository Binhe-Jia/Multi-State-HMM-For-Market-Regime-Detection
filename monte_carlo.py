"""Simulate regime paths and returns from fitted Gaussian HMM parameters.

Planned responsibilities:
- generate hidden-state paths from the transition matrix
- generate conditional Gaussian returns for each state
- compare simulated and historical distributional and persistence features
- support reproducible experiments through explicit random seeds
"""
import numpy as np
import pandas as pd
from pathlib import Path
from pydtmc import MarkovChain, HiddenMarkovModel

from data import (
    load_portfolio_input,
    download_market_data,
    extract_close_prices,
    validate_downloaded_data,
    calculate_log_return,
    extract_market_returns,
    split_time_series,
    fit_return_bins,
    discretize_market_returns,
)

from hmm import (
    create_initial_transition_guess,
    create_initial_emission_guess,
    fit_discrete_hmm,
)


def compile_data(
    portfolio_path: str | Path,
    market_ticker: str,
    interval: str,
    period: str,
    split_date: str,
    possible_symbols: list[str],
) -> dict[str, pd.DataFrame]:
    """
    Similar to run_pipeline from pipeline.py, but simplified. Instead of re-running the
    entire function, only runs the necessary parts.

    This function returns a dictionary containing the training and test data to be used
    for fitting the HMM model.

    This function will not save any outputs, this is to avoid overwriting the
    existing output from pipeline.py
    """
    portfolio_df = load_portfolio_input(portfolio_path)

    historical_data = download_market_data(
        portfolio_df,
        market_ticker,
        interval,
        period,
    )

    close_prices = extract_close_prices(historical_data)

    expected_tickers = [
        market_ticker,
        *portfolio_df["ticker"].tolist(),
    ]

    validate_downloaded_data(
        close_prices,
        expected_tickers,
    )

    log_returns = calculate_log_return(close_prices)

    market_returns = extract_market_returns(
        log_returns,
        market_ticker,
    )

    training_returns, test_returns = split_time_series(
        market_returns,
        split_date,
    )

    bin_edges = fit_return_bins(
        training_returns,
        number_of_symbols=len(possible_symbols),
    )

    training_symbols = discretize_market_returns(
        training_returns,
        bin_edges,
        possible_symbols,
    )

    test_symbols = discretize_market_returns(
        test_returns,
        bin_edges,
        possible_symbols,
    )

    return {
        "train_data": training_symbols,
        "test_data": test_symbols
    }


def sim_hmm(
    model: HiddenMarkovModel,
    initial_state: str,
    steps: int,
    seed: int | None = None
) -> list[tuple[str, str]]:
    """
    Simulate a sequence of hidden states and observed symbols from a fitted HMM model.

    Parameters:
    - model: A fitted HiddenMarkovModel object.
    - initial_state: The initial hidden state to start the simulation from.
    - steps: The number of steps to simulate.
    - seed: An optional random seed for reproducibility.

    Returns:
    - A list of tuples, where each tuple takes the form (hidden_state, observed_symbol).
    """
    states, symbols = model.simulate(steps, initial_state=initial_state, seed=seed)

    return list(zip(states, symbols))


def main() -> None:
    project_root = Path(__file__).resolve().parent

    possible_states = [
        "low_risk",
        "medium_risk",
        "high_risk",
    ]

    possible_symbols = [
        "death",
        "very_negative",
        "negative",
        "neutral",
        "positive",
        "very_positive",
    ]

    training_symbols = compile_data(
        portfolio_path=project_root / "portfolio.csv",
        market_ticker="^GSPTSE",
        interval="1d",
        period="10y",
        split_date="2024-01-01",
        possible_symbols=possible_symbols
    )["train_data"]

    transition_guess = create_initial_transition_guess(
        len(possible_states)
    )

    emission_guess = create_initial_emission_guess(
        possible_symbols,
        number_of_states=len(possible_states),
    )

    model = fit_discrete_hmm(
        training_symbols,
        possible_states,
        possible_symbols,
        transition_guess,
        emission_guess,
    )

    results = sim_hmm(
        model=model,
        initial_state="medium_risk",
        steps=100,
        seed=348
    )

    print("")
    print("Simulated HMM Results:", results)
    print("Completed")

if __name__ == "__main__":
    main()