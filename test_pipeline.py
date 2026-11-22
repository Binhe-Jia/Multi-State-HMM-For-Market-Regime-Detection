"""Tests for the end-to-end project pipeline."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pipeline import run_pipeline


def test_run_pipeline_keeps_fitting_limited_to_training_data(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame(
        {
            "ticker": ["RY.TO"],
            "weight": [1.0],
        }
    ).to_csv(portfolio_path, index=False)

    dates = pd.date_range("2023-12-11", periods=16, freq="B")
    market_returns = np.linspace(-0.02, 0.02, 15)
    market_prices = 100.0 * np.exp(
        np.concatenate(([0.0], np.cumsum(market_returns)))
    )
    portfolio_prices = 50.0 * np.exp(
        np.linspace(0.0, 0.03, 16)
    )
    columns = pd.MultiIndex.from_tuples(
        [
            ("Close", "^GSPTSE"),
            ("Close", "RY.TO"),
        ]
    )
    historical_data = pd.DataFrame(
        np.column_stack((market_prices, portfolio_prices)),
        index=dates,
        columns=columns,
    )

    possible_states = ["low_risk", "high_risk"]
    possible_symbols = [
        "very_negative",
        "negative",
        "neutral",
        "positive",
        "very_positive",
    ]
    model = object()

    def decode_result(_model, observations):
        probabilities = pd.DataFrame(
            {
                "low_risk": np.full(len(observations), 0.6),
                "high_risk": np.full(len(observations), 0.4),
            },
            index=observations.index,
        )
        return {
            "log_probability": -1.0,
            "filtered_probabilities": probabilities,
            "posterior_probabilities": probabilities.copy(),
        }

    with (
        patch(
            "pipeline.download_market_data",
            return_value=historical_data,
        ),
        patch(
            "pipeline.fit_discrete_hmm",
            return_value=model,
        ) as mock_fit,
        patch(
            "pipeline.decode_observations",
            side_effect=decode_result,
        ),
        patch(
            "pipeline.save_processed_data",
            return_value={"data": Path("processed.csv")},
        ),
        patch(
            "pipeline.save_hmm_outputs",
            return_value={"model": Path("model.json")},
        ),
        patch(
            "pipeline.save_hmm_visualization",
            return_value=Path("hmm_model.png"),
        ),
    ):
        results = run_pipeline(
            portfolio_path=portfolio_path,
            market_ticker="^GSPTSE",
            interval="1d",
            period="1y",
            split_date=str(dates[13].date()),
            possible_states=possible_states,
            possible_symbols=possible_symbols,
            output_root=tmp_path,
        )

    fitted_symbols = mock_fit.call_args.args[0]
    test_symbols = results["data"]["test_symbols"]

    assert fitted_symbols.index.max() < dates[13]
    assert test_symbols.index.min() >= dates[13]
    assert len(results["decoding"]["test_filtered_probabilities"]) == 3
    assert results["model"] is model
