"""Tests for HMM fitting, probabilities, and saved outputs."""

import json

import numpy as np
import pandas as pd
from pydtmc import HiddenMarkovModel

from hmm import (
    create_initial_emission_guess,
    save_hmm_outputs,
    save_hmm_visualization,
)


def test_initial_emission_guess_supports_flexible_dimensions():
    symbols = [
        "large_loss",
        "medium_loss",
        "small_loss",
        "neutral",
        "small_gain",
        "medium_gain",
        "large_gain",
    ]

    emission_guess = create_initial_emission_guess(
        symbols,
        number_of_states=3,
    )

    assert emission_guess.shape == (3, 7)
    np.testing.assert_allclose(emission_guess.sum(axis=1), 1.0)
    assert emission_guess[0, 3] > emission_guess[0, 0]
    assert emission_guess[2, 0] > emission_guess[2, 3]
    assert emission_guess[2, -1] > emission_guess[2, 3]


def test_save_hmm_outputs_writes_parameters_and_decoding_results(tmp_path):
    states = ["low_risk", "high_risk"]
    symbols = ["negative", "neutral", "positive"]
    transition_matrix = np.array(
        [
            [0.9, 0.1],
            [0.2, 0.8],
        ]
    )
    emission_matrix = np.array(
        [
            [0.2, 0.6, 0.2],
            [0.4, 0.2, 0.4],
        ]
    )
    model = HiddenMarkovModel(
        transition_matrix,
        emission_matrix,
        states,
        symbols,
    )
    dates = pd.date_range("2024-01-02", periods=2, freq="D")
    filtered_probabilities = pd.DataFrame(
        [[0.7, 0.3], [0.4, 0.6]],
        index=dates,
        columns=states,
    )
    posterior_probabilities = pd.DataFrame(
        [[0.6, 0.4], [0.4, 0.6]],
        index=dates,
        columns=states,
    )
    decoded_results = {
        "log_probability": -4.5,
        "filtered_probabilities": filtered_probabilities,
        "posterior_probabilities": posterior_probabilities,
    }

    output_paths = save_hmm_outputs(
        output_dir=tmp_path,
        model=model,
        decoded_results=decoded_results,
    )

    assert all(path.is_file() for path in output_paths.values())

    saved_transition = pd.read_csv(
        output_paths["transition_matrix"],
        index_col="state",
    )
    saved_emission = pd.read_csv(
        output_paths["emission_matrix"],
        index_col="state",
    )

    np.testing.assert_allclose(saved_transition.sum(axis=1), 1.0)
    np.testing.assert_allclose(saved_emission.sum(axis=1), 1.0)

    with open(
        output_paths["model_summary"],
        "r",
        encoding="utf-8",
    ) as file:
        summary = json.load(file)

    assert summary["states"] == states
    assert summary["symbols"] == symbols
    assert summary["log_probability"] == -4.5


def test_save_hmm_visualization_writes_png(tmp_path):
    model = HiddenMarkovModel(
        np.array(
            [
                [0.9, 0.1],
                [0.2, 0.8],
            ]
        ),
        np.array(
            [
                [0.2, 0.6, 0.2],
                [0.4, 0.2, 0.4],
            ]
        ),
        ["low_risk", "high_risk"],
        ["negative", "neutral", "positive"],
    )

    output_path = save_hmm_visualization(
        model,
        tmp_path / "hmm_model.png",
    )

    assert output_path.is_file()
    assert output_path.suffix == ".png"
    assert output_path.stat().st_size > 0
