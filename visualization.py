from pathlib import Path

import matplotlib

# Prevent matplotlib from opening a GUI window.
# This is useful when running the script from the terminal.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pydtmc import HiddenMarkovModel, MarkovChain, plot_graph


def save_model_visualization(
    model: MarkovChain | HiddenMarkovModel,
    output_path: str | Path,
    title: str,
    dpi: int = 250,
) -> Path:
    """
    Generate and save PyDTMC's graph visualization.

    Parameters
    ----------
    model:
        A PyDTMC MarkovChain or HiddenMarkovModel.

    output_path:
        Location of the output PNG file.

    title:
        Title displayed above the graph.

    dpi:
        Resolution of the saved image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, _ = plot_graph(
        model,
        nodes_color=True,
        nodes_shape=True,
        edges_label=True,
        force_standard=True,
        dpi=dpi,
    )

    figure.set_size_inches(14, 8)
    figure.suptitle(title, fontsize=20, fontweight="bold")

    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    return output_path


def main() -> None:
    output_directory = Path("outputs/figures/presentation")

    # ---------------------------------------------------------
    # 1. Ordinary Markov chain
    # ---------------------------------------------------------

    transition_matrix = np.array(
        [
            [0.95, 0.03, 0.02],
            [0.10, 0.85, 0.05],
            [0.3, 0.3, 0.4]
        ],
        dtype=float,
    )

    #hidden_states = [
    #    "low_risk",
    #    "high_risk",
    #]
    states = [
        "1",
        "2",
        "3"
    ]

    markov_chain = MarkovChain(
        transition_matrix,
        states=states,
    )

    markov_chain_path = save_model_visualization(
        model=markov_chain,
        output_path=output_directory / "markov_chain.png",
        title="Example Markov Chain",
    )

    # ---------------------------------------------------------
    # 2. Hidden Markov model
    # ---------------------------------------------------------

    observation_symbols = [
        "very_negative",
        "negative",
        "neutral",
        "positive",
        "very_positive",
    ]

    # Each row gives:
    #
    # P(observation symbol | hidden state)
    #
    # Rows correspond to hidden_states.
    # Columns correspond to observation_symbols.
    emission_matrix = np.array(
        [
            [0.10, 0.15, 0.30, 0.30, 0.15],
            [0.35, 0.25, 0.15, 0.10, 0.15],
        ],
        dtype=float,
    )

    hidden_markov_model = HiddenMarkovModel(
        transition_matrix,
        emission_matrix,
        states=states,
        symbols=observation_symbols,
    )

    #hmm_path = save_model_visualization(
    #    model=hidden_markov_model,
    #    output_path=output_directory / "hidden_markov_model.png",
    #    title="Example Hidden Markov Model",
    #)

    print(f"Saved Markov-chain graph to: {markov_chain_path}")
    #print(f"Saved HMM graph to: {hmm_path}")


if __name__ == "__main__":
    main()