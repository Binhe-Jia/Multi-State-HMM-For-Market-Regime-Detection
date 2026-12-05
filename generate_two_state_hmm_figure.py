"""Generate a clear presentation diagram for the fitted two-state HMM."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


OUTPUT_DIRECTORY = Path("outputs/figures/presentation")

LOW_COLOR = "#2D6A4F"
LOW_FILL = "#D8F3DC"
HIGH_COLOR = "#B23A48"
HIGH_FILL = "#FADBD8"
NAVY = "#1E3765"
TEXT = "#102A43"
MUTED = "#5B6573"


def add_arrow(
    axis,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    connection_style: str = "arc3,rad=0",
    line_width: float = 2.2,
    mutation_scale: float = 18,
    alpha: float = 1.0,
    zorder: int = 2,
) -> None:
    """Add a directed arrow to the diagram."""
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=line_width,
            color=color,
            connectionstyle=connection_style,
            alpha=alpha,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def add_state_node(
    axis,
    position: tuple[float, float],
    label: str,
    edge_color: str,
    fill_color: str,
) -> None:
    """Draw one hidden-state node."""
    axis.add_patch(
        Circle(
            position,
            0.92,
            facecolor=fill_color,
            edgecolor=edge_color,
            linewidth=3,
            zorder=5,
        )
    )
    axis.text(
        *position,
        label,
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=edge_color,
        zorder=6,
    )


def add_emission_box(
    axis,
    center: tuple[float, float],
    symbol: str,
    probability: float,
    edge_color: str,
    fill_color: str,
) -> None:
    """Draw one observation category with its emission probability."""
    width = 1.03
    height = 0.92
    left = center[0] - width / 2
    bottom = center[1] - height / 2

    axis.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fill_color,
            edgecolor=edge_color,
            linewidth=2,
            zorder=4,
        )
    )
    axis.text(
        center[0],
        center[1] + 0.17,
        symbol,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=edge_color,
        zorder=5,
    )
    axis.text(
        center[0],
        center[1] - 0.20,
        f"{probability:.3f}",
        ha="center",
        va="center",
        fontsize=12,
        color=TEXT,
        zorder=5,
    )


def generate_figure() -> tuple[Path, Path]:
    """Create and save PNG and vector-PDF versions of the model diagram."""
    transition_matrix = [
        [0.96, 0.04],
        [0.04, 0.96],
    ]
    emission_matrix = [
        [0.096, 0.254, 0.292, 0.258, 0.100],
        [0.307, 0.145, 0.106, 0.140, 0.302],
    ]
    symbols = ["VN", "N", "Neutral", "P", "VP"]

    figure, axis = plt.subplots(figsize=(14, 7.5), facecolor="white")
    figure.subplots_adjust(left=0.035, right=0.965, top=0.90, bottom=0.10)

    axis.set_xlim(0, 14)
    axis.set_ylim(0.35, 7.85)
    axis.set_aspect("equal")
    axis.axis("off")

    figure.suptitle(
        "Fitted Two-State Hidden Markov Model",
        fontsize=24,
        fontweight="bold",
        color=TEXT,
        y=0.965,
    )

    low_state = (3.2, 6.45)
    high_state = (10.8, 6.45)

    axis.text(
        7.0,
        7.70,
        r"Hidden states and transition probabilities: $P(X_{t+1}\mid X_t)$",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
    )

    add_state_node(axis, low_state, "Low-risk\nregime", LOW_COLOR, LOW_FILL)
    add_state_node(axis, high_state, "High-risk\nregime", HIGH_COLOR, HIGH_FILL)

    # Cross-state transitions use separate routes to show direction clearly.
    add_arrow(
        axis,
        (4.08, 6.75),
        (9.92, 6.75),
        color=NAVY,
        connection_style="arc3,rad=-0.13",
    )
    add_arrow(
        axis,
        (9.92, 6.15),
        (4.08, 6.15),
        color=NAVY,
        connection_style="arc3,rad=-0.13",
    )
    axis.text(
        7.0,
        7.15,
        f"{transition_matrix[0][1]:.2f}",
        ha="center",
        fontsize=13,
        color=TEXT,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        zorder=7,
    )
    axis.text(
        7.0,
        5.67,
        f"{transition_matrix[1][0]:.2f}",
        ha="center",
        fontsize=13,
        color=TEXT,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        zorder=7,
    )

    # Self-transitions.
    add_arrow(
        axis,
        (2.42, 6.95),
        (2.42, 5.95),
        color=LOW_COLOR,
        connection_style="arc3,rad=1.35",
    )
    add_arrow(
        axis,
        (11.58, 6.95),
        (11.58, 5.95),
        color=HIGH_COLOR,
        connection_style="arc3,rad=-1.35",
    )
    axis.text(
        1.48,
        6.43,
        f"{transition_matrix[0][0]:.2f}",
        ha="center",
        fontsize=13,
        fontweight="bold",
        color=LOW_COLOR,
    )
    axis.text(
        12.52,
        6.43,
        f"{transition_matrix[1][1]:.2f}",
        ha="center",
        fontsize=13,
        fontweight="bold",
        color=HIGH_COLOR,
    )

    axis.text(
        7.0,
        4.65,
        r"Observable return categories and emission probabilities: $P(O_t\mid X_t)$",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        bbox=dict(facecolor="white", edgecolor="none", pad=4),
        zorder=7,
    )

    low_x_positions = [0.8, 2.0, 3.2, 4.4, 5.6]
    high_x_positions = [8.4, 9.6, 10.8, 12.0, 13.2]
    emission_y = 2.25

    axis.text(
        3.2,
        3.78,
        "Emissions from the low-risk regime",
        ha="center",
        fontsize=13.5,
        fontweight="bold",
        color=LOW_COLOR,
        bbox=dict(facecolor="white", edgecolor="none", pad=2.5),
        zorder=7,
    )
    axis.text(
        10.8,
        3.78,
        "Emissions from the high-risk regime",
        ha="center",
        fontsize=13.5,
        fontweight="bold",
        color=HIGH_COLOR,
        bbox=dict(facecolor="white", edgecolor="none", pad=2.5),
        zorder=7,
    )

    for x_position, symbol, probability in zip(
        low_x_positions,
        symbols,
        emission_matrix[0],
    ):
        add_arrow(
            axis,
            (low_state[0], low_state[1] - 0.92),
            (x_position, emission_y + 0.50),
            color=LOW_COLOR,
            line_width=1.5,
            mutation_scale=13,
            alpha=0.55,
            zorder=1,
        )
        add_emission_box(
            axis,
            (x_position, emission_y),
            symbol,
            probability,
            LOW_COLOR,
            LOW_FILL,
        )

    for x_position, symbol, probability in zip(
        high_x_positions,
        symbols,
        emission_matrix[1],
    ):
        add_arrow(
            axis,
            (high_state[0], high_state[1] - 0.92),
            (x_position, emission_y + 0.50),
            color=HIGH_COLOR,
            line_width=1.5,
            mutation_scale=13,
            alpha=0.55,
            zorder=1,
        )
        add_emission_box(
            axis,
            (x_position, emission_y),
            symbol,
            probability,
            HIGH_COLOR,
            HIGH_FILL,
        )

    axis.text(
        7.0,
        1.13,
        "VN = very negative    N = negative    P = positive    VP = very positive",
        ha="center",
        fontsize=11.5,
        color=MUTED,
    )
    axis.text(
        7.0,
        0.63,
        "Observation categories are repeated for readability. Probabilities are rounded to three decimals.",
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIRECTORY / "two_state_hmm_model.png"
    pdf_path = OUTPUT_DIRECTORY / "two_state_hmm_model.pdf"

    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, facecolor="white")
    plt.close(figure)

    return png_path, pdf_path


if __name__ == "__main__":
    png_output, pdf_output = generate_figure()
    print(f"Saved PNG: {png_output.resolve()}")
    print(f"Saved PDF: {pdf_output.resolve()}")
