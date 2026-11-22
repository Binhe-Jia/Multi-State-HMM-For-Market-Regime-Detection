# Canadian Market Regime Detection with Hidden Markov Models

This repository supports the APM348 final project on detecting market regimes in daily S&P/TSX Composite returns with a discrete Hidden Markov Model (HMM). It uses a flat Python-file layout so every collaborator can run the same commands from the project root without editing machine-specific paths.

## Repository layout

- `data.py`: downloads prices, calculates returns, fits return bins, discretizes observations, and saves processed data.
- `hmm.py`: initializes, fits, decodes, validates, saves, and visualizes the discrete HMM.
- `pipeline.py`: runs the complete data and HMM workflow.
- `model_selection.py`: compares candidate hidden-state counts using training-period information criteria and stability diagnostics.
- `config.py`: shared model-selection settings.
- `portfolio.csv`: risky-portfolio tickers and weights.
- `test_*.py`: automated tests.
- `notebook/Notebook.ipynb`: presentation and interpretation of the implemented workflow.
- `data/raw/` and `data/processed/`: generated or saved datasets.
- `outputs/`: generated tables and figures.
- `docs/`: project records and implementation notes.

## Setup

From the project root, create or activate a Python environment and install the dependencies:

```shell
python -m pip install -r requirements.txt
```

## Run

All commands below must be run from the project root—the folder containing `pipeline.py` and `portfolio.csv`.

```shell
python pipeline.py
python model_selection.py
```

Run the complete test suite with:

```shell
python -m pytest
```

Or run individual test files with:

```shell
python -m pytest test_data.py
python -m pytest test_hmm.py
python -m pytest test_pipeline.py
```

The code constructs paths from each script's own location, so collaborators do not need to insert their usernames or local absolute paths.
