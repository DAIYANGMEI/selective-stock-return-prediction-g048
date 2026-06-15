# Selective Stock Return Prediction with PatchTST and LSTM

This repository contains the source code and final report for a coursework project on short-horizon stock return direction prediction around earnings-related events. The project compares standard full-coverage classifiers with selective prediction methods that only issue predictions on samples judged to be more reliable.

The experiments use event-aligned OHLCV windows, PatchTST-style time-series modelling, and an LSTM baseline with attention. The main research question is whether a learned or heuristic selection gate can improve prediction quality on a selected subset while controlling coverage.

## Project Overview

Financial return direction prediction is noisy, especially around event windows where volatility and information flow can change quickly. Instead of forcing a model to predict every sample, this project evaluates selective prediction:

- **B0**: baseline classifier that predicts every test sample.
- **B1**: post-hoc selective prediction using maximum class probability / confidence as a heuristic gate.
- **B2**: learned selective gate, including SELE-style scorer variants, joint training, and staged fine-tuning experiments.

The notebooks focus mainly on PatchTST-based experiments, while `Lstm_full_experiment.py` provides a complete multi-seed LSTM pipeline with feature engineering, calibration, selective gates, matched-coverage evaluation, and CSV result export.

## Repository Structure

```text
.
├── finalReport_G048.pdf
├── README.md
├── requirements.txt
└── G048_source_code/
    ├── B0_BASE_patchTST.ipynb
    ├── B1.ipynb
    ├── B2_essay.ipynb
    ├── B2_essay-joint.ipynb
    ├── B2_essay-Staged-Finetune.ipynb
    └── Lstm_full_experiment.py
```

### File Descriptions

| File | Purpose |
| --- | --- |
| `finalReport_G048.pdf` | Final written report for the coursework project. |
| `G048_source_code/B0_BASE_patchTST.ipynb` | Builds PatchTST samples from raw event and price CSV files, then runs the B0 baseline PatchTST experiment. |
| `G048_source_code/B1.ipynb` | PatchTST B1 selective prediction experiment using a confidence-based post-hoc selection gate. |
| `G048_source_code/B2_essay.ipynb` | PatchTST B2 learned selective prediction experiment. |
| `G048_source_code/B2_essay-joint.ipynb` | Joint-training variant of the PatchTST B2 experiment. |
| `G048_source_code/B2_essay-Staged-Finetune.ipynb` | Staged fine-tuning variant of the PatchTST B2 experiment. |
| `G048_source_code/Lstm_full_experiment.py` | End-to-end LSTM B0/B1/B2 experiment script with multi-seed evaluation and result export. |

## Methods

### Data Representation

The experiments use event-level stock samples. Each sample is associated with:

- a ticker,
- an event date,
- a fixed-length OHLCV history window,
- a raw future return used to define the direction label.

For the LSTM script, each raw OHLCV input is converted into a 20-step feature sequence with engineered features:

- return,
- excess return,
- log volume,
- high-low range,
- rolling 5-day return mean and standard deviation,
- rolling 10-day return mean and standard deviation,
- rolling 20-day log-volume z-score.

The binary direction label is:

```text
y = 1 if raw_return > 0 else 0
```

### Model Families

#### B0: Full-Coverage Baseline

B0 trains a standard classifier and evaluates it on the full test set. It provides the baseline accuracy, macro F1, and MCC for all available test samples.

#### B1: Confidence-Based Selective Prediction

B1 reuses the base classifier and applies a post-hoc confidence gate. The confidence score is derived from calibrated class probabilities. A threshold is chosen on the validation set to target a desired coverage level, then applied to the test set.

#### B2: Learned Selective Gate

B2 trains a separate learned scorer to estimate which samples are likely to be reliable. The LSTM script includes a SELE-style scorer trained on classifier representations and calibrated losses, with additional reliability gate supervision. The notebooks include PatchTST B2 variants, including joint and staged fine-tuning versions.

### Evaluation

The project reports both standard and selective metrics:

- full-test accuracy,
- macro F1,
- Matthews correlation coefficient (MCC),
- realised coverage,
- selected-subset accuracy,
- selected-subset macro F1,
- selected-subset MCC,
- matched-coverage comparison across multiple target coverages.

Matched coverage is important because selective models can appear stronger simply by predicting fewer examples. The experiments therefore compare B1 and B2 at the same target coverage levels.

## Data Setup

The raw data files are not included in this repository. This keeps the repository lightweight and avoids publishing coursework or licensed data accidentally.

Expected data layout:

```text
G048_source_code/
└── data/
    ├── ER_merged_full.csv
    ├── sp500_filtered_by_ER.csv
    └── samples_patchtst.pkl
```

For the LSTM script, place the LSTM sample pickle in the directory where the script is executed:

```text
G048_source_code/
└── samples_LSTM.pkl
```

The LSTM sample pickle is expected to contain:

```python
List[Tuple[ticker, event_dt, X, raw_return]]
```

where `X` has shape `(20, 5)` and stores OHLCV values.

## Environment Setup

Python 3.9+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use GPU acceleration, install the PyTorch build that matches your CUDA version from the official PyTorch instructions.

## Running the Experiments

### PatchTST Notebooks

Open the notebooks from `G048_source_code/` in Jupyter:

```bash
jupyter lab G048_source_code
```

Suggested order:

1. `B0_BASE_patchTST.ipynb`
2. `B1.ipynb`
3. `B2_essay.ipynb`
4. `B2_essay-joint.ipynb`
5. `B2_essay-Staged-Finetune.ipynb`

The B0 notebook also includes sample construction from:

```text
data/ER_merged_full.csv
data/sp500_filtered_by_ER.csv
```

and writes:

```text
data/samples_patchtst.pkl
data/samples_patchtst_debug.csv
```

### LSTM Full Experiment

From the source directory:

```bash
cd G048_source_code
python Lstm_full_experiment.py
```

Default LSTM settings include:

- train split: dates up to `2023-12-31`,
- validation split: `2024-01-01` to `2024-12-31`,
- test split: dates after `2024-12-31`,
- seeds: `7, 21, 42, 66, 123`,
- target coverage: `0.30`,
- matched coverage levels: `0.20, 0.25, 0.30, 0.35, 0.40`.

The script writes result files such as:

```text
results_all_seeds.csv
results_summary.csv
results_matched_coverage.csv
results_sensitivity_lstm_b1.csv
results_sensitivity_lstm_b2.csv
```

Depending on which plotting functions are used, figures such as coverage-performance curves may also be generated.

## Reproducibility Notes

The LSTM experiment sets random seeds for:

- Python `random`,
- NumPy,
- PyTorch CPU,
- PyTorch CUDA.

It also disables CuDNN benchmarking and requests deterministic CuDNN behaviour. Small differences can still occur across PyTorch, CUDA, and hardware versions.

Notebook outputs may depend on cell execution order. For a clean rerun, restart the notebook kernel and run cells from top to bottom.

## Main Dependencies

- NumPy
- pandas
- matplotlib
- scikit-learn
- PyTorch
- Jupyter

See `requirements.txt` for the basic package list.

## Outputs and Interpretation

The key comparison is not only whether B1 or B2 achieves higher accuracy on selected samples, but whether it does so at matched coverage. A useful selective model should:

- maintain a meaningful realised coverage,
- improve selected-subset metrics relative to the full-coverage baseline,
- outperform or match the heuristic B1 gate at the same coverage,
- remain stable across multiple random seeds.

The final report contains the project write-up, experimental context, and analysis.

## Disclaimer

This project is for academic coursework and research experimentation. It is not financial advice and should not be used as a trading system without substantial additional validation, transaction-cost modelling, and risk analysis.
