# Deep Learning Lab — Self-Learning Programs

This repository contains the six self-learning programs for the Deep Learning Lab.

## Repository structure

| Program | Topic | Folder |
|---|---|---|
| 1 | Gradient descent, optimizers, regularization and MLPs | `program_1_optimization_mlp/` |
| 2 | NumPy convolution/pooling and a CIFAR-10 CNN | `program_2_cnn_fundamentals/` |
| 3 | Residual CNNs, transfer learning, feature maps and Grad-CAM | `program_3_residual_transfer_learning/` |
| 4 | Multi-kernel 1D CNN for AG News | `program_4_text_cnn/` |
| 5 | NumPy RNN, BPTT and spoken-digit MFCC classification | `program_5_rnn_bptt/` |
| 6 | RNN/LSTM/GRU memory task and sentiment models | `program_6_sequence_models/` |

Each program will include:
- A runnable Python implementation.
- A short explanation of the method and important design choices.
- Instructions for datasets and execution.
- An `outputs/` folder for genuine logs, plots and screenshots.

## Setup

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Running a program

Run the relevant script from the repository root. Exact commands and dataset notes will be documented in each program's README.

## Evidence and academic integrity

Only add output screenshots, metrics and plots after the corresponding code has actually been executed. Do not label placeholder, synthetic, or unverified results as real dataset results. Where a dataset is unavailable, the program documentation will clearly state what is needed to complete that experiment.

## Execution environment

The GitHub Actions workflow performs lightweight syntax checks. Deep-learning training may require additional time, memory, downloads or a GPU and should be run in an appropriate Python environment.