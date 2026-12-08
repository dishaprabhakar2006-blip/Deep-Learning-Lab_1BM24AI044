# Deep Learning Lab — Self-Learning Programs

This repository contains six Python implementations for the Deep Learning Lab.

## Programs

| No. | Topic | Folder |
|---|---|---|
| 1 | Gradient descent, optimizers, regularization, plain/residual MLPs on Fashion-MNIST | [program_1_optimization_mlp](program_1_optimization_mlp/) |
| 2 | NumPy convolution and max pooling; CIFAR-10 CNN; Hugging Face Hub check | [program_2_cnn_fundamentals](program_2_cnn_fundamentals/) |
| 3 | Plain/residual CNNs, pretrained MobileNetV3, feature maps and Grad-CAM | [program_3_residual_transfer_learning](program_3_residual_transfer_learning/) |
| 4 | AG News mean-embedding baseline vs multi-kernel 1D CNN with gated extension | [program_4_text_cnn](program_4_text_cnn/) |
| 5 | NumPy RNN, BPTT gradient check, hidden-state plot and prepared-MFCC spoken digits | [program_5_rnn_bptt](program_5_rnn_bptt/) |
| 6 | SimpleRNN/LSTM/GRU memory task and stacked IMDb sentiment models | [program_6_sequence_models](program_6_sequence_models/) |

## Setup

Use Python 3.10 or 3.11:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Run each script from the repository root. Open the README in each program folder for commands and dataset requirements.

## Suggested first runs

```bash
python program_1_optimization_mlp/main.py --epochs 2 --limit 3000
python program_2_cnn_fundamentals/main.py --epochs 1 --limit 2000
python program_3_residual_transfer_learning/main.py --mode compare --epochs 1 --limit 2000
python program_4_text_cnn/main.py --epochs 1 --train-size 3000 --test-size 1000
python program_5_rnn_bptt/main.py --prepare-fsdd --epochs 10
python program_6_sequence_models/main.py --epochs 1 --samples 1000
```

These are reduced-size smoke runs, not final performance comparisons. Use larger subsets/epochs for final experiments where time and hardware permit. CIFAR-10, Fashion-MNIST, AG News, IMDb and pretrained weights may need internet access.

## Execution evidence

Save genuine terminal output, plots and screenshots under each program's `outputs/` folder. Do not add fabricated metrics or screenshots. Program 5's spoken-digit task needs a prepared MFCC NPZ file with arrays `X` shaped (examples, time steps, features) and `y` containing integer labels. The script clearly skips that experiment when the file is absent. Program 4's typo robustness check must be run as a separate corrupted-test evaluation; the clean test score is not a typo-robustness score.

## Automated checks

GitHub Actions runs Python syntax compilation on pushes and pull requests. This check does not execute full training or certify model accuracy. Full training can require substantial runtime, memory, dataset downloads or GPU access.
