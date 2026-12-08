# Program 5 — NumPy RNN, BPTT and Spoken-Digit Classification

## Run

From the repository root:

```bash
pip install -r requirements.txt
python program_5_rnn_bptt/main.py --prepare-fsdd --epochs 10
```

The program:
1. Implements a vanilla tanh RNN and checks BPTT gradients against central finite differences.
2. Saves the hidden-state norm plot to `program_5_rnn_bptt/hidden_state.png`.
3. Downloads the Free Spoken Digit Dataset (FSDD) v1.0.10, extracts 20 MFCC coefficients per audio frame, and pads/truncates sequences to 100 frames while preserving each sequence's true length; the GRU uses packed sequences so padding is excluded from its final hidden state.
4. Trains a GRU classifier for digits 0–9 and reports training loss and test accuracy.

FSDD's official split is used: recordings numbered 0–4 for each speaker are test data, and 5–49 are training data. The downloaded audio and generated NPZ file are kept under `data/` and should not be committed to GitHub.

Dataset: [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), an open dataset of English spoken digits. The archive is pinned to release v1.0.10 for reproducibility. Install `librosa` (included in `requirements.txt`) for MFCC extraction.

You can also pass your own prepared NPZ using `--mfcc`. It may contain either `X_train`, `y_train`, `X_test`, `y_test`, or legacy `X` and `y` arrays. Feature arrays must have shape (examples, time_steps, features).
