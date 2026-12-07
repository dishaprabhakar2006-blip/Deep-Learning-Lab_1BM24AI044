# Program 5 — NumPy RNN and BPTT

```bash
python program_5_rnn_bptt/main.py
python program_5_rnn_bptt/main.py --mfcc data/spoken_digits_mfcc.npz --epochs 10
```
Implements a tanh RNN and BPTT, then checks gradients against central finite differences and plots hidden-state norms over time. Spoken-digit classification expects prepared MFCC sequences in an NPZ: X shape (examples, time_steps, features), y integer labels. Without that file, the speech experiment is explicitly skipped; no synthetic speech score is presented as a real result.
