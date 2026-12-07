# Program 6 — Recurrent Sequence Models

```bash
python program_6_sequence_models/main.py --epochs 3
python program_6_sequence_models/main.py --sentiment --sentiment-epochs 2 --bidirectional
```
The first experiment compares SimpleRNN, LSTM and GRU on a synthetic delayed-recall task. It reports training loss, parameter count, runtime and gradient norm after clipping. Optional IMDb sentiment experiments compare stacked two-layer recurrent networks. Packed sequences ensure padding is excluded from recurrent computation. Compare --bidirectional with the default unidirectional run. Synthetic task scores must be labelled synthetic. Dataset downloads require internet.
