# Program 4 — Multi-kernel Text CNN

```bash
python program_4_text_cnn/main.py --epochs 2
python program_4_text_cnn/main.py --epochs 2 --no-extension
```
Loads AG News using Hugging Face Datasets. The baseline mean-pools token embeddings. The CNN has parallel 1D convolutions of kernel widths 2, 3, 4 and 5. The student extension is gated convolutional feature fusion. The two commands provide a gated-versus-ungated ablation. Accuracy, parameter count and training time are reported. A typo-corrupted test evaluation remains a separate experiment; clean accuracy is not a typo-robustness result.
