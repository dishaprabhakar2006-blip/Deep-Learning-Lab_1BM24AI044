# Program 2 — CNN Fundamentals

This program implements 2-D convolution and max pooling directly with NumPy, showing how stride and zero-padding change output dimensions. It then trains a small CNN on CIFAR-10 and checks public Hugging Face Hub access with huggingface_hub.

\`\`\`bash
python program_2_cnn_fundamentals/main.py --epochs 2 --limit 10000
\`\`\`
Use --limit 0 for all training examples. The script downloads CIFAR-10 into the ignored data folder. For model-card exploration, inspect the model card on a chosen Hugging Face Hub model page; do not claim a model card was created unless you publish one.
