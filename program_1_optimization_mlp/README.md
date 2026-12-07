# Program 1 — Optimization and MLPs

Dataset: Fashion-MNIST (downloaded by torchvision).

Run from the repository root:
\`\`\`bash
python program_1_optimization_mlp/main.py --epochs 3 --optimizer momentum
python program_1_optimization_mlp/main.py --optimizer adamw --augment --schedule --early-stop --residual
\`\`\`
Compare the optimizers sgd, momentum, adam, and adamw. Batch size 1 approximates stochastic GD; larger batches implement mini-batch GD. The learning-rate scheduler, dropout, L2 weight decay, augmentation, early stopping, and residual MLP are selectable. For a full dataset run use --limit 0. Save terminal output/screenshots in this folder after actually running each comparison.
