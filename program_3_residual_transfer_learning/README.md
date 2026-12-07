# Program 3 — Residual CNNs and Transfer Learning

Run from repository root:
```bash
python program_3_residual_transfer_learning/main.py --mode compare --epochs 2
python program_3_residual_transfer_learning/main.py --mode frozen --epochs 2
python program_3_residual_transfer_learning/main.py --mode finetune --epochs 2
```
The comparison trains a plain CNN and a residual CNN with batch normalization and augmentation. Frozen and fine-tune modes use pretrained MobileNetV3-Small. Grad-CAM is saved as gradcam.png. The pretrained model is resized to 224x224. CIFAR-10 and pretrained weights download automatically; training may take time. Feature maps can be inspected by registering a forward hook on an intermediate convolutional layer.
