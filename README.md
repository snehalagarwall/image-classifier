# Image Classifier – CNN on CIFAR-10

A convolutional neural network that classifies images into 10 categories using the CIFAR-10 dataset.

**Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Architecture

```
Input (3×32×32)
  → ConvBlock(3→64)   [Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout]
  → ConvBlock(64→128)
  → ConvBlock(128→256)
  → Flatten
  → FC(4096→512) → ReLU → Dropout(0.5)
  → FC(512→128)  → ReLU → Dropout(0.3)
  → FC(128→10)
Output: 10-class logits
```

Training uses **OneCycleLR scheduling**, **AdamW optimizer**, **label smoothing**, and **data augmentation** (random crop, horizontal flip, color jitter). Expected accuracy: ~88–91% after 50 epochs.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Train
```bash
python train.py                        # defaults: 50 epochs, batch=128, lr=1e-3
python train.py --epochs 100 --lr 3e-3
```

Checkpoints are saved to `./checkpoints/`. Training history (loss/accuracy) is written to `checkpoints/history.json`.

### Evaluate
```bash
python evaluate.py
```

Prints per-class accuracy and generates:
- `results/confusion_matrix.png`
- `results/training_curves.png`

### Predict
```bash
python predict.py path/to/image.jpg
python predict.py img1.jpg img2.png --top-k 5
```

## Project Structure

```
image-classifier/
├── model.py        # CNN architecture
├── utils.py        # Data loading + transforms
├── train.py        # Training loop
├── evaluate.py     # Metrics + visualizations
├── predict.py      # Inference on new images
├── requirements.txt
├── data/           # CIFAR-10 (auto-downloaded)
├── checkpoints/    # Saved model weights
└── results/        # Evaluation plots
```
