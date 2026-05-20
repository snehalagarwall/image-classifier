import argparse
import json
import os

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from model import get_model
from utils import get_loaders, CLASSES


def load_model(checkpoint_path, device):
    model = get_model(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def get_predictions(model, loader, device):
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(labels, preds, save_path):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(xticks=range(10), yticks=range(10),
           xticklabels=CLASSES, yticklabels=CLASSES,
           ylabel="True label", xlabel="Predicted label",
           title="Confusion Matrix (normalized)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    thresh = cm_norm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black",
                    fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {save_path}")


def plot_training_history(history_path, save_path):
    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, h["train_loss"], label="train")
    ax1.plot(epochs, h["val_loss"],   label="val")
    ax1.set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in h["train_acc"]], label="train")
    ax2.plot(epochs, [a * 100 for a in h["val_acc"]],   label="val")
    ax2.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved → {save_path}")


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader = get_loaders(args.data_dir, batch_size=256)
    model = load_model(args.checkpoint, device)

    print("Running inference on validation set...")
    labels, preds = get_predictions(model, val_loader, device)

    overall_acc = (labels == preds).mean()
    print(f"\nOverall accuracy: {overall_acc * 100:.2f}%\n")
    print(classification_report(labels, preds, target_names=CLASSES))

    plot_confusion_matrix(labels, preds,
                          os.path.join(args.output_dir, "confusion_matrix.png"))

    history_path = os.path.join(os.path.dirname(args.checkpoint), "history.json")
    if os.path.exists(history_path):
        plot_training_history(history_path,
                              os.path.join(args.output_dir, "training_curves.png"))
    else:
        print(f"No history.json found at {history_path}, skipping training curves.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained CIFAR-10 CNN")
    parser.add_argument("--checkpoint",  default="./checkpoints/best_model.pth")
    parser.add_argument("--data-dir",    default="./data")
    parser.add_argument("--output-dir",  default="./results")
    main(parser.parse_args())
