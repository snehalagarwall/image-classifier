import argparse
import os
import json
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR

from model import get_model
from utils import get_loaders, mixup_data, mixup_criterion, accuracy


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, mixup_alpha=0.2):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0
    num_batches = len(loader)
    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)

        optimizer.zero_grad()
        outputs = model(images)
        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        # accuracy against hard labels (labels_a dominant)
        total_acc  += accuracy(outputs, labels_a) * bs
        n += bs
        if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == num_batches:
            print(f"  batch {batch_idx+1}/{num_batches} - loss: {total_loss/n:.4f}", flush=True)
    return total_loss / n, total_acc / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy(outputs, labels) * bs
        n += bs
    return total_loss / n, total_acc / n


def main(args):
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    train_loader, val_loader = get_loaders(args.data_dir, args.batch_size)
    model     = get_model(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}", flush=True)

    # SGD + Nesterov momentum — consistently best for CIFAR
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=5e-4, nesterov=True)

    # OneCycleLR: warmup → peak → cosine decay — reaches high accuracy faster
    scheduler = OneCycleLR(
        optimizer, max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.3,
        div_factor=25,
        final_div_factor=1e4,
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0
    start = time.time()

    # Resume if checkpoint exists
    start_epoch = 1
    resume_path = os.path.join(args.checkpoint_dir, "last_model.pth")
    if args.resume and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        print(f"Resumed from epoch {ckpt['epoch']} (best val acc: {best_val_acc:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        tr_loss, tr_acc   = train_one_epoch(model, train_loader, criterion,
                                             optimizer, scheduler, device, args.mixup)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        current_lr        = scheduler.get_last_lr()[0]
        elapsed           = (time.time() - start) / 60

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        flag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": val_acc,
                "best_val_acc": best_val_acc,
            }, os.path.join(args.checkpoint_dir, "best_model.pth"))
            flag = "  ★ best"

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
        }, os.path.join(args.checkpoint_dir, "last_model.pth"))

        print(f"[{elapsed:5.1f}m] Epoch {epoch:3d}/{args.epochs} | "
              f"loss {tr_loss:.4f}/{val_loss:.4f} | "
              f"acc {tr_acc*100:.1f}%/{val_acc*100:.1f}% | "
              f"lr {current_lr:.5f}{flag}", flush=True)

    with open(os.path.join(args.checkpoint_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Best val acc: {best_val_acc*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-9 on CIFAR-10")
    parser.add_argument("--data-dir",       default="./data")
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--epochs",  type=int,   default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr",      type=float, default=0.1)
    parser.add_argument("--mixup",   type=float, default=0.2, help="Mixup alpha (0 to disable)")
    parser.add_argument("--resume",  action="store_true",    help="Resume from last checkpoint")
    main(parser.parse_args())
