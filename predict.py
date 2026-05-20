import argparse
import sys

import torch
from PIL import Image

from model import get_model
from utils import CLASSES, MEAN, STD
from torchvision import transforms


def load_model(checkpoint_path, device):
    model = get_model(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)  # (1, 3, 32, 32)


@torch.no_grad()
def predict(model, tensor, device, top_k=5):
    tensor = tensor.to(device)
    logits = model(tensor)
    probs  = torch.softmax(logits, dim=1)[0]
    top    = probs.topk(top_k)
    return [(CLASSES[i], p.item()) for i, p in zip(top.indices, top.values)]


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(args.checkpoint, device)

    for img_path in args.images:
        try:
            tensor  = preprocess(img_path)
            results = predict(model, tensor, device, top_k=args.top_k)
            print(f"\n{img_path}")
            for rank, (cls, prob) in enumerate(results, 1):
                bar = "█" * int(prob * 30)
                print(f"  {rank}. {cls:<12} {prob*100:5.1f}%  {bar}")
        except Exception as e:
            print(f"Error processing {img_path}: {e}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify images with trained CNN")
    parser.add_argument("images", nargs="+", help="Image file paths to classify")
    parser.add_argument("--checkpoint", default="./checkpoints/best_model.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--top-k", type=int, default=3, help="Show top-k predictions")
    main(parser.parse_args())
