#!/usr/bin/env python3
"""Cache one CLIP embedding per training image in ImageFolder order."""

import argparse
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder

from .clip_features import encode_clip_batch, load_clip_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    dataset = ImageFolder(args.data_path)
    image_paths = [str(Path(path).resolve()) for path, _ in dataset.samples]
    processor, model = load_clip_encoder(args.clip_model, args.device)
    batches = []
    for start in range(0, len(image_paths), args.batch_size):
        paths = image_paths[start:start + args.batch_size]
        images = [dataset.loader(path) for path in paths]
        batches.append(encode_clip_batch(images, processor, model, args.device))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "features": torch.cat(batches),
        "image_paths": image_paths,
        "clip_model": args.clip_model,
    }, args.output)
    print(f"Saved {len(image_paths)} CLIP embeddings to {args.output}")


if __name__ == "__main__":
    main()
