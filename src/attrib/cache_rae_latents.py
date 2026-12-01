#!/usr/bin/env python3
"""Create a restart-safe latent cache compatible with attribution scripts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from utils.model_utils import instantiate_from_config
from utils.train_utils import center_crop_arr, parse_configs


class IndexedImageFolder(ImageFolder):
    def __getitem__(self, index: int):
        image, _ = super().__getitem__(index)
        return image, index


def atomic_torch_save(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def atomic_json_save(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, args.image_size)),
        transforms.ToTensor(),
    ])
    dataset = IndexedImageFolder(str(args.data_path), transform=transform)
    if not dataset.samples:
        raise RuntimeError(f"No images under {args.data_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / "shards"
    shard_dir.mkdir(exist_ok=True)
    manifest = [
        {"base_index": i, "path": str(Path(path).resolve()), "class_index": int(label)}
        for i, (path, label) in enumerate(dataset.samples)
    ]
    atomic_json_save(manifest, args.output_dir / "manifest.json")

    rae_config, *_ = parse_configs(args.config)
    if rae_config is None:
        raise RuntimeError("Config has no stage_1 section")
    device = torch.device("cuda")
    rae = instantiate_from_config(rae_config).to(device).eval()
    storage_dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    latent_shape = None

    for shard_id, start in enumerate(range(0, len(dataset), args.shard_size)):
        stop = min(start + args.shard_size, len(dataset))
        path = shard_dir / f"shard-{shard_id:05d}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            expected = torch.arange(start, stop)
            if torch.equal(torch.as_tensor(saved["base_index"]).long(), expected):
                latent_shape = tuple(saved["z"].shape[1:])
                print(f"Reusing {path.name} [{start}:{stop})")
                continue
            raise RuntimeError(f"Existing shard has unexpected indices: {path}")

        loader = DataLoader(
            Subset(dataset, range(start, stop)), batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, pin_memory=True,
        )
        zs, indices = [], []
        with torch.inference_mode():
            for images, base_index in loader:
                z = rae.encode(images.to(device, non_blocking=True))
                zs.append(z.to(dtype=storage_dtype).cpu())
                indices.append(base_index.long())
        z = torch.cat(zs)
        base_index = torch.cat(indices)
        latent_shape = tuple(z.shape[1:])
        atomic_torch_save(
            {
                "z": z,
                "norm2": z.float().flatten(1).square().sum(1),
                "base_index": base_index,
            },
            path,
        )
        print(f"Wrote {path.name} [{start}:{stop})")

    metadata = {
        "config": str(Path(args.config).resolve()),
        "data_path": str(args.data_path.resolve()),
        "num_base_images": len(dataset),
        "num_cached_variants": len(dataset),
        "variants_per_image": 1,
        "horizontal_flip": False,
        "image_size": args.image_size,
        "latent_shape": latent_shape,
        "storage_dtype": args.dtype,
        "shard_size": args.shard_size,
    }
    atomic_json_save(metadata, args.output_dir / "metadata.json")
    print(f"Complete cache: {args.output_dir}")


if __name__ == "__main__":
    main()

