#!/usr/bin/env python3
"""Create Gaussian initial noise shared by all evaluators in a new run."""

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-samples", type=int, default=512)
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")

    shape = tuple(OmegaConf.load(args.config).misc.latent_size)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save({"noise": torch.randn((args.num_samples, *shape), generator=generator),
                    "seed": args.seed}, handle)


if __name__ == "__main__":
    main()
