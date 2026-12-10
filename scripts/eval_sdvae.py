"""Evaluate the pretrained Stable Diffusion autoencoder (KL-f8) as an external reference.

    pip install diffusers
    python scripts/eval_sdvae.py --config configs/cifar10.yaml --out runs/ref_sdvae_cifar10/seed0

It is trained on far more data than our models, so it is reported as a
reference point with its own latent budget (4 x H/8 x W/8 values), not as a
like-for-like baseline. Same metrics and test images as every other run.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drae.config import dump_json, load_config  # noqa: E402
from drae.data import build_loaders  # noqa: E402
from drae.evaluate import evaluate_model  # noqa: E402
from drae.utils import get_device  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", default="stabilityai/sd-vae-ft-mse")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from diffusers import AutoencoderKL

    name = os.path.basename(os.path.dirname(os.path.abspath(a.out)))  # runs/<name>/seed0
    cfg = load_config(a.config, ["run_name=" + name])
    device = get_device()
    vae = AutoencoderKL.from_pretrained(a.model).to(device).eval()

    @torch.no_grad()
    def recon(x):  # x in [-1, 1]
        return vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1, 1)

    os.makedirs(a.out, exist_ok=True)
    _, _, test = build_loaders(cfg)
    s = evaluate_model(recon, test, cfg, device, a.out)
    h = cfg.image_size // 8
    s["budget"] = {"input_values": 3 * cfg.image_size ** 2, "latent_values": 4 * h * h,
                   "skip_values": 0, "decoder_input_values": 4 * h * h}
    s["profile"] = {"params_ae_total": sum(p.numel() for p in vae.parameters())}
    s["run_name"], s["seed"] = name, 0
    dump_json(s, os.path.join(a.out, "summary.json"))
    print(s)


if __name__ == "__main__":
    main()
