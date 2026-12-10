"""Paper figures from finished runs.

    # side-by-side reconstructions on identical test images (R1.6, R2.7 / Fig. 5)
    python scripts/make_figures.py compare --runs runs/cifar10_proposed/seed0 runs/cifar10_ae/seed0 \
        runs/cifar10_vq/seed0 --labels Proposed AE VQ-VAE --out figures/qualitative_cifar10.pdf

    # training dynamics (Fig. 4)
    python scripts/make_figures.py curves --runs runs/cifar10_proposed/seed0 --out figures/curves.pdf

    # latent interpolation (Fig. 9), no skip blending needed any more
    python scripts/make_figures.py interp --runs runs/cifar10_proposed/seed0 --out figures/interp.pdf

All figures are saved as vector PDF plus a 300-dpi PNG, with larger fonts.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

plt.rcParams.update({"font.size": 12, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.titlesize": 12, "axes.labelsize": 12})


def _save(fig, out: str) -> None:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300, bbox_inches="tight")
    print("saved", out)


def compare(runs, labels, out, n=8):
    ex = [np.load(os.path.join(r, "examples.npz")) for r in runs]
    x = ex[0]["x"][:n]
    for e in ex[1:]:
        assert np.allclose(e["x"][:n], x), "runs must use the same test images"
    errs = [np.abs(e["xr"][:n] - x).mean(1) for e in ex]       # mean abs error over channels
    vmax = np.percentile(np.concatenate([er.ravel() for er in errs]), 99.5)
    rows = 1 + 2 * len(ex)
    fig, axes = plt.subplots(rows, n, figsize=(1.3 * n, 1.3 * rows))
    row_names = ["Original"]
    for lab in labels:
        row_names += [lab, f"|error| {lab}"]
    im = None
    for j in range(n):
        axes[0, j].imshow(x[j].transpose(1, 2, 0))
        for i, (e, er) in enumerate(zip(ex, errs)):
            axes[1 + 2 * i, j].imshow(np.clip(e["xr"][j].transpose(1, 2, 0), 0, 1))
            im = axes[2 + 2 * i, j].imshow(er[j], cmap="magma", vmin=0, vmax=vmax)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([]); ax.set_yticks([])
    for i, name in enumerate(row_names):
        axes[i, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, right=0.9)
    cax = fig.add_axes([0.915, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cax, label="mean absolute error")
    _save(fig, out)


def curves(runs, labels, out):
    hs = [pd.read_csv(os.path.join(r, "history.csv")) for r in runs]
    keys = [("L_rec", "Reconstruction MSE", True), ("L_diff", "Diffusion loss", True),
            ("L_dd", "Decode-denoised MSE", True), ("val_psnr", "Validation PSNR (dB)", False),
            ("lambda", r"$\lambda$", False), ("z_norm", r"$\|z_0\|_2$", False)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (k, title, log) in zip(axes.flat, keys):
        for h, lab in zip(hs, labels):
            if k in h:
                h = h.reset_index(drop=True)
                ax.plot(np.arange(len(h)), h[k], label=lab)
                warm = (h.stage == "warm").sum()
                ax.axvline(warm - 0.5, color="grey", ls=":", lw=1)
        ax.set_title(title); ax.set_xlabel("epoch (dotted: start of joint stage)")
        if log:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.tight_layout()
    _save(fig, out)


@torch.no_grad()
def interp(run, out, steps=10, pairs=((2, 8), (3, 1), (6, 9), (1, 7))):
    from drae.data import build_datasets
    from drae.evaluate import load_run
    from drae.utils import to01
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, ae, _ = load_run(run, device)
    _, _, test = build_datasets(cfg)
    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    by_cls = {}
    for i in range(len(test)):
        y = test[i][1]
        by_cls.setdefault(y, i)
        if len(by_cls) == 10:
            break
    fig, axes = plt.subplots(len(pairs), steps, figsize=(1.2 * steps, 1.3 * len(pairs)))
    for r, (a, b) in enumerate(pairs):
        xa, xb = test[by_cls[a]][0][None].to(device), test[by_cls[b]][0][None].to(device)
        za, _, _ = ae.encode(xa)
        zb, _, _ = ae.encode(xb)
        for c, t in enumerate(np.linspace(0, 1, steps)):
            z = ae._normalise((1 - t) * za + t * zb)   # stay on the normalised latent manifold
            img = to01(ae.decode(z, None))[0].permute(1, 2, 0).cpu().numpy()
            axes[r, c].imshow(img); axes[r, c].axis("off")
        axes[r, 0].set_title(classes[a], fontsize=10, loc="left")
        axes[r, -1].set_title(classes[b], fontsize=10, loc="right")
    fig.subplots_adjust(wspace=0.03, hspace=0.25)
    _save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["compare", "curves", "interp"])
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="*")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    labels = a.labels or [os.path.basename(os.path.dirname(r.rstrip("/"))) for r in a.runs]
    if a.kind == "compare":
        compare(a.runs, labels, a.out)
    elif a.kind == "curves":
        curves(a.runs, labels, a.out)
    else:
        interp(a.runs[0], a.out)


if __name__ == "__main__":
    main()
