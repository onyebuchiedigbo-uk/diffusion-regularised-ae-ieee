"""Test-set evaluation, information budget and computational profiling.

Usage:
    python -m drae.evaluate runs/<run_name>/seed<k>

Writes to the run directory:
  per_image.csv   per-image MSE, PSNR, SSIM, MS-SSIM, LPIPS, DISTS (for paired statistics)
  summary.json    means, rFID, information budget, parameters, FLOPs, latency, memory
  examples.npz    reconstructions of fixed test indices (identical images for every method)

Fixes relative to the submitted eval.py:
  * rFID uses the full test set by default (the submitted code used 5,000 images
    while the paper said all 10,000).
  * Adds MS-SSIM and DISTS, and reports the information budget so that methods
    with different bottlenecks are compared fairly.
  * Records parameters, FLOPs, latency and memory (reviewer requests).
  * High-resolution test images (Kodak) are reconstructed tile by tile and the
    metrics are computed on the stitched full image.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import Config, dump_json
from .data import build_loaders
from .models import Autoencoder, TransformerDenoiser
from .utils import count_params, get_device, psnr01, sync, to01

_MSSSIM_W = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]


def msssim_setting(min_side: int):
    """Largest MS-SSIM pyramid (levels, kernel) valid for this image size."""
    # Prefer a standard-sized Gaussian window (11 or 7) with as many scales as
    # fit; fall back to smaller windows only for very small images.
    candidates = [(k, L) for k in (11, 7) for L in (5, 4, 3)] + \
                 [(k, L) for k in (5, 3) for L in (5, 4, 3, 2)]
    for k, levels in candidates:
        if (k - 1) * 2 ** (levels - 1) + 1 <= min_side:
            w = torch.tensor(_MSSSIM_W[:levels])
            return levels, k, (w / w.sum()).tolist()
    return None


class Metrics:
    def __init__(self, device, use_lpips: bool, use_dists: bool) -> None:
        from pytorch_msssim import ssim
        import piq
        self.ssim, self.piq, self.device = ssim, piq, device
        self.lpips = self.dists = None
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
        if use_dists:
            self.dists = piq.DISTS(reduction="none").to(device)
        self.ms = None

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, xr: torch.Tensor) -> Dict[str, np.ndarray]:
        """x, xr in [-1, 1], shape (B,3,H,W)."""
        a, b = to01(x).float(), to01(xr).float()
        out = {
            "mse": (a - b).pow(2).flatten(1).mean(1),
            "psnr": psnr01(b, a),
            "ssim": self.ssim(b, a, data_range=1.0, size_average=False,
                              win_size=min(11, (min(a.shape[-2:]) // 2) * 2 - 1)),
        }
        if self.ms is None:
            self.ms = msssim_setting(min(a.shape[-2:]))
        if self.ms is not None:
            levels, k, w = self.ms
            out["msssim"] = self.piq.multi_scale_ssim(b, a, data_range=1.0, kernel_size=k,
                                                      scale_weights=torch.tensor(w, device=a.device),
                                                      reduction="none")
        if self.lpips is not None:
            out["lpips"] = self.lpips(xr.float(), x.float()).flatten()
        if self.dists is not None:
            out["dists"] = self.dists(b, a).flatten()
        return {k: v.detach().cpu().numpy() for k, v in out.items()}


def tiled_reconstruct(recon: Callable, x: torch.Tensor, tile: int) -> torch.Tensor:
    """Reconstruct an arbitrarily sized image by non-overlapping tiles."""
    _, _, H, W = x.shape
    ph, pw = (-H) % tile, (-W) % tile
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    Hp, Wp = xp.shape[-2:]
    tiles = xp.unfold(2, tile, tile).unfold(3, tile, tile)           # B,C,nh,nw,t,t
    nh, nw = tiles.shape[2], tiles.shape[3]
    flat = tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, tile, tile)
    rec = torch.cat([recon(c) for c in flat.split(256)])
    rec = rec.view(x.size(0), nh, nw, 3, tile, tile).permute(0, 3, 1, 4, 2, 5).reshape(x.size(0), 3, Hp, Wp)
    return rec[..., :H, :W]


def _save_png(t01: torch.Tensor, path: str) -> None:
    from PIL import Image
    arr = (t01.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def compute_rfid(real_dir: str, fake_dir: str, device) -> float:
    from torch_fidelity import calculate_metrics
    m = calculate_metrics(input1=fake_dir, input2=real_dir, fid=True, isc=False, kid=False,
                          cuda=device.type == "cuda", verbose=False)
    return float(m["frechet_inception_distance"])


@torch.no_grad()
def evaluate_model(recon: Callable, loader, cfg: Config, device, out_dir: str,
                   n_examples: int = 16) -> Dict:
    metrics = Metrics(device, cfg.metric_lpips, cfg.metric_dists)
    rows: Dict[str, list] = {}
    fid_dirs = None
    if cfg.metric_fid:
        fid_dirs = (os.path.join(out_dir, "_fid_real"), os.path.join(out_dir, "_fid_recon"))
        for d in fid_dirs:
            os.makedirs(d, exist_ok=True)
    examples_x, examples_r = [], []
    n_seen = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        if x.shape[-1] != cfg.image_size or x.shape[-2] != cfg.image_size:
            xr = tiled_reconstruct(recon, x, cfg.image_size)
        else:
            xr = recon(x)
        for k, v in metrics(x, xr).items():
            rows.setdefault(k, []).extend(v.tolist())
        if len(examples_x) < n_examples:
            take = n_examples - len(examples_x)
            examples_x.extend(to01(x[:take]).cpu())
            examples_r.extend(to01(xr[:take]).cpu())
        if fid_dirs is not None and (cfg.fid_n < 0 or n_seen < cfg.fid_n):
            for i in range(x.size(0)):
                if 0 <= cfg.fid_n <= n_seen + i:
                    break
                _save_png(to01(x[i]), os.path.join(fid_dirs[0], f"{n_seen + i:06d}.png"))
                _save_png(to01(xr[i]), os.path.join(fid_dirs[1], f"{n_seen + i:06d}.png"))
        n_seen += x.size(0)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_image.csv"), index_label="test_index")
    summary = {f"{k}_mean": float(df[k].mean()) for k in df.columns}
    summary.update({f"{k}_std": float(df[k].std()) for k in df.columns})
    summary["n_test"] = len(df)
    if metrics.ms is not None:
        summary["msssim_levels"], summary["msssim_kernel"] = metrics.ms[0], metrics.ms[1]

    if fid_dirs is not None:
        n_fid = len(os.listdir(fid_dirs[0]))
        if n_fid >= 1000:
            summary["rfid"] = compute_rfid(*fid_dirs, device)
            summary["rfid_n"] = n_fid
        else:
            print(f"rFID skipped: only {n_fid} test images (FID is unreliable below ~1000).")
        for d in fid_dirs:
            shutil.rmtree(d, ignore_errors=True)

    if examples_x:
        np.savez_compressed(os.path.join(out_dir, "examples.npz"),
                            x=torch.stack(examples_x).numpy(), xr=torch.stack(examples_r).numpy())
    return summary


@torch.no_grad()
def profile_model(ae: Autoencoder, den: Optional[TransformerDenoiser], cfg: Config, device) -> Dict:
    from torch.utils.flop_counter import FlopCounterMode
    ae.eval()
    x1 = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=device)
    with FlopCounterMode(display=False) as fc:
        ae.reconstruct(x1)
    out = {
        "params_encoder": count_params(ae.encoder),
        "params_decoder": count_params(ae.decoder),
        "params_ae_total": count_params(ae),
        "gflops_reconstruct_per_image": fc.get_total_flops() / 1e9,
    }
    if den is not None:
        z = torch.randn(1, cfg.latent_dim, device=device)
        t = torch.zeros(1, dtype=torch.long, device=device)
        with FlopCounterMode(display=False) as fc2:
            den(z, t)
        out["params_denoiser"] = count_params(den)
        out["gflops_denoiser_per_call"] = fc2.get_total_flops() / 1e9
        out["denoiser_used_at_inference"] = False
    for bs in (1, cfg.eval_batch_size):
        xb = torch.randn(bs, 3, cfg.image_size, cfg.image_size, device=device)
        for _ in range(5):
            ae.reconstruct(xb)
        times = []
        for _ in range(20):
            sync(device)
            t0 = time.perf_counter()
            ae.reconstruct(xb)
            sync(device)
            times.append(time.perf_counter() - t0)
        out[f"latency_ms_per_image_bs{bs}"] = 1000 * float(np.median(times)) / bs
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        ae.reconstruct(torch.randn(cfg.eval_batch_size, 3, cfg.image_size, cfg.image_size, device=device))
        out["peak_inference_mem_MB_bs%d" % cfg.eval_batch_size] = torch.cuda.max_memory_allocated() / 2 ** 20
    return out


def load_run(run_dir: str, device):
    ck = torch.load(os.path.join(run_dir, "final_ema.pt"), map_location=device, weights_only=False)
    cfg = Config(**ck["config"])
    ae = Autoencoder(cfg).to(device)
    ae.load_state_dict(ck["ae"])
    ae.eval()
    den = None
    if ck.get("den") is not None:
        den = TransformerDenoiser(cfg).to(device)
        den.load_state_dict(ck["den"])
        den.eval()
    return cfg, ae, den


def evaluate_run(run_dir: str) -> Dict:
    device = get_device()
    cfg, ae, den = load_run(run_dir, device)
    _, _, test_loader = build_loaders(cfg)
    summary = evaluate_model(ae.reconstruct, test_loader, cfg, device, run_dir)
    summary["budget"] = ae.budget()
    if cfg.profile:
        summary["profile"] = profile_model(ae, den, cfg, device)
    stats_path = os.path.join(run_dir, "train_stats.json")
    if os.path.exists(stats_path):
        import json
        summary["train"] = json.load(open(stats_path))
    summary["run_name"], summary["seed"] = cfg.run_name, cfg.seed
    dump_json(summary, os.path.join(run_dir, "summary.json"))
    print({k: v for k, v in summary.items() if not isinstance(v, dict)})
    return summary


if __name__ == "__main__":
    for d in sys.argv[1:]:
        evaluate_run(d)
