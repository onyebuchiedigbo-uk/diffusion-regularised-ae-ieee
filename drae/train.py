"""Training: autoencoder warm-start, then joint training with the latent diffusion regulariser.

Usage:
    python -m drae.train --config configs/cifar10_main.yaml --set seed=1

Fixes relative to the submitted code (legacy_submitted/train_joint.py):
  * Freezing (optional, ``freeze_encoder``) now covers the whole encoder and
    keeps encoder BatchNorm statistics fixed across epochs.
  * The diffusion term can now influence reconstruction: by default the encoder
    is trained jointly (so the diffusion loss shapes the latent) and the decoder
    also learns to reconstruct from the denoiser's estimate of z0
    (``decode_denoised``). Latent normalisation stops the latent from shrinking
    towards zero to make noise prediction trivially easy.
  * The no-diffusion control runs the same number of joint epochs with the same
    optimiser, so ablations compare like with like.
  * Monitoring uses a held-out validation split, never the test set.
  * Logged gradient norms are epoch means, not the last batch.
  * Runs checkpoint every epoch and resume after pre-emption.
  * Training wall-clock time and peak GPU memory are recorded.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from contextlib import nullcontext

import pandas as pd
import torch
import torch.nn.functional as F

from .config import Config, cli, dump_json, load_config
from .data import build_loaders
from .diffusion import LatentDiffusion
from .models import EMA, Autoencoder, TransformerDenoiser
from .utils import (atomic_save, get_device, grad_norm, psnr01, rng_state, set_rng_state,
                    set_seed, sync, to01)


@torch.no_grad()
def validate(ae: Autoencoder, loader, device, max_batches: int = -1):
    """Validation MSE in the [-1, 1] training space and PSNR in [0, 1] space."""
    ae.eval()
    mse_sum, psnr_sum, n = 0.0, 0.0, 0
    for i, (x, _) in enumerate(loader):
        if 0 < max_batches <= i:
            break
        x = x.to(device, non_blocking=True)
        xr = ae.reconstruct(x)
        mse_sum += F.mse_loss(xr, x, reduction="none").flatten(1).mean(1).sum().item()
        psnr_sum += psnr01(to01(xr), to01(x)).sum().item()
        n += x.size(0)
    return mse_sum / n, psnr_sum / n


def _make_opt(cfg: Config, ae: Autoencoder, den, epochs: int):
    params = [p for p in ae.parameters() if p.requires_grad]
    if den is not None:
        params += list(den.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    return opt, sched, params


def train(cfg: Config) -> str:
    os.makedirs(cfg.run_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.run_dir, "config.yaml"))
    set_seed(cfg.seed, cfg.deterministic)
    device = get_device()
    amp = (torch.autocast(device_type=device.type, dtype=torch.bfloat16)
           if cfg.amp == "bf16" else nullcontext())

    train_loader, val_loader, _ = build_loaders(cfg)
    ae = Autoencoder(cfg).to(device)
    den = TransformerDenoiser(cfg).to(device) if cfg.use_diffusion else None
    diff = LatentDiffusion(cfg.timesteps, cfg.schedule, device) if cfg.use_diffusion else None
    ema_mods = {"ae": ae} | ({"den": den} if den is not None else {})
    ema = EMA(ema_mods, cfg.ema_decay)

    n_pix = 3 * cfg.image_size ** 2
    lat_to_pix = cfg.latent_dim / n_pix          # per-latent -> per-pixel scale (as in paper)
    t_dd_max = max(1, int(cfg.t_dd_max_frac * cfg.timesteps))

    # ------------------------------------------------------------------ resume
    ckpt_path = os.path.join(cfg.run_dir, "last.ckpt")
    stage, epoch0, history = "warm", 0, []
    run_rec = run_diff = None
    train_time = 0.0
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False) if os.path.exists(ckpt_path) else None
    if ckpt is not None:
        stage, epoch0, history = ckpt["stage"], ckpt["epoch"], ckpt["history"]
        run_rec, run_diff, train_time = ckpt["run_rec"], ckpt["run_diff"], ckpt["train_time"]
        if stage == "joint" and cfg.freeze_encoder:
            ae.freeze_encoder()
        ae.load_state_dict(ckpt["ae"])
        if den is not None:
            den.load_state_dict(ckpt["den"])
        ema.load_state_dict(ckpt["ema"])
        print(f"Resumed from {ckpt_path}: stage={stage}, epoch={epoch0}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    stages = [("warm", cfg.warm_epochs), ("joint", cfg.joint_epochs)]
    for st_name, n_epochs in stages:
        if st_name == "warm" and stage == "joint":
            continue  # warm-start already finished in a previous (pre-empted) job
        joint = st_name == "joint"
        opt, sched, params = _make_opt(cfg, ae, den if joint else None, n_epochs)
        if ckpt is not None and ckpt["stage"] == st_name:
            if ckpt["opt"] is not None:
                opt.load_state_dict(ckpt["opt"])
                sched.load_state_dict(ckpt["sched"])
            set_rng_state(ckpt["rng"])
            ckpt = None
        clip = cfg.grad_clip_joint if joint else cfg.grad_clip_warm
        enc_params = [p for p in ae.encoder.parameters() if p.requires_grad]
        dec_params = list(ae.decoder.parameters())
        den_params = list(den.parameters()) if (joint and den is not None) else []

        for epoch in range(epoch0, n_epochs):
            ae.train()
            if den is not None:
                den.train()
            acc = defaultdict(float)
            nb = 0
            t_start = time.perf_counter()
            for step, (x, _) in enumerate(train_loader):
                if 0 < cfg.max_steps_per_epoch <= step:
                    break
                x = x.to(device, non_blocking=True)
                with amp:
                    z0, xr, skips, aux = ae(x)
                    L_rec = F.mse_loss(xr.float(), x)
                    loss = L_rec
                    if "kl" in aux:
                        loss = loss + cfg.kl_weight * aux["kl"]
                    if "vq" in aux:
                        loss = loss + aux["vq"]
                    lam = 0.0
                    if joint and den is not None:
                        t = diff.sample_t(x.size(0), device)
                        zt, eps = diff.q_sample(z0.float(), t)
                        L_diff = F.mse_loss(den(zt, t).float(), eps)
                        rd = L_diff.item()
                        run_rec = L_rec.item() if run_rec is None else 0.99 * run_rec + 0.01 * L_rec.item()
                        run_diff = rd if run_diff is None else 0.99 * run_diff + 0.01 * rd
                        if cfg.lambda_mode == "dynamic":
                            lam = run_rec / (run_diff * lat_to_pix + 1e-8)
                            lam = float(min(max(lam, cfg.lambda_min), cfg.lambda_max))
                        else:
                            lam = cfg.lambda_fixed
                        loss = loss + lam * lat_to_pix * L_diff
                        acc["L_diff"] += rd
                        if cfg.decode_denoised:
                            t2 = diff.sample_t(x.size(0), device, t_dd_max)
                            zt2, _ = diff.q_sample(z0.float(), t2)
                            z0_hat = diff.predict_z0(zt2, t2, den(zt2, t2).float())
                            L_dd = F.mse_loss(ae.decode(z0_hat, skips).float(), x)
                            loss = loss + cfg.mu_dd * L_dd
                            acc["L_dd"] += L_dd.item()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                acc["gn_enc"] += grad_norm(enc_params)
                acc["gn_dec"] += grad_norm(dec_params)
                acc["gn_den"] += grad_norm(den_params)
                torch.nn.utils.clip_grad_norm_(params, clip)
                opt.step()
                ema.update()
                acc["L_rec"] += L_rec.item()
                acc["L_total"] += loss.item()
                acc["lambda"] += lam
                acc["z_norm"] += z0.detach().float().norm(dim=1).mean().item()
                if "kl" in aux:
                    acc["kl"] += aux["kl"].item()
                if "perplexity" in aux:
                    acc["vq_perplexity"] += aux["perplexity"].item()
                nb += 1
            sched.step()
            sync(device)
            train_time += time.perf_counter() - t_start

            ema.swap_in()
            val_mse, val_psnr = validate(ae, val_loader, device,
                                         max_batches=2 if cfg.max_steps_per_epoch > 0 else -1)
            ema.swap_out()

            row = {"stage": st_name, "epoch": epoch, "lr": sched.get_last_lr()[0],
                   **{k: v / nb for k, v in acc.items()},
                   "val_mse_pm1": val_mse, "val_psnr": val_psnr, "train_time_s": train_time}
            history.append(row)
            print(" | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                  flush=True)

            if (epoch + 1) % cfg.ckpt_every == 0 or epoch + 1 == n_epochs:
                atomic_save({
                    "stage": st_name, "epoch": epoch + 1, "history": history,
                    "ae": ae.state_dict(), "den": den.state_dict() if den is not None else None,
                    "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": rng_state(), "run_rec": run_rec, "run_diff": run_diff,
                    "train_time": train_time,
                }, ckpt_path)
                pd.DataFrame(history).to_csv(os.path.join(cfg.run_dir, "history.csv"), index=False)
        epoch0 = 0
        if st_name == "warm":
            # Stage boundary: freeze (if requested) and checkpoint so that a
            # pre-empted job resumes directly in the joint stage.
            if cfg.freeze_encoder:
                ae.freeze_encoder()
            stage = "joint"
            atomic_save({
                "stage": "joint", "epoch": 0, "history": history,
                "ae": ae.state_dict(), "den": den.state_dict() if den is not None else None,
                "ema": ema.state_dict(), "opt": None, "sched": None, "rng": rng_state(),
                "run_rec": run_rec, "run_diff": run_diff, "train_time": train_time,
            }, ckpt_path)

    # ------------------------------------------------------------- final weights
    ema.swap_in()
    final = {"config": cfg.to_dict(), "ae": ae.state_dict(),
             "den": den.state_dict() if den is not None else None}
    atomic_save(final, os.path.join(cfg.run_dir, "final_ema.pt"))
    ema.swap_out()
    pd.DataFrame(history).to_csv(os.path.join(cfg.run_dir, "history.csv"), index=False)
    dump_json({
        "train_time_s": train_time,
        "peak_gpu_mem_MB": (torch.cuda.max_memory_allocated() / 2 ** 20) if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }, os.path.join(cfg.run_dir, "train_stats.json"))
    print("Training finished:", cfg.run_dir)
    return cfg.run_dir


def main() -> None:
    args = cli()
    cfg = load_config(args.config, args.set)
    if os.path.exists(os.path.join(cfg.run_dir, "summary.json")):
        print(f"Already finished (summary.json exists): {cfg.run_dir} -- skipping")
        return
    run_dir = train(cfg)
    if cfg.eval_after_train:
        from .evaluate import evaluate_run
        evaluate_run(run_dir)


if __name__ == "__main__":
    main()
