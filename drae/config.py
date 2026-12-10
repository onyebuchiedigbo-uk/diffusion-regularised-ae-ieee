"""Experiment configuration.

A run is fully described by a flat ``Config``. Values come from (in order of
precedence): command-line ``--set key=value`` overrides, a YAML file given with
``--config``, then the defaults below. The resolved config is saved with every
run so each result can be traced back to its exact settings.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class Config:
    # ---- bookkeeping -------------------------------------------------------
    run_name: str = "drae"
    out_root: str = "runs"
    seed: int = 0
    deterministic: bool = False      # cudnn deterministic (slower)

    # ---- data --------------------------------------------------------------
    dataset: str = "cifar10"         # cifar10 | stl10 | celeba | div2k | folder | fake
    data_dir: str = "./data"
    image_size: int = 32
    val_fraction: float = 0.1        # held out from the training split
    split_seed: int = 1234           # fixed across runs so all seeds share one split
    batch_size: int = 128
    eval_batch_size: int = 256
    num_workers: int = 4
    train_repeats: int = 1           # repeat small datasets (DIV2K: 800 images) per epoch

    # ---- autoencoder ---------------------------------------------------------
    base_channels: int = 64
    max_channel_mult: int = 4
    bottleneck_channels: int = 512
    latent_dim: int = 256
    skip_mode: str = "none"          # none | full  ("full" = original submitted design)
    latent_norm: str = "layernorm"   # none | layernorm | l2
    bottleneck: str = "ae"           # ae | vae | vq
    kl_weight: float = 1e-6          # VAE only
    vq_codebook_size: int = 512      # VQ only
    vq_dim: int = 8                  # VQ token dimension (latent_dim / vq_dim tokens)
    vq_beta: float = 0.25            # VQ commitment weight

    # ---- latent diffusion regulariser ---------------------------------------
    use_diffusion: bool = True
    timesteps: int = 100
    schedule: str = "cosine"         # cosine | linear
    den_tokens: int = 8
    den_d_model: int = 128
    den_heads: int = 4
    den_layers: int = 4
    lambda_mode: str = "dynamic"     # dynamic | fixed
    lambda_fixed: float = 1.0
    lambda_min: float = 1e-4
    lambda_max: float = 1e3
    decode_denoised: bool = True     # decoder also reconstructs from the denoiser's z0 estimate
    mu_dd: float = 0.5               # weight of the decode-denoised term
    t_dd_max_frac: float = 0.5       # decode-denoised uses t in [0, frac*T)

    # ---- optimisation --------------------------------------------------------
    warm_epochs: int = 20
    joint_epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 1e-6
    grad_clip_warm: float = 1.0
    grad_clip_joint: float = 5.0
    freeze_encoder: bool = False     # True reproduces the submitted two-stage design
    ema_decay: float = 0.999
    amp: str = "none"                # none | bf16
    ckpt_every: int = 1              # epochs between resumable checkpoints
    max_steps_per_epoch: int = -1    # >0 only for smoke tests

    # ---- evaluation ----------------------------------------------------------
    eval_after_train: bool = True
    metric_lpips: bool = True
    metric_dists: bool = True
    metric_fid: bool = True
    fid_n: int = -1                  # -1 = full test set
    profile: bool = True

    # ---- derived ------------------------------------------------------------
    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_root, self.run_name, f"seed{self.seed}")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def _coerce(value: str, target_type: Any) -> Any:
    if target_type is bool or isinstance(target_type, bool):
        return value.lower() in ("1", "true", "yes", "y")
    if target_type in (int, float, str):
        return target_type(value)
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def load_config(path: Optional[str] = None,
                overrides: Optional[List[str]] = None) -> Config:
    cfg = Config()
    known = {f.name: f for f in dataclasses.fields(Config)}
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if k not in known:
                raise KeyError(f"Unknown config key in {path}: {k}")
            setattr(cfg, k, v)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        k, v = item.split("=", 1)
        if k not in known:
            raise KeyError(f"Unknown config key: {k}")
        ftype = type(getattr(cfg, k))
        setattr(cfg, k, _coerce(v, ftype))
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    assert cfg.skip_mode in ("none", "full"), cfg.skip_mode
    assert cfg.latent_norm in ("none", "layernorm", "l2"), cfg.latent_norm
    assert cfg.bottleneck in ("ae", "vae", "vq"), cfg.bottleneck
    assert cfg.lambda_mode in ("dynamic", "fixed"), cfg.lambda_mode
    assert cfg.schedule in ("cosine", "linear"), cfg.schedule
    assert cfg.amp in ("none", "bf16"), cfg.amp
    assert cfg.latent_dim % cfg.den_tokens == 0, "latent_dim must be divisible by den_tokens"
    if cfg.bottleneck == "vq":
        assert cfg.latent_dim % cfg.vq_dim == 0, "latent_dim must be divisible by vq_dim"
    if cfg.decode_denoised:
        assert cfg.use_diffusion, "decode_denoised requires use_diffusion=True"


def cli() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set seed=1 use_diffusion=false")
    return p.parse_args()


def dump_json(obj: Any, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
