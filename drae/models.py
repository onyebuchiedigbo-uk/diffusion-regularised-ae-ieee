"""Autoencoder, latent bottlenecks and the latent-space transformer denoiser.

Changes from the submitted code (legacy_submitted/models.py):
  * Skip connections are optional (``skip_mode``). The submitted model passed
    ~115k encoder activations to the decoder (including a full-resolution
    64x32x32 map), so the 256-d latent was not a real bottleneck. The default
    is now ``none``; ``full`` reproduces the submitted design as a labelled
    upper reference.
  * The encoder is a single submodule, so freezing covers *all* encoder
    parameters (the submitted freeze missed ``bottleneck`` and ``fc_enc``) and
    keeps its BatchNorm layers in eval mode even after ``model.train()``.
  * Optional latent normalisation prevents the latent from shrinking to make
    the noise-prediction loss trivially small.
  * AE / VAE / VQ bottlenecks on the same backbone give matched-budget baselines.
  * Resolution-agnostic: works for 32, 64, 96, 128, 256 px inputs.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


def _conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DownBlock(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(_conv_bn_relu(cin, cout), _conv_bn_relu(cout, cout))
        self.pool = nn.Conv2d(cout, cout, 4, stride=2, padding=1)

    def forward(self, x):
        y = self.conv(x)
        return y, self.pool(y)


class UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int, skip_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1)
        self.conv = nn.Sequential(_conv_bn_relu(cout + skip_ch, cout), _conv_bn_relu(cout, cout))

    def forward(self, x, skip: Optional[torch.Tensor] = None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


def _levels(image_size: int) -> Tuple[int, int]:
    """Number of 2x downsamplings and the bottom spatial size."""
    n, s = 0, image_size
    while s > 4 and s % 2 == 0:
        s //= 2
        n += 1
    return n, s


class Encoder(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_down, self.bottom = _levels(cfg.image_size)
        chs = [cfg.base_channels * min(2 ** i, cfg.max_channel_mult) for i in range(self.n_down)]
        self.chs = chs
        blocks, cin = [], 3
        for c in chs:
            blocks.append(DownBlock(cin, c))
            cin = c
        self.blocks = nn.ModuleList(blocks)
        self.bottleneck = nn.Sequential(nn.Conv2d(cin, cfg.bottleneck_channels, 3, padding=1), nn.ReLU(inplace=True))
        flat = cfg.bottleneck_channels * self.bottom ** 2
        out = 2 * cfg.latent_dim if cfg.bottleneck == "vae" else cfg.latent_dim
        self.fc = nn.Linear(flat, out)

    def forward(self, x) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skips = []
        for b in self.blocks:
            s, x = b(x)
            skips.append(s)
        h = self.bottleneck(x).flatten(1)
        return self.fc(h), skips


class Decoder(nn.Module):
    def __init__(self, cfg: Config, enc: Encoder) -> None:
        super().__init__()
        self.use_skips = cfg.skip_mode == "full"
        self.bottom, self.cb = enc.bottom, cfg.bottleneck_channels
        self.fc = nn.Linear(cfg.latent_dim, cfg.bottleneck_channels * enc.bottom ** 2)
        ups, cin = [], cfg.bottleneck_channels
        for c in reversed(enc.chs):
            ups.append(UpBlock(cin, c, c if self.use_skips else 0))
            cin = c
        self.ups = nn.ModuleList(ups)
        self.out = nn.Sequential(nn.Conv2d(cin, 3, 1), nn.Tanh())

    def forward(self, z, skips: Optional[List[torch.Tensor]] = None):
        x = self.fc(z).view(z.size(0), self.cb, self.bottom, self.bottom)
        for i, up in enumerate(self.ups):
            s = skips[-1 - i] if (self.use_skips and skips is not None) else None
            x = up(x, s)
        return self.out(x)


class VectorQuantizer(nn.Module):
    """Standard VQ-VAE quantiser (van den Oord et al., 2017) over latent tokens."""

    def __init__(self, n_codes: int, dim: int, beta: float) -> None:
        super().__init__()
        self.codebook = nn.Embedding(n_codes, dim)
        self.codebook.weight.data.uniform_(-1.0 / n_codes, 1.0 / n_codes)
        self.dim, self.beta = dim, beta

    def forward(self, z):
        B = z.size(0)
        flat = z.view(-1, self.dim)
        d = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.codebook.weight.t()
             + self.codebook.weight.pow(2).sum(1)[None])
        idx = d.argmin(1)
        q = self.codebook(idx).view(B, -1)
        loss = F.mse_loss(q, z.detach()) + self.beta * F.mse_loss(z, q.detach())
        q = z + (q - z).detach()  # straight-through
        usage = torch.bincount(idx, minlength=self.codebook.num_embeddings).float()
        p = usage / usage.sum()
        perplexity = torch.exp(-(p * (p + 1e-10).log()).sum())
        return q, loss, perplexity


class Autoencoder(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg, self.encoder)
        self.vq = (VectorQuantizer(cfg.vq_codebook_size, cfg.vq_dim, cfg.vq_beta)
                   if cfg.bottleneck == "vq" else None)
        self.encoder_frozen = False

    # -- freezing -------------------------------------------------------------
    def freeze_encoder(self) -> None:
        """Freeze every encoder parameter and its BatchNorm statistics."""
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if self.vq is not None:
            for p in self.vq.parameters():
                p.requires_grad_(False)
        self.encoder_frozen = True
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()  # BN running stats stay fixed
        return self

    # -- latent ----------------------------------------------------------------
    def _normalise(self, z):
        if self.cfg.latent_norm == "layernorm":
            # tiny eps: unit variance is enforced even if the encoder shrinks its output
            return F.layer_norm(z, z.shape[-1:], eps=1e-12)
        if self.cfg.latent_norm == "l2":
            return F.normalize(z, dim=-1) * math.sqrt(z.size(-1))
        return z

    def encode(self, x) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor]]:
        h, skips = self.encoder(x)
        aux: Dict[str, torch.Tensor] = {}
        if self.cfg.bottleneck == "vae":
            mu, logvar = h.chunk(2, dim=-1)
            logvar = logvar.clamp(-30, 20)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
            aux["kl"] = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(-1).mean()
            z = self._normalise(z)
        elif self.cfg.bottleneck == "vq":
            z, vq_loss, ppl = self.vq(self._normalise(h))
            aux["vq"], aux["perplexity"] = vq_loss, ppl
        else:
            z = self._normalise(h)
        return z, skips, aux

    def decode(self, z, skips=None):
        return self.decoder(z, skips)

    def forward(self, x):
        z, skips, aux = self.encode(x)
        return z, self.decode(z, skips), skips, aux

    @torch.no_grad()
    def reconstruct(self, x):
        z, skips, _ = self.encode(x)
        return self.decode(z, skips)

    # -- information budget -------------------------------------------------------
    def budget(self) -> Dict[str, float]:
        """Values (and bits) that reach the decoder per image."""
        s = self.cfg.image_size
        latent_vals = self.cfg.latent_dim
        skip_vals = 0
        if self.cfg.skip_mode == "full":
            size = s
            for c in self.encoder.chs:
                skip_vals += c * size * size
                size //= 2
        if self.cfg.bottleneck == "vq":
            latent_bits = (self.cfg.latent_dim // self.cfg.vq_dim) * math.log2(self.cfg.vq_codebook_size)
        else:
            latent_bits = 32 * latent_vals
        pixels = s * s
        return {
            "input_values": 3 * pixels,
            "latent_values": latent_vals,
            "skip_values": skip_vals,
            "decoder_input_values": latent_vals + skip_vals,
            "latent_bits_per_pixel": latent_bits / pixels,
            "compression_ratio_values": 3 * pixels / (latent_vals + skip_vals),
        }


def positional_time_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1e4) * torch.arange(half, device=t.device) / max(half, 1))
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], -1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


class TransformerDenoiser(nn.Module):
    """Predicts the noise added to a latent vector, treated as a short token sequence."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_tokens = cfg.den_tokens
        self.token_dim = cfg.latent_dim // cfg.den_tokens
        d = cfg.den_d_model
        self.proj_in = nn.Linear(self.token_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, d))  # token position (new)
        layer = nn.TransformerEncoderLayer(d, cfg.den_heads, 4 * d, dropout=0.0, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg.den_layers)
        self.t_mlp = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.proj_out = nn.Linear(d, self.token_dim)

    def forward(self, z, t):
        B = z.size(0)
        h = self.proj_in(z.view(B, self.n_tokens, self.token_dim)) + self.pos
        h = h + self.t_mlp(positional_time_embedding(t, 128)).unsqueeze(1)
        return self.proj_out(self.transformer(h)).reshape(B, -1)


class EMA:
    """EMA of all floating-point parameters and buffers, kept on the model's device."""

    def __init__(self, modules: Dict[str, nn.Module], decay: float) -> None:
        self.decay = decay
        self.modules = modules
        self.shadow = {name: {k: v.detach().clone() for k, v in m.state_dict().items()}
                       for name, m in modules.items()}
        self._backup: Dict[str, Dict[str, torch.Tensor]] = {}

    @torch.no_grad()
    def update(self) -> None:
        for name, m in self.modules.items():
            sh = self.shadow[name]
            for k, v in m.state_dict().items():
                if v.dtype.is_floating_point:
                    sh[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
                else:
                    sh[k].copy_(v)

    @torch.no_grad()
    def swap_in(self) -> None:
        self._backup = {n: {k: v.clone() for k, v in m.state_dict().items()} for n, m in self.modules.items()}
        for n, m in self.modules.items():
            m.load_state_dict(self.shadow[n])

    @torch.no_grad()
    def swap_out(self) -> None:
        for n, m in self.modules.items():
            m.load_state_dict(self._backup[n])
        self._backup = {}

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd) -> None:
        self.decay = sd["decay"]
        self.shadow = sd["shadow"]
