"""Forward diffusion utilities on latent vectors (DDPM, Ho et al. 2020)."""
from __future__ import annotations

import math
from typing import Dict

import torch


def linear_betas(T: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, T)


def cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule (Nichol & Dhariwal, 2021)."""
    x = torch.linspace(0, T, T + 1) / T
    ac = torch.cos(((x + s) / (1 + s)) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    return (1 - ac[1:] / ac[:-1]).clamp(1e-4, 0.999)


class LatentDiffusion:
    def __init__(self, T: int, schedule: str, device) -> None:
        betas = cosine_betas(T) if schedule == "cosine" else linear_betas(T)
        ac = torch.cumprod(1 - betas, 0)
        self.T = T
        self.sqrt_ac = ac.sqrt().to(device)
        self.sqrt_1m_ac = (1 - ac).sqrt().to(device)

    def sample_t(self, n: int, device, t_max: int | None = None) -> torch.Tensor:
        return torch.randint(0, t_max or self.T, (n,), device=device)

    def q_sample(self, z0, t, noise=None):
        noise = torch.randn_like(z0) if noise is None else noise
        a = self.sqrt_ac[t].unsqueeze(1)
        b = self.sqrt_1m_ac[t].unsqueeze(1)
        return a * z0 + b * noise, noise

    def predict_z0(self, zt, t, eps_hat):
        a = self.sqrt_ac[t].unsqueeze(1)
        b = self.sqrt_1m_ac[t].unsqueeze(1)
        return (zt - b * eps_hat) / a
