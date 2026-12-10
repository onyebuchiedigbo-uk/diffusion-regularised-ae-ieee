"""Regression tests for the anomalies found in the submitted code.

Run:  python -m pytest -q tests      (CPU, about a minute)
"""
import copy
import os
import shutil
import tempfile

import torch
import torch.nn.functional as F

from drae.config import load_config
from drae.diffusion import LatentDiffusion
from drae.evaluate import tiled_reconstruct
from drae.models import Autoencoder, TransformerDenoiser


def _cfg(**kw):
    base = dict(dataset="fake", image_size=32, batch_size=8, eval_batch_size=8, num_workers=0,
                warm_epochs=1, joint_epochs=1, max_steps_per_epoch=2, metric_lpips=False,
                metric_dists=False, metric_fid=False, profile=False)
    base.update(kw)
    return load_config(None, [f"{k}={v}" for k, v in base.items()])


def test_freeze_covers_whole_encoder_and_bn_stats():
    cfg = _cfg()
    ae = Autoencoder(cfg)
    ae.freeze_encoder()
    assert all(not p.requires_grad for p in ae.encoder.parameters())
    # bottleneck and fc were missed by the submitted freeze loop
    assert not ae.encoder.fc.weight.requires_grad
    assert not ae.encoder.bottleneck[0].weight.requires_grad
    before = copy.deepcopy(ae.encoder.state_dict())
    ae.train()  # the submitted code called ae.train() every epoch, re-enabling BN updates
    assert not ae.encoder.training
    ae(torch.randn(8, 3, 32, 32))
    for k, v in ae.encoder.state_dict().items():
        assert torch.equal(v, before[k]), f"encoder state changed: {k}"


def test_diffusion_gradient_reaches_encoder_and_decoder_when_unfrozen():
    cfg = _cfg(freeze_encoder=False, decode_denoised=True)
    ae, den = Autoencoder(cfg), TransformerDenoiser(cfg)
    diff = LatentDiffusion(cfg.timesteps, cfg.schedule, "cpu")
    x = torch.randn(8, 3, 32, 32)
    z0, _, skips, _ = ae(x)
    t = diff.sample_t(8, "cpu")
    zt, eps = diff.q_sample(z0, t)
    L_diff = F.mse_loss(den(zt, t), eps)
    L_diff.backward(retain_graph=True)
    assert ae.encoder.fc.weight.grad.abs().sum() > 0, "diffusion loss must shape the latent"
    ae.zero_grad()
    z0_hat = diff.predict_z0(zt, t, den(zt, t))
    F.mse_loss(ae.decode(z0_hat, skips), x).backward()
    assert ae.decoder.fc.weight.grad.abs().sum() > 0, "decode-denoised term must reach the decoder"


def test_latent_norm_prevents_collapse():
    cfg = _cfg(latent_norm="layernorm")
    ae = Autoencoder(cfg)
    with torch.no_grad():
        ae.encoder.fc.weight.mul_(1e-3)
        ae.encoder.fc.bias.zero_()
    z, _, _ = ae.encode(torch.randn(4, 3, 32, 32))
    assert torch.allclose(z.pow(2).mean(1), torch.ones(4), atol=2e-2)


def test_budget_reports_skip_leak():
    full = Autoencoder(_cfg(skip_mode="full")).budget()
    none = Autoencoder(_cfg(skip_mode="none")).budget()
    assert full["skip_values"] == 64 * 32 * 32 + 128 * 16 * 16 + 256 * 8 * 8  # 114,688
    assert none["skip_values"] == 0 and none["decoder_input_values"] == 256


def test_no_skip_decoder_ignores_encoder_features():
    ae = Autoencoder(_cfg(skip_mode="none")).eval()
    x = torch.randn(2, 3, 32, 32)
    z, skips, _ = ae.encode(x)
    garbage = [torch.randn_like(s) for s in skips]
    assert torch.allclose(ae.decode(z, skips), ae.decode(z, garbage))


def test_resolutions_and_bottlenecks():
    for size in (32, 64, 96, 128):
        for bn in ("ae", "vae", "vq"):
            ae = Autoencoder(_cfg(image_size=size, bottleneck=bn))
            _, xr, _, aux = ae(torch.randn(2, 3, size, size))
            assert xr.shape == (2, 3, size, size)


def test_tiled_reconstruction_identity():
    x = torch.rand(1, 3, 70, 50) * 2 - 1
    out = tiled_reconstruct(lambda t: t, x, 32)
    assert torch.allclose(out, x)


def test_train_resume_and_eval():
    from drae.evaluate import evaluate_run
    from drae.train import train
    root = tempfile.mkdtemp()
    try:
        cfg = _cfg(out_root=root, run_name="r", warm_epochs=1, joint_epochs=2)
        train(cfg)
        hist1 = open(os.path.join(cfg.run_dir, "history.csv")).read()
        train(cfg)  # resuming a finished run must not retrain
        assert open(os.path.join(cfg.run_dir, "history.csv")).read() == hist1
        s = evaluate_run(cfg.run_dir)
        assert s["n_test"] == 64 and "psnr_mean" in s
    finally:
        shutil.rmtree(root)
