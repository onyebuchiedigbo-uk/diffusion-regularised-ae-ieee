# Revised pipeline for the IEEE Access resubmission (Access-2026-32303)

The code as submitted is preserved unchanged in `legacy_submitted/`. Everything
new lives in `drae/` (library), `configs/` (one YAML per dataset), `scripts/`
(sweeps, statistics, figures, external reference) and `tests/`.

## 1. Anomalies found in the submitted code and how they are fixed

| # | Anomaly in the submitted code | Effect on the paper | Fix |
|---|---|---|---|
| A1 | U-Net skips pass ~114,688 encoder activations to the decoder, including the **full-resolution** 64x32x32 map (`models.py`: `s1` is taken before pooling; the paper says 16x16) | The 256-d latent was not a bottleneck; this explains PSNR 45 dB and makes Table 1 unfair against true-bottleneck baselines | `skip_mode: none` by default; `full` kept as a labelled upper reference; every run reports its **information budget** (`budget.*` in `summary.json`) |
| A2 | Decoder always decodes the clean latent; the diffusion loss only trains the denoiser and (via A3) two encoder layers | Diffusion had almost no route to change reconstruction (Table 2: ~0.002 dB) | Encoder trained jointly by default (`freeze_encoder: false`) so the diffusion loss shapes the latent; new **decode-denoised** term trains the decoder to reconstruct from the denoiser's estimate of z0 (`decode_denoised`, `mu_dd`) |
| A3 | Freeze loop matched names starting with `enc`, missing `bottleneck` and `fc_enc` | Paper's "encoder frozen" was untrue | Encoder is one submodule; `freeze_encoder()` freezes all of it (tested) |
| A4 | `ae.train()` each epoch re-enabled BatchNorm updates in the "frozen" encoder | Paper's "BN statistics frozen" was untrue | `Autoencoder.train()` keeps a frozen encoder in eval mode (tested) |
| A5 | Nothing stopped the latent shrinking to make noise prediction trivially easy | Possible degenerate regulariser | `latent_norm: layernorm` (or `l2`); latent norm is logged (`z_norm`) |
| A6 | Monitoring on the test set | Test set used during development | Fixed train/val split (`val_fraction`, `split_seed`); test set only for final numbers |
| A7 | rFID on 5,000 images while the paper said all 10,000 | Text/code mismatch | `fid_n: -1` = full test set; count stored as `rfid_n` |
| A8 | Gradient norms logged from the last batch only | Noisy Fig. 4(e) | Epoch means |
| A9 | `run.sh` passed `--config`, which no script read | Config file had no effect | Real config system (`--config` + `--set key=value`), resolved config saved per run |
| A10 | Ablation baselines copied from other papers' tables | Not comparable protocols | All baselines (AE, VAE, VQ-VAE) retrained on the same backbone, data, budget and metrics; SD-VAE evaluated as an external reference |

Run `python -m pytest -q tests` to check A1, A3, A4, A5 and the gradient paths.

## 2. Reviewer concerns -> experiments

| Concern | Where it is answered |
|---|---|
| R1.1, R2.3 more / newer datasets | `configs/stl10.yaml` (96 px), `celeba64.yaml`, `div2k128.yaml` (tested on full Kodak images, tiled) |
| R1.2 too-good results, seeds, statistics | 5 seeds per method; `scripts/aggregate.py` -> mean, std, 95% CI, paired t-test, Wilcoxon, per-image paired bootstrap CI |
| R1.3, R2.4 newer baselines | `scripts/sweeps.py` METHODS (AE / VAE / VQ-VAE at matched budget) + `scripts/eval_sdvae.py` |
| R1.4, R2.6 computational cost | `summary.json -> profile` (params, GFLOPs, latency bs1/bs256, inference memory) and `train` (training time, peak training memory) |
| R1.5 ablations | `python scripts/sweeps.py ablations` (latent dim, timesteps, transformer depth, dynamic vs fixed lambda, freezing, decode-denoised, latent norm, schedule, skips) |
| R1.6 same-image qualitative comparison | `scripts/make_figures.py compare` (identical test indices for every method, error maps with a shared colour bar) |
| R2.5 more metrics | MS-SSIM and DISTS added to PSNR, SSIM, LPIPS, rFID; bits per pixel / decoder-input values |
| R2.7 unclear Figs 5 and 9 | Vector PDF + 300-dpi PNG; Fig. 5 error maps now visible (colour bar); Fig. 9 needs no skip blending |
| R1.7, R1.8 limitations, deployment | Paper text (budget table supports the discussion) |

## 3. Running on the RGU DGX

```bash
# one-off setup on persistent storage (keeps the MARL work untouched)
export PERSIST=/home/local/data/vincent
mkdir -p $PERSIST/drae/{data,runs,logs} && cd $PERSIST/drae
git clone -b revision https://github.com/onyebuchiedigbo-uk/diffusion-regularised-ae-ieee.git
source /opt/conda/etc/profile.d/conda.sh
conda create -y -p $PERSIST/drae/env python=3.11
conda activate $PERSIST/drae/env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118   # match the DGX driver
pip install -r diffusion-regularised-ae-ieee/requirements.txt
cd diffusion-regularised-ae-ieee && python -m pytest -q tests      # ~1 min, CPU is fine
DATA=$PERSIST/drae/data bash scripts/download_data.sh                # DIV2K + Kodak
```

Each job (one line of a sweep) is run through the entrypoint, which activates
the environment and writes runs and logs to persistent storage:

```bash
bash runai/job.sh --config configs/cifar10.yaml --set run_name=pilot_cifar10_proposed seed=0
```

Submit it with the same Run:AI command you used for the MARL jobs, replacing
the command with the line above. Jobs checkpoint every epoch; resubmitting the
same command after pre-emption resumes automatically.

## 4. Order of work

1. **Pilot (go / no-go), CIFAR-10, 2 seeds, 8 jobs**
   ```bash
   python scripts/sweeps.py pilot --args-only > jobs_pilot.txt
   python scripts/aggregate.py $PERSIST/drae/runs --prefix pilot_ \
       --compare pilot_cifar10_proposed:pilot_cifar10_ae pilot_cifar10_submitted:pilot_cifar10_submitted_nodiff
   ```
   Proceed only if the proposed model differs from the plain AE beyond seed noise
   (non-overlapping per-image bootstrap CI on PSNR / LPIPS and a consistent sign of the
   rFID difference across seeds). If it does not, discuss reframing before the big grid.
2. **Main grid** (130 jobs): `python scripts/sweeps.py main --args-only > jobs_main.txt`
3. **Ablations** (93 jobs, CIFAR-10, 3 seeds): `python scripts/sweeps.py ablations --args-only`
4. **External reference**: `python scripts/eval_sdvae.py --config configs/cifar10.yaml --out $PERSIST/drae/runs/ref_sdvae_cifar10/seed0`
5. **Tables and figures**: `scripts/aggregate.py ... --latex`, `scripts/make_figures.py compare|curves|interp`
