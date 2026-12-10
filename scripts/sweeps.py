"""Experiment grids for the resubmission, written as one command per job.

    python scripts/sweeps.py pilot                 # print the pilot commands
    python scripts/sweeps.py main > jobs_main.txt  # one line per Run:AI job
    python scripts/sweeps.py pilot --run           # run sequentially on this machine

Groups and the reviewer concerns they answer:
  pilot       does diffusion now change reconstruction? (go/no-go before the big grid)
  main        R1.1/R2.3 more datasets, R1.2 five seeds, R1.3/R2.4 matched baselines
  ablations   R1.5 latent dim, timesteps, transformer depth, dynamic vs fixed lambda,
              encoder freezing, plus skip connections, latent norm and decode-denoised
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
from typing import Dict, List

DATASETS = {
    "cifar10": "configs/cifar10.yaml",
    "stl10": "configs/stl10.yaml",
    "celeba64": "configs/celeba64.yaml",
    "div2k128": "configs/div2k128.yaml",
}

NO_DIFF = {"use_diffusion": False, "decode_denoised": False}

# Methods compared in the main table. Everything shares the same backbone and
# latent size, so differences come from the bottleneck / regulariser only.
METHODS: Dict[str, Dict] = {
    "proposed": {},
    "ae": NO_DIFF,                                            # plain AE, same budget
    "vae": {**NO_DIFF, "bottleneck": "vae"},
    "vq": {**NO_DIFF, "bottleneck": "vq"},
    "proposed_skips": {"skip_mode": "full"},                  # upper reference, not a bottleneck
    "submitted": {"skip_mode": "full", "freeze_encoder": True, "latent_norm": "none",
                  "decode_denoised": False},                  # the original design, bug-fixed
    "submitted_nodiff": {"skip_mode": "full", "freeze_encoder": True, "latent_norm": "none",
                         **NO_DIFF},
}

ABLATIONS: Dict[str, List[Dict]] = {
    "latent_dim": [{"latent_dim": d} for d in (64, 128, 256, 512)],
    "timesteps": [{"timesteps": T} for T in (10, 50, 100, 1000)],
    "den_layers": [{"den_layers": L} for L in (1, 2, 4, 8)],
    "lambda": [{"lambda_mode": "dynamic"}] + [{"lambda_mode": "fixed", "lambda_fixed": v} for v in (0.1, 1.0, 10.0)],
    "freeze": [{"freeze_encoder": f} for f in (False, True)],
    "decode_denoised": [{"decode_denoised": f} for f in (True, False)],
    "latent_norm": [{"latent_norm": n} for n in ("layernorm", "l2", "none")],
    "schedule": [{"schedule": s} for s in ("cosine", "linear")],
    "skips": [{"skip_mode": s} for s in ("none", "full")],
}


def _fmt(v) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


def _name(base: str, ov: Dict) -> str:
    return base + "".join(f"__{k}-{_fmt(v)}" for k, v in ov.items())


def cmd(cfg_file: str, run_name: str, seed: int, ov: Dict) -> str:
    sets = [f"run_name={run_name}", f"seed={seed}"] + [f"{k}={_fmt(v)}" for k, v in ov.items()]
    return f"python -m drae.train --config {cfg_file} --set " + " ".join(sets)


def pilot() -> List[str]:
    f = DATASETS["cifar10"]
    out = []
    for seed in (0, 1):
        for m in ("proposed", "ae", "submitted", "submitted_nodiff"):
            out.append(cmd(f, f"pilot_cifar10_{m}", seed, METHODS[m]))
    return out


def main_grid(datasets=None, seeds=range(5)) -> List[str]:
    out = []
    for ds in datasets or DATASETS:
        for m, ov in METHODS.items():
            if ds == "div2k128" and m.startswith("submitted"):
                continue  # the submitted design was CIFAR-only
            for seed in seeds:
                out.append(cmd(DATASETS[ds], f"{ds}_{m}", seed, ov))
    return out


def ablation_grid(seeds=range(3)) -> List[str]:
    out = []
    for group, variants in ABLATIONS.items():
        for ov in variants:
            for seed in seeds:
                out.append(cmd(DATASETS["cifar10"], _name(f"abl_{group}", ov), seed, ov))
        # matched no-diffusion controls for the latent-size sweep
        if group == "latent_dim":
            for ov in variants:
                for seed in seeds:
                    o = {**ov, **NO_DIFF}
                    out.append(cmd(DATASETS["cifar10"], _name("abl_latent_dim_nodiff", ov), seed, o))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["pilot", "main", "ablations", "all"])
    p.add_argument("--run", action="store_true", help="run sequentially here instead of printing")
    p.add_argument("--args-only", action="store_true",
                   help="print only the arguments, for: bash runai/job.sh <args>")
    a = p.parse_args()
    jobs = {"pilot": pilot, "main": main_grid, "ablations": ablation_grid}
    cmds = sum((jobs[g]() for g in (jobs if a.group == "all" else [a.group])), [])
    for c in cmds:
        if a.run:
            print(">>", c, flush=True)
            subprocess.run(shlex.split(c), check=True)
        elif a.args_only:
            print(c.split("drae.train ", 1)[1])
        else:
            print(c)


if __name__ == "__main__":
    main()
