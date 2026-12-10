"""Aggregate runs across seeds and test whether differences are real.

    python scripts/aggregate.py runs --compare pilot_cifar10_proposed:pilot_cifar10_ae
    python scripts/aggregate.py runs --prefix cifar10_ --latex results_cifar10.tex

Outputs
  aggregate.csv           mean, std, 95% CI (t-distribution) per run_name and metric
  comparisons.csv         for each A:B pair -- per-seed paired t-test, Wilcoxon signed-rank,
                          and a per-image paired bootstrap 95% CI of the mean difference
  <latex file>            booktabs table of mean +/- std (optional)

Answers R1.2 (repeated runs and statistical analysis).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["psnr_mean", "ssim_mean", "msssim_mean", "lpips_mean", "dists_mean", "rfid"]
LOWER_IS_BETTER = {"lpips_mean", "dists_mean", "rfid", "mse_mean"}


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def load(root: str, prefix: str = "") -> pd.DataFrame:
    rows = []
    for f in glob.glob(os.path.join(root, f"{prefix}*", "seed*", "summary.json")):
        s = _flatten(json.load(open(f)))
        s["run_dir"] = os.path.dirname(f)
        rows.append(s)
    if not rows:
        raise SystemExit(f"No summary.json found under {root}/{prefix}*")
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if df[c].dtype.kind in "fi" and c != "seed"]
    out = []
    for name, g in df.groupby("run_name"):
        row = {"run_name": name, "n_seeds": len(g)}
        for c in cols:
            v = g[c].dropna().values
            if len(v) == 0:
                continue
            row[f"{c}"] = v.mean()
            row[f"{c}__std"] = v.std(ddof=1) if len(v) > 1 else np.nan
            row[f"{c}__ci95"] = (stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                                 if len(v) > 1 else np.nan)
        out.append(row)
    return pd.DataFrame(out).sort_values("run_name")


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boots = d[idx].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def compare(df: pd.DataFrame, a: str, b: str) -> list:
    A, B = df[df.run_name == a].set_index("seed"), df[df.run_name == b].set_index("seed")
    seeds = sorted(set(A.index) & set(B.index))
    res = []
    for m in METRICS:
        if m not in A or m not in B or not seeds:
            continue
        x, y = A.loc[seeds, m].astype(float).values, B.loc[seeds, m].astype(float).values
        row = {"A": a, "B": b, "metric": m, "n_seeds": len(seeds),
               "mean_A": x.mean(), "mean_B": y.mean(), "diff_A_minus_B": (x - y).mean()}
        if len(seeds) >= 2:
            row["paired_t_p"] = stats.ttest_rel(x, y).pvalue
            try:
                row["wilcoxon_p"] = stats.wilcoxon(x, y).pvalue  # min p = 0.0625 with 5 seeds
            except ValueError:
                row["wilcoxon_p"] = np.nan
        # per-image paired bootstrap, per-image metrics averaged over shared seeds
        col = m.replace("_mean", "")
        if col != "rfid":
            pa, pb = [], []
            for s in seeds:
                fa, fb = (os.path.join(A.loc[s, "run_dir"], "per_image.csv"),
                          os.path.join(B.loc[s, "run_dir"], "per_image.csv"))
                if os.path.exists(fa) and os.path.exists(fb):
                    pa.append(pd.read_csv(fa)[col].values)
                    pb.append(pd.read_csv(fb)[col].values)
            if pa:
                d, lo, hi = paired_bootstrap(np.mean(pa, 0), np.mean(pb, 0))
                row.update({"per_image_diff": d, "per_image_ci_lo": lo, "per_image_ci_hi": hi})
        res.append(row)
    return res


def to_latex(agg: pd.DataFrame, path: str) -> None:
    names = {"psnr_mean": r"PSNR$\uparrow$", "ssim_mean": r"SSIM$\uparrow$", "msssim_mean": r"MS-SSIM$\uparrow$",
             "lpips_mean": r"LPIPS$\downarrow$", "dists_mean": r"DISTS$\downarrow$", "rfid": r"rFID$\downarrow$"}
    cols = [m for m in METRICS if m in agg]
    lines = [r"\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", r"\toprule",
             "Method & Dec.\\ input values & " + " & ".join(names[c] for c in cols) + r" \\", r"\midrule"]
    for _, r in agg.iterrows():
        cells = []
        for c in cols:
            sd = r.get(f"{c}__std", np.nan)
            cells.append(f"{r[c]:.4f}" + (f" $\\pm$ {sd:.4f}" if np.isfinite(sd) else ""))
        budget = int(r.get("budget.decoder_input_values", np.nan)) if np.isfinite(
            r.get("budget.decoder_input_values", np.nan)) else "--"
        lines.append(f"{r.run_name.replace('_', '-')} & {budget} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default="runs")
    p.add_argument("--prefix", default="")
    p.add_argument("--compare", nargs="*", default=[], metavar="A:B")
    p.add_argument("--latex", default=None)
    p.add_argument("--out", default=".")
    a = p.parse_args()
    df = load(a.root, a.prefix)
    agg = aggregate(df)
    agg.to_csv(os.path.join(a.out, "aggregate.csv"), index=False)
    show = ["run_name", "n_seeds"] + [m for m in METRICS if m in agg]
    print(agg[show].to_string(index=False))
    if a.compare:
        rows = sum((compare(df, *pair.split(":")) for pair in a.compare), [])
        cmp_df = pd.DataFrame(rows)
        cmp_df.to_csv(os.path.join(a.out, "comparisons.csv"), index=False)
        print(cmp_df.to_string(index=False))
    if a.latex:
        to_latex(agg, a.latex)


if __name__ == "__main__":
    main()
