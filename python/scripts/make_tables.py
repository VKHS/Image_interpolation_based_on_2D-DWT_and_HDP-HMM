"""Fill the result tables of the documentation from results/*.csv and paper_results/*.csv.

Every table lives between markers in a markdown file:
    <!-- BEGIN:name -->  ...generated...  <!-- END:name -->
Run from the repository root after run_experiments.py:
    python python/scripts/make_tables.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
PAPER = ROOT / "paper_results"
TARGETS = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))

LABEL = {"nearest": "Nearest", "bilinear": "Bilinear", "bicubic": "Bicubic", "lanczos3": "Lanczos-3",
         "wzp_db8": "WZP, Daub-8 (no symmetrisation)", "wzp_db8sym": "Daub-8 start (WZP)",
         "proposed": "**Proposed (2D-DWT + HDP-HMM)**"}
ORDER = ["nearest", "bilinear", "bicubic", "lanczos3", "wzp_db8", "wzp_db8sym", "proposed"]


def md(df: pd.DataFrame, floatfmt: dict | None = None, index: bool = True) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    head = ([df.index.name or ""] if index else []) + [str(c) for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for i in range(len(df)):
        cells = [str(df.index[i])] if index else []
        for c in cols:
            v = df[c].iloc[i]                      # column dtype is kept (no row up-casting)
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.get(c, "{:.2f}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bold_best(df: pd.DataFrame, fmt: str, higher: bool = True) -> pd.DataFrame:
    out = df.copy().astype(object)
    for i, row in df.iterrows():
        best = row.max() if higher else row.min()
        for c in df.columns:
            s = fmt.format(row[c])
            out.loc[i, c] = f"**{s}**" if np.isclose(row[c], best) else s
    return out


def tables() -> dict:
    T = {}
    df = pd.read_csv(RES / "main_results.csv")
    mean = df.groupby("method")[["PSNR", "SSIM", "FSIM", "EPSNR", "EPSNR_LH", "EPSNR_HL", "EPSNR_HH",
                                  "seconds"]].mean().loc[ORDER]
    mean["seconds"] *= 1000
    mean.index = [LABEL[m] for m in mean.index]
    mean.index.name = "Method (mean over 16 images)"
    mean.columns = ["PSNR (dB)", "SSIM", "FSIM", "EPSNR (dB)", "EPSNR LH₀", "EPSNR HL₀", "EPSNR HH₀", "ms / image"]
    T["main_mean"] = md(mean, {"SSIM": "{:.4f}", "FSIM": "{:.4f}", "ms / image": "{:.0f}"})
    short = {"bicubic": "Bicubic", "lanczos3": "Lanczos-3", "wzp_db8sym": "Daub-8 start", "proposed": "Proposed"}
    for metric, fmt in (("PSNR", "{:.2f}"), ("SSIM", "{:.4f}"), ("FSIM", "{:.4f}"), ("EPSNR", "{:.2f}")):
        piv = df.pivot_table(index="image", columns="method", values=metric)[list(short)]
        piv.columns = [short[c] for c in piv.columns]
        piv.loc["**mean**"] = piv.mean()
        piv.index.name = "Image"
        T[f"per_image_{metric}"] = md(bold_best(piv, fmt), index=True)
    sub = df[df.method.isin(["bicubic", "wzp_db8sym", "proposed"])].pivot_table(
        index="image", columns="method", values=["EPSNR_LH", "EPSNR_HL", "EPSNR_HH"])
    cols = []
    for band in ("EPSNR_LH", "EPSNR_HL", "EPSNR_HH"):
        for m in ("bicubic", "wzp_db8sym", "proposed"):
            cols.append((band, m))
    sub = sub[cols]
    sub.columns = [f"{b.split('_')[1]}₀ {short[m]}" for b, m in cols]
    sub.loc["**mean**"] = sub.mean()
    sub.index.name = "Image"
    T["subband_epsnr"] = md(sub)
    # ablation
    ab = pd.read_csv(RES / "ablation.csv")
    am = ab.groupby("variant")[["PSNR", "SSIM", "EPSNR", "EPSNR_LH", "EPSNR_HL", "EPSNR_HH"]].mean()
    key = lambda s: (int(re.match(r"A(\d+)", s).group(1)), s)
    am = am.loc[sorted(am.index, key=key)]
    base = am.loc["A2 Daub-8 symmetrised (start)", "PSNR"]
    am.insert(1, "ΔPSNR vs A2", am["PSNR"] - base)
    am.index.name = "Variant"
    am.columns = ["PSNR (dB)", "ΔPSNR vs A2", "SSIM", "EPSNR", "EPSNR LH₀", "EPSNR HL₀", "EPSNR HH₀"]
    T["ablation"] = md(am, {"ΔPSNR vs A2": "{:+.3f}", "SSIM": "{:.4f}", "PSNR (dB)": "{:.3f}"})
    # gallery size
    gpath = RES / "gallery_size.csv"
    if gpath.exists():
        g = pd.read_csv(gpath)
        per = g.groupby(["learner", "J", "seed"]).agg(PSNR=("PSNR", "mean"), t=("train_seconds", "mean"),
                                                       K=("n_states", "mean")).reset_index()
        agg = per.groupby(["J", "learner"]).agg(PSNR=("PSNR", "mean"), sd=("PSNR", "std"), t=("t", "mean"),
                                                K=("K", "mean")).reset_index()
        piv = agg.pivot(index="J", columns="learner", values="PSNR")
        sdp = agg.pivot(index="J", columns="learner", values="sd")
        tt = agg.pivot(index="J", columns="learner", values="t")
        kk = agg.pivot(index="J", columns="learner", values="K")
        out = pd.DataFrame(index=piv.index)
        for lrn, short_l in (("HDP-HMM", "HDP-HMM"), ("HDP-HMM, equal pair weights", "HDP-HMM, equal weights"),
                             ("least squares", "least squares")):
            out[f"{short_l}: PSNR (± s.d.)"] = [f"{p:.3f} ± {s:.3f}" for p, s in zip(piv[lrn], sdp[lrn])]
        out["HDP-HMM: occupied states"] = [f"{v:.1f}" for v in kk["HDP-HMM"]]
        out["HDP-HMM: time (s)"] = [f"{v:.1f}" for v in tt["HDP-HMM"]]
        out["least squares: time (s)"] = [f"{v:.1f}" for v in tt["least squares"]]
        out.index.name = "Gallery size J"
        T["gallery"] = md(out)
    # sweeps
    spath = RES / "sweeps.csv"
    if spath.exists():
        s = pd.read_csv(spath)
        a = s.groupby("final_sweeps").agg(PSNR=("PSNR", "mean"), t=("train_seconds", "mean"),
                                          K=("n_states", "mean"))
        a.index.name = "Posterior sweeps in the last cycle"
        a.columns = ["mean PSNR (dB)", "filter-learning time (s)", "occupied states"]
        T["sweeps"] = md(a, {"mean PSNR (dB)": "{:.4f}", "filter-learning time (s)": "{:.1f}",
                             "occupied states": "{:.1f}"})
    # degradation
    d = pd.read_csv(RES / "degradation.csv")
    dm = d.groupby(["test_degradation", "method"]).PSNR.mean().unstack()
    dm = dm[["bicubic interpolation", "Daub-8 start", "learned on bicubic pairs", "learned on average pairs"]]
    dm.index = ["test LR = bicubic ↓2" if i == "bicubic" else "test LR = 2×2 average" for i in dm.index]
    dm.index.name = "Test degradation"
    T["degradation"] = md(bold_best(dm, "{:.3f}"))
    # paper tables (published values)
    p2 = pd.read_csv(PAPER / "table2_psnr_ssim_fsim.csv")
    pm = p2.groupby("method")[["PSNR", "SSIM", "FSIM"]].mean()
    order = ["NEDI", "LAZA", "DFDF", "ICBI", "INEDI", "RLLR", "IGBLP", "EGTSA", "HBE", "ACTB", "EBMS", "IGCB", "Proposed"]
    pm = pm.loc[order]
    wins = p2.loc[p2.groupby("image").PSNR.idxmax()].method.value_counts()
    pm["images with best PSNR"] = [int(wins.get(m, 0)) for m in pm.index]
    pm.index.name = "Method (paper, Table 2, mean of 18 images)"
    T["paper_table2"] = md(pm, {"SSIM": "{:.4f}", "FSIM": "{:.4f}", "PSNR": "{:.2f}"})
    p5 = pd.read_csv(PAPER / "table5_gallery_size.csv")
    p6 = pd.read_csv(PAPER / "table6_learning_time.csv")
    g5 = p5.groupby(["gallery", "n_pairs"])[["PSNR", "SSIM"]].mean()
    g6 = p6.groupby(["gallery", "n_pairs"]).seconds.mean() / 60.0
    g = g5.join(g6.rename("learning time (min)")).reset_index().set_index("gallery")
    g.index.name = "Gallery (paper, Tables 5–6, mean of 18 images)"
    T["paper_table56"] = md(g, {"PSNR": "{:.3f}", "SSIM": "{:.4f}", "learning time (min)": "{:.1f}"})
    p4 = pd.read_csv(PAPER / "table4_runtime_seconds.csv").groupby("method").seconds.mean().loc[order]
    col4 = "mean time per image (s), as published (MATLAB 2018, Intel Core i3 2.0 GHz)"
    T["paper_table4"] = md(pd.DataFrame({col4: p4}).rename_axis("Method"), {col4: "{:.1f}"})
    return T


def fill(path: Path, T: dict) -> bool:
    text = path.read_text(encoding="utf-8")
    new = text
    for name, table in T.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->)(.*?)(<!-- END:{name} -->)", re.S)
        new = pat.sub(lambda m: f"{m.group(1)}\n{table}\n{m.group(3)}", new)
    if new != text:
        path.write_text(new, encoding="utf-8")
        return True
    return False


if __name__ == "__main__":
    T = tables()
    for p in TARGETS:
        if p.exists() and fill(p, T):
            print("filled", p.relative_to(ROOT))
