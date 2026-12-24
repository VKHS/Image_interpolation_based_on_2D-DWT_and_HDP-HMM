"""Fill the result tables of the documentation from results/*.csv and paper_results/*.csv.

Every table lives between markers in a markdown file:
    <!-- BEGIN:name -->  ...generated...  <!-- END:name -->
Run from the repository root after run_experiments.py:
    python python/scripts/make_tables.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "python" / "scripts")]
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


INF = RES / "inference"
INF_ORDER = ["exact", "exact-hdp", "exact-hdp-fixed", "gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam",
             "split-merge", "em", "em-k12", "hard-em", "sva", "sva-exact", "vb", "svi", "memo-vb"]
INF_LABEL = {"exact": "exact · weak limit", "exact-hdp": "exact · HDP", "exact-hdp-fixed": "exact · HDP, α = γ = 1",
             "gibbs-repo": "`gibbs-repo`", "gibbs-ffbs": "`gibbs-ffbs`", "pgibbs": "`pgibbs`",
             "gibbs-da": "`gibbs-da`", "beam": "`beam`", "split-merge": "`split-merge`", "em": "`em` (BIC)",
             "em-k12": "`em-k12`", "hard-em": "`hard-em` (ICL)", "sva": "`sva`", "sva-exact": "`sva-exact`",
             "vb": "`vb`", "svi": "`svi`", "memo-vb": "`memo-vb`"}
INF_REF = {"gibbs-repo": "exact · weak limit", "gibbs-ffbs": "exact · weak limit", "pgibbs": "exact · weak limit",
           "gibbs-da": "exact · HDP", "beam": "exact · HDP", "split-merge": "exact · HDP",
           "vb": "exact · HDP, α=γ=1", "svi": "exact · HDP, α=γ=1", "memo-vb": "exact · HDP, α=γ=1"}


def inference_tables() -> dict:
    T = {}
    if not (INF / "pilot_runs.csv").exists():
        return T
    pr = pd.read_csv(INF / "pilot_runs.csv")
    im = pd.read_csv(INF / "pilot_images.csv")
    piv = im.pivot_table(index="engine", columns="image", values="PSNR")
    dps = piv.sub(piv.loc["exact"], axis=1)
    approx = INF_ORDER[3:]
    rows = []
    for e in approx:
        d = pr[pr.engine == e].set_index("fold")
        r = {"Engine": INF_LABEL[e], "compared with": INF_REF.get(e, "exact · weak limit")}
        for f in ("A", "B", "C", "D", "S"):
            r[f"TV fold {f}"] = d.loc[f, "tv_partition"]
        r["max \\|Δa\\| / s.d."] = float(np.max([np.max(np.abs(d.loc[f, [f"a{t}" for t in range(1, 8)]].values
                                                          - pr[(pr.fold == f) & (pr.engine == "exact")][[f"a{t}" for t in range(1, 8)]].values[0])
                                                   / pr[(pr.fold == f) & (pr.engine == "exact")][[f"sd{t}" for t in range(1, 8)]].values[0])
                                            for f in d.index]))
        r["mean \\|ΔPSNR\\| (dB)"] = float(np.mean(np.abs(dps.loc[e].values)))
        r["max \\|ΔPSNR\\| (dB)"] = float(np.max(np.abs(dps.loc[e].values)))
        r["median time (s)"] = float(d.seconds.median())
        rows.append(r)
    df = pd.DataFrame(rows).set_index("Engine")
    fmt = {c: "{:.3f}" for c in df.columns if c.startswith("TV")}
    fmt.update({"max \\|Δa\\| / s.d.": "{:.2f}", "mean \\|ΔPSNR\\| (dB)": "{:.4f}", "max \\|ΔPSNR\\| (dB)": "{:.4f}",
                "median time (s)": "{:.2f}"})
    T["inf_pilot"] = md(df, fmt)
    ex = pr[pr.engine.isin(["exact", "exact-hdp", "exact-hdp-fixed"])]
    tab = ex.pivot_table(index="engine", columns="fold", values="p_tie67").reindex(["exact", "exact-hdp", "exact-hdp-fixed"])
    tab.index = [INF_LABEL[i] for i in tab.index]
    tab.index.name = "P(bins 6, 7 tied \\| Y)"
    tab.columns = [f"fold {c}" for c in tab.columns]
    ev = ex.pivot_table(index="engine", columns="fold", values="log_evidence").reindex(["exact", "exact-hdp", "exact-hdp-fixed"])
    for c, f in zip(tab.columns, ev.columns):
        tab[c] = [f"{p:.3f} (log p(Y) = {v:.2f})" for p, v in zip(tab[c], ev[f])]
    T["inf_exact_folds"] = md(tab)
    # per image
    pred = pd.read_csv(INF / "pilot_predictive.csv")
    conv = ["gibbs-repo", "gibbs-da", "split-merge", "exact-hdp", "exact-hdp-fixed"]
    out = []
    for _, r in pred.iterrows():
        n = r.image
        out.append({"Image (fold)": f"{n} ({r.fold})", "PSNR, exact posterior-mean filter": piv.loc["exact", n],
                    "posterior 5–95 % PSNR": f"{r.q05:.3f} – {r.q95:.3f}",
                    "Daub-8 start": piv.loc["daub8-start", n],
                    "max \\|Δ\\|, collapsed samplers & exact variants": float(np.max(np.abs(dps.loc[conv, n].values))),
                    "max \\|Δ\\|, point & variational": float(np.max(np.abs(dps.loc[["em", "em-k12", "hard-em", "sva",
                                                                                     "sva-exact", "vb", "svi",
                                                                                     "memo-vb"], n].values))),
                    "Δ beam": dps.loc["beam", n] if abs(dps.loc["beam", n]) >= 5e-4 else 0.0})
    od = pd.DataFrame(out).set_index("Image (fold)")
    T["inf_images"] = md(od, {"PSNR, exact posterior-mean filter": "{:.3f}", "Daub-8 start": "{:.3f}",
                              "max \\|Δ\\|, collapsed samplers & exact variants": "{:.4f}",
                              "max \\|Δ\\|, point & variational": "{:.4f}", "Δ beam": "{:+.3f}"}).replace("+0.000", "0.000")
    if (INF / "synthetic_runs.csv").exists():
        sy = pd.read_csv(INF / "synthetic_runs.csv")
        rows = []
        for e in INF_ORDER:
            d = sy[sy.engine == e]
            r = {"Engine": INF_LABEL[e]}
            for sc in ("S1", "S2", "S3"):
                ds = d[d.scenario == sc]
                r[f"{sc}: TV"] = ds.tv_partition.median() if e in approx else np.nan
                r[f"{sc}: ARI"] = ds.ari_map.mean()
            s4 = d[d.scenario == "S4"]
            r["S4: P(true)"] = s4.p_true.mean()
            r["S4: cover 50 %"] = s4.cover50.mean()
            r["S4: cover 90 %"] = s4.cover90.mean()
            r["median time (s)"] = d.seconds.median()
            rows.append(r)
        df = pd.DataFrame(rows).set_index("Engine")
        fmt = {c: "{:.3f}" for c in df.columns}
        fmt["median time (s)"] = "{:.2f}"
        T["inf_synthetic"] = md(df, fmt).replace("| nan |", "| — |").replace(" nan |", " — |")
    if (INF / "mixing.csv").exists():
        mc = pd.read_csv(INF / "mixing.csv")
        rows = []
        for (prob, e), d in mc.groupby(["problem", "engine"], sort=False):
            d = d.set_index("quantity")
            rows.append({"Problem": prob, "Sampler": INF_LABEL[e], "ms / sweep": d.ms_per_sweep.iloc[0],
                         "ESS/s states": d.loc["n_states", "ess_per_s"], "ESS/s α": d.loc["alpha", "ess_per_s"],
                         "ESS/s γ": d.loc["gamma", "ess_per_s"], "ESS/s log density": d.loc["logp", "ess_per_s"],
                         "max split R̂": float(np.nanmax(d.rhat.values)), "TV after 3000 sweeps": d.tv_final.iloc[0]})
        df = pd.DataFrame(rows).set_index("Problem")
        T["inf_mixing"] = md(df, {"ms / sweep": "{:.2f}", "ESS/s states": "{:.0f}", "ESS/s α": "{:.0f}",
                                  "ESS/s γ": "{:.0f}", "ESS/s log density": "{:.0f}", "max split R̂": "{:.3f}",
                                  "TV after 3000 sweeps": "{:.3f}"}).replace("| nan |", "| — |")
    if (INF / "bank_runs.csv").exists():
        br = pd.read_csv(INF / "bank_runs.csv")
        bi = pd.read_csv(INF / "bank_images.csv")
        sel = ["exact", "gibbs-repo", "split-merge", "beam", "em", "em-k12", "sva-exact", "vb", "memo-vb"]
        ps = bi.groupby(["J", "engine"]).PSNR.mean().unstack()[sel]
        ns = br.pivot_table(index="J", columns="engine", values="n_states_mean")[sel]
        tab = pd.DataFrame(index=ps.index)
        for e in sel:
            tab[INF_LABEL[e]] = [f"{p:.3f} ({k:.1f})" for p, k in zip(ps[e], ns[e])]
        tab.index.name = "J"
        T["inf_bank"] = md(tab)
    if (INF / "synthfold_runs.csv").exists():
        T.update(synthetic_fold_tables(approx))
    if (INF / "synthetic_images.csv").exists():
        T["inf_synthetic_images"] = synthetic_image_table()
    return T


SFOLDS = ["DL", "FN", "BL", "CH", "MX"]
SFOLD_LABEL = {"DL": "dead leaves", "FN": "fractal noise", "BL": "blobs", "CH": "charts", "MX": "mixed"}
CONVERGED_REF = ["gibbs-repo", "gibbs-da", "split-merge", "exact-hdp", "exact-hdp-fixed"]
POINT_VAR = ["em", "em-k12", "hard-em", "sva", "sva-exact", "vb", "svi", "memo-vb"]


def _part(p: str) -> str:
    return str(p).replace("|", "\\|")


def synthetic_fold_tables(approx) -> dict:
    sr = pd.read_csv(INF / "synthfold_runs.csv")
    si = pd.read_csv(INF / "synthfold_images.csv")
    sp = pd.read_csv(INF / "synthfold_predictive.csv")
    P = si.pivot_table(index="engine", columns="image", values="PSNR")
    D = P.sub(P.loc["exact"], axis=1)
    rows = []
    for f in SFOLDS:
        d = sr[sr.fold == f].set_index("engine")
        ex = d.loc["exact"]
        names = list(sp[sp.fold == f].image)
        ok = [e for e in approx if d.loc[e, "tv_partition"] < 0.05]
        far = [e for e in approx if d.loc[e, "tv_partition"] >= 0.05]
        rows.append({"Synthetic fold": f"{f} · {SFOLD_LABEL[f]}", "exact MAP partition": _part(ex.map_partition),
                     "P(MAP)": ex.p_map, "E[#states]": ex.n_states_mean,
                     "P(bins 6, 7 tied)": ex.p_tie67, "within TV 0.05": len(ok),
                     "their max \\|ΔPSNR\\| (dB)": float(np.max(np.abs(D.loc[ok, names].values))),
                     "further from their target (TV)": ", ".join(f"{INF_LABEL[e]} ({d.loc[e, 'tv_partition']:.2f})"
                                                                for e in far) or "—"})
    T = {"inf_synthfolds": md(pd.DataFrame(rows).set_index("Synthetic fold"),
                              {"P(MAP)": "{:.3f}", "E[#states]": "{:.2f}", "P(bins 6, 7 tied)": "{:.3f}",
                               "their max \\|ΔPSNR\\| (dB)": "{:.4f}"})}
    rows = []
    for _, r in sp.iterrows():
        n = r.image
        rows.append({"Image (fold)": f"{n} ({r.fold})", "natural gallery (fold S)": P.loc["natural-S", n],
                     "own synthetic gallery": P.loc["exact", n],
                     "difference": P.loc["exact", n] - P.loc["natural-S", n],
                     "Daub-8 start": P.loc["daub8-start", n], "posterior 5–95 % PSNR": f"{r.q05:.3f} – {r.q95:.3f}",
                     "max \\|Δ\\|, collapsed & exact": float(np.max(np.abs(D.loc[CONVERGED_REF, n].values))),
                     "max \\|Δ\\|, point & variational": float(np.max(np.abs(D.loc[POINT_VAR, n].values))),
                     "Δ beam": D.loc["beam", n] if abs(D.loc["beam", n]) >= 5e-4 else 0.0})
    T["inf_synthfold_images"] = md(pd.DataFrame(rows).set_index("Image (fold)"),
                                   {"natural gallery (fold S)": "{:.3f}", "own synthetic gallery": "{:.3f}",
                                    "difference": "{:+.3f}", "Daub-8 start": "{:.3f}",
                                    "max \\|Δ\\|, collapsed & exact": "{:.4f}",
                                    "max \\|Δ\\|, point & variational": "{:.4f}",
                                    "Δ beam": "{:+.3f}"}).replace("+0.000", "0.000")
    return T


def synthetic_image_table() -> str:
    im = pd.read_csv(INF / "synthetic_images.csv")
    cap = 80.0
    im["pto"] = np.minimum(im.psnr_to_true_output.replace(np.inf, cap), cap)
    per = im.groupby(["scenario", "J", "rep", "engine"]).agg(pto=("pto", "median"), dps=("dpsnr", "mean")).reset_index()
    rows = []
    for e in INF_ORDER:
        d = per[per.engine == e]
        r = {"Engine": INF_LABEL[e]}
        for sc in ("S1", "S2", "S3", "S4"):
            ds = d[d.scenario == sc]
            r[f"{sc}: PSNR to the true-filter output"] = ds.pto.median()
        for sc in ("S1", "S2", "S3", "S4"):
            ds = d[d.scenario == sc]
            r[f"{sc}: ΔPSNR"] = ds.dps.median()
        rows.append(r)
    fmt = {f"{sc}: PSNR to the true-filter output": "{:.1f}" for sc in ("S1", "S2", "S3", "S4")}
    fmt.update({f"{sc}: ΔPSNR": "{:+.3f}" for sc in ("S1", "S2", "S3", "S4")})
    return md(pd.DataFrame(rows).set_index("Engine"), fmt).replace("+0.000", "0.000").replace("-0.000", "0.000")


# ----------------------------------------------------------- the stochastic-process study (docs/16-18)
STO = RES / "stochastic"
PROCESS = {"persistent": "persistent", "switching": "fast switching", "cyclic": "cyclic, two states alike", "rare": "rare state",
           "overlap": "overlapping states", "many": "eight states", "transient": "left to right", "drift": "drifting transitions",
           "semimarkov": "semi-Markov dwell times", "heavytail": "heavy-tailed noise", "arnoise": "autocorrelated noise",
           "hdp": "drawn from the HDP"}
SAMPLER = {"blocked": "blocked", "single-site": "single-site", "sticky": "sticky", "direct": "direct assignment", "beam": "beam"}


def half95(x) -> float:
    """Half-width of the 95 % t interval of the mean."""
    from scipy.stats import t
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else np.nan


def pm(x, fmt="{:.1f}") -> str:
    x = np.asarray(x, float)
    return f"{fmt.format(np.nanmean(x))} ± {fmt.format(half95(x))}"


def signed(x, fmt="{:+.1f}") -> str:
    return (f"{fmt.format(np.nanmean(x))} ± {fmt.format(half95(x)).lstrip('+')}").replace("-", "−")


def stochastic_tables() -> dict:
    T: dict = {}
    have = lambda *n: all((STO / f"{k}.csv").exists() for k in n)
    csv = lambda n, **k: pd.read_csv(STO / f"{n}.csv", **k)

    if have("validation_exact", "validation_sbc"):
        d, b = csv("validation_exact"), csv("validation_sbc")
        rows = []
        for s, name in SAMPLER.items():
            g, q = d[d.sampler == s], b[b.sampler == s]
            low = q.groupby("sweeps_apart").p_value.min()
            show = lambda v: "—" if v is None else f"{v:.3f}" if v >= 0.0005 else power(v)
            rows.append({"Sampler": name, "target": {"sticky": "sticky weak limit"}.get(s, g.target.iloc[0]),
                         "TV to the exact law": " / ".join(f"{v:.3f}" for v in g.tv_to_exact),
                         "TV of as many independent draws": " / ".join(f"{v:.3f}" for v in g.tv_of_iid_draws),
                         "E[states], sampled − exact": " / ".join(f"{v:+.4f}".replace("-", "−") for v in g.states_mean - g.states_exact),
                         "largest \\|z\\|": f"{g.z_score.abs().max():.1f}", "calibration tests": int((q.sweeps_apart == 100).sum()),
                         "smallest p-value, draws 20 / 100 / 1,000 sweeps apart": " / ".join(show(low.get(k)) for k in (20, 100, 1000))})
        T["st_validation"] = md(pd.DataFrame(rows).set_index("Sampler"))

    if have("chain_spectrum"):
        d = csv("chain_spectrum")
        rows = []
        order = list(dict.fromkeys(d.group))
        for (g, J), q in sorted(d.groupby(["group", "J"]), key=lambda x: (order.index(x[0][0]), x[0][1])):
            if g == "nested fold A" and J in (3, 6, 12, 24):
                continue
            name = {"pilot": "folds A–D, S", "nested fold A": "fold A, first pairs", "synthetic S1": "S1, six levels", "synthetic S2": "S2, two levels",
                    "synthetic S3": "S3, close levels"}[g]
            rng = lambda c, f: f.format(q[c].iloc[0]) if len(q) == 1 else (f"{f.format(q[c].median())} ({f.format(q[c].min())}–{f.format(q[c].max())})")
            rows.append({"Problems": name, "J": J, "number": len(q), "effective partitions": rng("effective_partitions", "{:.2f}"),
                         "λ₂ of a sweep": rng("lambda2_systematic", "{:.3f}"), "with split–merge": rng("lambda2_with_split_merge", "{:.3f}"),
                         "sweeps to 1 % distance": rng("t_mix_1pct", "{:.0f}"), "expected sweeps to the best partition, worst start": rng("hit_map_worst", "{:.1f}"),
                         "local maxima": rng("local_maxima", "{:.0f}")})
        T["st_chain"] = md(pd.DataFrame(rows).set_index("Problems"))

    if have("escape"):
        d = csv("escape")
        rows = []
        name = {**SAMPLER, "annealed": "blocked, annealed", "tempering, 4 replicas": "blocked, 4 tempered replicas", "tempering, 7 replicas": "blocked, 7 tempered replicas"}
        for s in ("sticky", "blocked", "annealed", "direct", "single-site", "beam", "tempering, 7 replicas", "tempering, 4 replicas"):
            g = d[d.sampler == s]
            t = np.where(g.solved, g.sweeps, np.inf)
            sec = np.where(g.solved, g.seconds, np.inf)
            f = lambda v, u="{:,.0f}": "—" if not np.isfinite(v) else u.format(v)
            q = [np.quantile(t, p, method="nearest") for p in (0.5, 0.9)]
            rows.append({"Sampler": name[s], "chains": len(g), "solved": f"{100 * g.solved.mean():.1f} %", "median sweeps": f(q[0]), "90 % of the chains within": f(q[1]),
                         "median time (s)": f(np.quantile(sec, 0.5, method="nearest"), "{:.3f}")})
        T["st_escape"] = md(pd.DataFrame(rows).set_index("Sampler"))

    if have("ladder"):
        d = csv("ladder")
        rows = []
        for a in ("hard EM", "EM", "stochastic EM", "Gibbs, same K", "Gibbs, HDP"):
            r = {"Algorithm": a}
            for p in ("four states", "eight states"):
                g = d[(d.problem == p) & (d.algorithm == a)]
                k, n = int(g.solved_at_end.sum()), len(g)
                half = np.quantile(np.where(g.first_solved > 0, g.first_solved, np.inf), 0.5, method="nearest")
                r[f"{p}: solved at the end"] = f"{100 * k / n:.1f} %"
                r[f"{p}: passes until half of the starts are"] = f"{half:.0f}" if np.isfinite(half) else "—"
                r[f"{p}: median error"] = f"{100 * g.final_error.median():.1f} %"
            rows.append(r)
        T["st_ladder"] = md(pd.DataFrame(rows).set_index("Algorithm"))

    if have("ladder_noise"):
        d = csv("ladder_noise")
        rows = []
        for (r, e), g in d.groupby(["rows", "emissions"], sort=False):
            rows.append({"Transition rows given the states": {"mode": "mode (counts)", "mean": "posterior mean (counts plus one)", "draw": "drawn"}[r],
                         "means and variances": {"mode": "mode", "draw": "drawn"}[e], "": {("mode", "mode"): "stochastic EM", ("draw", "draw"): "Gibbs sampling"}.get((r, e), ""),
                         "solved within 500 passes": f"{100 * (g.first_solved > 0).mean():.1f} %", "solved after the last pass": f"{100 * g.solved_at_end.mean():.1f} %",
                         "transitions with probability zero": f"{g.zero_transitions.median():.0f} of 64"})
        T["st_noise"] = md(pd.DataFrame(rows).set_index("Transition rows given the states"))

    if have("processes", "process_truth", "processes_smoothing"):
        d, t, c = csv("processes"), csv("process_truth"), csv("processes_smoothing")
        w = pd.concat([d, c[c.learner.str.contains("counts")]]).pivot_table(index=["process", "rep"], columns="learner", values="excess_loss")
        one = d.pivot_table(index=["process", "rep"], columns="learner", values="excess_loss_one_set")["Gibbs, true K"]
        st = d.pivot_table(index="process", columns="learner", values="states")
        rows, rows2, rows3 = [], [], []
        for k, name in PROCESS.items():
            if k not in set(d.process):
                continue
            q, tr = w.loc[k], t[t.process == k]
            rows.append({"Process": name, "loss of the truth (nat)": f"{tr.true_loss.mean():.3f}", "Gibbs, HDP": pm(q["Gibbs, HDP blocked"]),
                         "Gibbs, sticky HDP": pm(q["Gibbs, sticky HDP"]), "EM + BIC": pm(q["EM + BIC"]), "EM + BIC, counts + 1": pm(q["EM + BIC, counts + 1"]),
                         "EM + BIC − HDP": signed(q["EM + BIC"] - q["Gibbs, HDP blocked"]),
                         "EM + BIC, counts + 1 − HDP": signed(q["EM + BIC, counts + 1"] - q["Gibbs, HDP blocked"])})
            rows3.append({"Process": name, "one Gibbs draw": f"{one.loc[k].mean():.1f}", "average of 100 draws": pm(q["Gibbs, true K"]), "EM": pm(q["EM, true K"]),
                          "EM, initial counts + 1": f"{q['EM, true K, initial counts + 1'].mean():.1f}", "EM, all counts + 1": pm(q["EM, true K, counts + 1"]),
                          "EM, all counts + 1 − average": signed(q["EM, true K, counts + 1"] - q["Gibbs, true K"])})
            rows2.append({"Process": name, "states in the data": f"{tr.states_in_data.mean():.1f}", "Gibbs, HDP": f"{st['Gibbs, HDP blocked'][k]:.1f}",
                          "sticky HDP": f"{st['Gibbs, sticky HDP'][k]:.1f}", "beam": f"{st['Gibbs, beam'][k]:.1f}", "EM + BIC": f"{st['EM + BIC'][k]:.1f}",
                          "hard EM + ICL": f"{st['hard EM + ICL'][k]:.1f}", "best possible error": f"{100 * tr.bayes_error.mean():.1f} %",
                          **{f"error, {b}": f"{100 * d[(d.process == k) & (d.learner == a)].matched_error.mean():.1f} %" for a, b in
                             (("Gibbs, HDP blocked", "Gibbs, HDP"), ("EM + BIC", "EM + BIC"))}})
        T["st_losses"] = md(pd.DataFrame(rows).set_index("Process"))
        T["st_states"] = md(pd.DataFrame(rows2).set_index("Process"))
        T["st_prior"] = md(pd.DataFrame(rows3).set_index("Process"))
        rows = []
        for a in ("Gibbs, true K", "Gibbs, HDP blocked", "Gibbs, sticky HDP", "Gibbs, HDP single-site", "Gibbs, direct assignment", "Gibbs, beam",
                  "EM, true K", "stochastic EM, true K", "EM + BIC", "hard EM + ICL", "EM, 20 states"):
            g = d[d.learner == a]
            iat = g.groupby("process").iat_cloglik.median().median() if a.startswith("Gibbs") else np.nan
            rows.append({"Learner": a, "seconds per data set": f"{g.seconds.median():.2f}", "passes": f"{g.passes.median():,.0f}",
                         "ms per pass": f"{1000 * (g.seconds / g.passes).median():.2f}", "sweeps per independent draw": "—" if np.isnan(iat) else f"{iat:.0f}",
                         "mean rank (loss)": f"{d.assign(r=d.groupby(['process', 'rep']).excess_loss.rank()).query('learner == @a').r.mean():.1f}"})
        T["st_cost"] = md(pd.DataFrame(rows).set_index("Learner"))

    if have("length"):
        d = csv("length")
        rows = []
        for k in ("persistent", "rare", "heavytail"):
            for a in ("Gibbs, sticky HDP", "Gibbs, HDP blocked", "Gibbs, true K", "EM, true K, counts + 1", "EM + BIC, counts + 1", "EM + BIC", "EM, 20 states"):
                q = d[(d.process == k) & (d.learner == a)].groupby("n").excess_loss.mean()
                rows.append({"Process": PROCESS[k], "learner": a, **{f"n = {n:,}": f"{q[n]:.1f}" if n in q.index else "—" for n in (100, 200, 500, 1000, 2000, 5000, 10000)}})
        T["st_length"] = md(pd.DataFrame(rows).set_index("Process"))

    if have("coverage"):
        d = csv("coverage")
        rows = []
        for p in ("persistent", "rare", "overlap"):
            for n in (200, 500, 2000):
                g = d[(d.process == p) & (d.n == n)]
                r = {"Process": PROCESS[p], "n": f"{n:,}"}
                for m, lab in (("Gibbs, credible interval", "Gibbs"), ("EM, Wald interval", "EM")):
                    for q, ql in (("mean", "means"), ("log sd", "spreads"), ("logit stay", "self-transitions")):
                        r[f"{lab}: {ql}"] = f"{100 * g[(g.method == m) & (g.group == q)].covered.mean():.0f} %"
                r["EM: no transition at zero"] = f"{100 * g.groupby('rep').em_inside.first().mean():.0f} %"
                rows.append(r)
        T["st_coverage"] = md(pd.DataFrame(rows).set_index("Process"))

    if have("tree_truth"):
        d = csv("tree_truth")
        T["st_tree_truth"] = md(pd.DataFrame([{"State": int(r.state), "from it to 1 / 2 / 3": f"{r.to_1:g} / {r.to_2:g} / {r.to_3:g}", "log-magnitude (mean, s.d.)": f"{r['mean']:g}, {r.sd:g}",
                                               "gain": f"{r.gain:g}", "noise": f"{r.noise:g}"} for _, r in d.iterrows()]).set_index("State"))
    if have("tree_runs"):
        d = csv("tree_runs")
        w = d.pivot_table(index=["J", "rep", "image"], columns="learner", values=["psnr", "detail_loss", "gain_rmse"])
        ref = w["psnr"]["true parameters, tree"]
        rows = []
        for a in ("no details", "constant gain", "chains, EM two states", "tree, EM two states", "chains, Gibbs", "chains, Gibbs, tree prediction", "tree, Gibbs",
                  "chains, EM + BIC", "tree, EM + BIC", "tree, EM true K", "true parameters, chains", "true parameters, tree", "true states"):
            x = (w["psnr"][a] - ref).groupby(["J", "rep"]).mean()
            g = w["gain_rmse"][a].groupby("J").mean()
            stt = d[(d.learner == a)].groupby("J").states.mean()
            f = lambda j: signed(x[j], "{:+.3f}") if a != "true parameters, tree" else "0"
            rows.append({"Learner": a, **{f"J = {j}": f(j) for j in (1, 4, 16)}, "r.m.s. error of the gains, J = 4": f"{g[4]:.3f}",
                         "states, J = 4": "—" if not np.isfinite(stt.get(4, np.nan)) else f"{stt[4]:.1f}"})
        T["st_trees"] = md(pd.DataFrame(rows).set_index("Learner"))

    if have("image_trees"):
        d = csv("image_trees")
        d["kind"] = np.where(d.fold.isin(list("ABCD")), "photographs (14)", np.where(d.fold == "S", "extended set and charts (12)", "synthetic folds (16)"))
        base = d[d.learner == "one state"].set_index(["fold", "image", "orientation"]).detail_loss
        rows = []
        for a in ("one state", "chains, EM two states", "tree, EM two states", "chains, EM + BIC", "tree, EM + BIC", "chains, Gibbs", "tree, Gibbs", "tree, Gibbs, 24 states"):
            g = d[d.learner == a].set_index(["fold", "image", "orientation"])
            q = (base - g.detail_loss).reset_index(name="gain").merge(d[["fold", "image", "kind"]].drop_duplicates(), on=["fold", "image"])
            r = {"Model": a, "states": f"{g.states.mean():.1f}"}
            per = q.groupby(["kind", "fold", "image"]).gain.mean()
            for k in ("photographs (14)", "extended set and charts (12)", "synthetic folds (16)"):
                r[k] = f"{per[k].median():.2f}" if a != "one state" else "0"
            r["rank correlation with \\|W₀\\|"] = f"{g.rank_correlation.mean():.3f}"
            r["largest \\|gain\\|: median, maximum over the bands"] = f"{g.gain_max.median():.2f}, {g.gain_max.max():.2f}"
            rows.append(r)
        T["st_images"] = md(pd.DataFrame(rows).set_index("Model"))
    if have("image_methods"):
        d = csv("image_methods")
        w = d.pivot_table(index=["fold", "image"], columns="method", values=["psnr_unrounded", "SSIM", "FSIM", "EPSNR"])
        main = w.index.get_level_values(0).isin(list("ABCD")) | ((w.index.get_level_values(0) == "S") & w.index.get_level_values(1).isin(["zoneplate", "siemens"]))
        rows = []
        for m, lab in (("bicubic", "bicubic"), ("filter by Gibbs, no details", "filter by Gibbs"), ("filter by EM, no details", "filter by EM + BIC"),
                       ("filter by Gibbs, chains, Gibbs", "filter and chains by Gibbs (the method)"), ("filter by Gibbs, tree, Gibbs", "filter and tree by Gibbs"),
                       ("filter by Gibbs, tree, EM two states", "filter by Gibbs, tree by EM, two states"), ("filter by EM, tree, EM + BIC", "filter and tree by EM + BIC")):
            rows.append({"Method": lab, "PSNR, 16 test images": f"{w['psnr_unrounded'][m][main].mean():.3f}", "PSNR, 26 further images": f"{w['psnr_unrounded'][m][~main].mean():.3f}",
                         **{c: f"{w[c][m][main].mean():.4f}" if c != "EPSNR" else f"{w[c][m][main].mean():.2f}" for c in ("SSIM", "FSIM", "EPSNR")}})
        T["st_methods"] = md(pd.DataFrame(rows).set_index("Method"))

    if have("galleries"):
        d = csv("galleries")
        d["loss"] = d.psnr_reference - d.psnr
        g = d.groupby(["fold", "gallery", "J", "engine"]).agg(loss=("loss", "mean"), states=("states", "first")).reset_index()
        rows = []
        for e, lab in (("exact", "exact posterior"), ("gibbs-repo", "Gibbs (repository)"), ("em-k12", "EM, 12 states"), ("em", "EM + BIC"), ("hard-em", "hard EM + ICL")):
            q = g[g.engine == e]
            rows.append({"Engine": lab, **{f"J = {j}": pm(q[q.J == j].loss, "{:.3f}") for j in (1, 2, 4, 8, 16)},
                         "worst gallery, J = 4": f"{q[q.J == 4].loss.max():.2f}", "states, J = 4": f"{q[q.J == 4].states.mean():.1f}"})
        T["st_galleries"] = md(pd.DataFrame(rows).set_index("Engine"))
    return T


def benchmark_reference() -> None:
    """Excess losses of the stored learners, data set by data set, for ``python -m dwt_hdphmm.stochastic.benchmark``."""
    c = pd.read_csv(STO / "processes_smoothing.csv")
    d = pd.concat([pd.read_csv(STO / "processes.csv"), c[c.learner.str.endswith("counts + 1") & ~c.learner.str.contains("initial")]])
    more = [pd.read_csv(f, sep="|") for f in sorted((RES / "benchmark").glob("*.csv"))]      # contributed learners and the estimators
    d = pd.concat([d, *more])
    rows = ["learner|process|excess_loss"]
    for (a, k), g in d.groupby(["learner", "process"], sort=False):
        rows.append(f"{a}|{k}|" + " ".join(f"{v:.3f}" for v in g.sort_values("rep").excess_loss))
    (ROOT / "python" / "dwt_hdphmm" / "stochastic" / "benchmark_reference.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def benchmark_tables() -> dict:
    """The leaderboard, complete (chapter 17) and short (front page)."""
    from dwt_hdphmm.stochastic import benchmark as B
    ref = B.reference()
    gm = {a: float(np.exp(np.mean(np.log(list(v.values()))))) for a, v in ref.items()}
    short = {**dict(zip(B.KEYS, B.KEYS)), "persistent": "persist.", "switching": "switch.", "transient": "trans.", "semimarkov": "semi-M.",
             "heavytail": "heavy", "arnoise": "AR"}
    full = B.leaderboard(ref).replace("| " + " | ".join(B.KEYS) + " |", "| " + " | ".join(short[k] for k in B.KEYS) + " |")
    pick = ["GibbsHMM(), package default", "Gibbs, sticky HDP", "Gibbs, HDP blocked", "EMHMM(), package default", "Gibbs, true K", "EM + BIC",
            "hard EM + ICL", "autoregression, order 3"]
    best = {a: sum(ref[a][k] <= min(v[k] for v in ref.values()) + 1e-9 for k in B.KEYS) for a in ref}
    top = pd.DataFrame([{"Learner": a, "loss against the truth (mnat per observation)": f"{gm[a]:.1f}", "best on": f"{best[a]} of 12"} for a in sorted(pick, key=gm.get) if a in gm])
    return {"st_leaderboard": full, "st_leaderboard_top": md(top.set_index("Learner"))}


def power(x: float) -> str:
    """0.000032 -> 3 · 10⁻⁵"""
    if x == 0:
        return "0"
    a, b = f"{x:.0e}".split("e")
    return f"{a} · 10" + str(int(b)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def reproduction_tables() -> dict:
    """Commands behind every stored file, and the last complete check (chapter 19)."""
    from reproduce import CATALOGUE, CHECKS
    code = lambda x: f"`{x}`"
    T = {"st_commands": md(pd.DataFrame([{"Command (`python python/scripts/…`)": code(c), "chapter": ch, "minutes": m, "writes into `results/`": ", ".join(map(code, f))}
                                         for c, m, ch, f in CATALOGUE]).set_index("Command (`python python/scripts/…`)"))}
    f = RES / "reproduction_check.csv"
    if f.exists():
        rows = []
        slow = {n for n, minutes_each, _ in CHECKS if minutes_each}
        t = pd.read_csv(f)
        for name, g in t.groupby("check", sort=False):
            rows.append({"Check": code(name) + (" (slow)" if name in slow else ""), "what this sample recomputes": g["sample"].iloc[0].replace("|", "\\|"),
                         "files": ", ".join(code(Path(x).name) for x in g.file), "values": f"{int(g['values'].sum()):,}",
                         "identical": f"{np.floor(1e4 * g.identical.sum() / g['values'].sum()) / 1e2:.4g} %", "largest deviation": power(g.deviation.max())})
        rows.append({"Check": "**together**", "what this sample recomputes": f"{len(rows)} checks", "files": f"{t.file.nunique()} files", "values": f"{int(t['values'].sum()):,}",
                     "identical": f"{np.floor(1e4 * t.identical.sum() / t['values'].sum()) / 1e2:.4g} %", "largest deviation": power(t.deviation.max())})
        T["st_reproduction"] = md(pd.DataFrame(rows).set_index("Check"))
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
    T.update(inference_tables())
    T.update(stochastic_tables())
    if (STO / "processes_smoothing.csv").exists():
        benchmark_reference()
        T.update(benchmark_tables())
    T.update(reproduction_tables())
    for p in TARGETS:
        if p.exists() and fill(p, T):
            print("filled", p.relative_to(ROOT))
