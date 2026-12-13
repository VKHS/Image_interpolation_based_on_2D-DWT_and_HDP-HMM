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
    for p in TARGETS:
        if p.exists() and fill(p, T):
            print("filled", p.relative_to(ROOT))
