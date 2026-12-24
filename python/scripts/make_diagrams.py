"""Block diagrams of the method (Graphviz).  Writes docs/diagrams/*.dot, *.svg and *.png.

Run from the repository root:  python python/scripts/make_diagrams.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "diagrams"

INK = "#191919"
INK2 = "#666666"
BLUE = "#257de0"
BLUE_BG = "#e8f1fc"
RED = "#ec4647"
RED_BG = "#fde9e9"
DATA_BG = "#f4f4f4"
OUT_BG = "#e7f5ea"
GREEN = "#008a17"
EDGE = "#7a7a7a"

HEADER = f"""
  graph [fontname="DejaVu Sans", fontsize=11, color="{INK2}", fontcolor="{INK}", bgcolor="white",
         pad=0.25, nodesep=0.35, ranksep=0.38];
  node  [fontname="DejaVu Sans", fontsize=10, shape=box, style="rounded,filled", fillcolor=white,
         color="{INK2}", fontcolor="{INK}", penwidth=1.1, margin="0.14,0.07"];
  edge  [fontname="DejaVu Sans", fontsize=9, color="{EDGE}", fontcolor="{INK2}", arrowsize=0.7, penwidth=1.1];
"""


def lab(title: str, *lines: str, size: int = 9) -> str:
    body = "".join(f'<BR/><FONT POINT-SIZE="{size}" COLOR="{INK2}">{ln}</FONT>' for ln in lines)
    return f"<<B>{title}</B>{body}>"


SUB = dict(zip("0123456789aehijklmnoprstuvx+", "₀₁₂₃₄₅₆₇₈₉ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ₊"))
SUP = dict(zip("0123456789Tn+−", "⁰¹²³⁴⁵⁶⁷⁸⁹ᵀⁿ⁺⁻"))


def unicode_scripts(src: str) -> str:
    """Replace <SUB>/<SUP> by Unicode sub/superscripts where every character has one
    (avoids the baseline shift that makes HTML sub/superscripts touch the next line)."""
    import re

    def conv(table, m):
        txt = m.group(1)
        return "".join(table[ch] for ch in txt) if all(ch in table for ch in txt) else m.group(0)
    src = re.sub(r"<SUB>([^<]+)</SUB>", lambda m: conv(SUB, m), src)
    return re.sub(r"<SUP>([^<]+)</SUP>", lambda m: conv(SUP, m), src)


def render(name: str, src: str) -> None:
    src = unicode_scripts(src)
    OUT.mkdir(parents=True, exist_ok=True)
    dot = OUT / f"{name}.dot"
    dot.write_text(src, encoding="utf-8")
    subprocess.run(["dot", "-Tsvg", str(dot), "-o", str(OUT / f"{name}.svg")], check=True)
    subprocess.run(["dot", "-Tpng", "-Gdpi=170", str(dot), "-o", str(OUT / f"{name}.png")], check=True)
    print("wrote", name)


def save(fig, name: str, **kw) -> None:
    """A diagram drawn with Matplotlib, as PNG and SVG; no date and fixed names in the SVG, so that a second run gives the same file."""
    import matplotlib.pyplot as plt
    with plt.rc_context({"svg.hashsalt": name}):
        for ext in ("png", "svg"):
            fig.savefig(OUT / f"{name}.{ext}", facecolor="white", metadata={"Date": None} if ext == "svg" else None, **kw)
    plt.close(fig)


# ----------------------------------------------------------------------------------- 1
def pipeline_overview() -> str:
    seed_line = (f"two-state seed: <FONT COLOR='{BLUE}'>blue = passband</FONT>, "
                 f"<FONT COLOR='{RED}'>red = stopband</FONT>")
    t1 = lab("Daub-8 in the frequency domain",
             "Daub-8 magnitude |H(πk/8)|, k = 0…7  (16-point grid, DC at position 9)", seed_line)
    return f"""digraph pipeline {{
{HEADER}
  rankdir=TB; compound=true; newrank=true;
  label=<<B>Image interpolation based on 2D-DWT and HDP-HMM — complete workflow</B>>; labelloc=t; fontsize=13;

  subgraph cluster_train {{
    label=<<B>TRAINING</B>  <FONT COLOR="{INK2}">(offline, small LR–HR gallery)</FONT>>; style="rounded"; color="{BLUE}";
    T0 [fillcolor="{DATA_BG}", label={lab("Gallery of J LR–HR pairs (X<SUB>j</SUB>, Y<SUB>j</SUB>)", "128×128 HR patches, J = 10…50 (default 30)", "LR = imresize(HR, ½, bicubic); test image never in its own gallery")}];
    T1 [fillcolor="{BLUE_BG}", color="{BLUE}", label={t1}];
    T2 [label={lab("Highest-PSNR filter of pair j", "Levenberg–Marquardt on Ŷ = AᵀX₂A,  X₂ = 2Xⱼ  (LR as LL₀; A built from the taps)", "DC held at √2 (normalised scaling filter)", "→ frequency coefficients a<SUB>j</SUB> (7 free bins) + Laplace precisions w<SUB>j</SUB>")}];
    T3 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("Chinese-restaurant seating  (Eq. 4–10)", "first pair seated against the two-state seed;", "existing table ∝ n<SUB>k</SUB>/(n+α)·N(x; m<SUB>k</SUB>, v<SUB>k</SUB>),  new table ∝ α/(n+α)·N(x; m<SUB>0</SUB>, v<SUB>0</SUB>)")}];
    T4 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("Blocked Gibbs cycle — HDP-HMM over the frequency bins", "① node blocks re-seated with the collapsed conditional (Eq. 4–10)", "② CRT tables → β ~ Dir(γ/K + m),  π<SUB>j</SUB> ~ Dir(αβ + n<SUB>j</SUB>)   (Eq. 3)", "③ (μ<SUB>k</SUB>, σ²<SUB>k</SUB>) ~ NIG, every pair weighted by its precision", "④ α, γ auxiliary-variable updates")}];
    T5 [label={lab("Posterior filter of the cycle", "posterior mean amplitude per bin → symmetric 16-tap h", "(symmetrising step)   g[n] = (−1)<SUP>n</SUP> h[L−1−n]")}];
    T6 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("Learned 2D-DWT filter bank (h, g)", "16 taps, linear phase, Σh = √2;  mid-band boost |H|/√2 ≈ 1.3 near 0.39π")}];
    T7 [label={lab("Inter-scale training data", "3-level DWT of X<SUB>j</SUB>;  residual R<SUB>j</SUB> = Y<SUB>j</SUB> − WZP(X<SUB>j</SUB>)", "true level-0 bands W<SUB>0</SUB>;  trans-band shapes T of level 1")}];
    T8 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("Inter-scale HDP-HMM  (one per orientation)", "chains level 3 → 2 → 1 → 0 (Fig. 5),  log-magnitude emissions", "leaf regression on the 2×2 children:  w ~ N(a<SUB>k</SUB> t, s²<SUB>k</SUB>)", "blocked Gibbs: FFBS, CRT, β, π, (μ, σ²), (a, s²), α, γ")}];
    T9 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("Posterior samples", "gains a<SUB>k</SUB>, transitions Π, emissions (μ<SUB>k</SUB>, σ²<SUB>k</SUB>)")}];
    T0 -> T2; T1 -> T2 [label=" start (pair 1)"]; T1 -> T3 [label=" seed"];
    T2 -> T3; T3 -> T4; T4 -> T5;
    T5 -> T2 [label=" next pair j+1:\\n posterior → initial distribution", color="{BLUE}", fontcolor="{BLUE}", constraint=false];
    T5 -> T6 [label=" after pair J"]; T6 -> T7; T0 -> T7 [constraint=false]; T7 -> T8; T8 -> T9;
  }}

  subgraph cluster_infer {{
    label=<<B>INTERPOLATION</B>  <FONT COLOR="{INK2}">(per LR image, 2×)</FONT>>; style="rounded"; color="{GREEN}";
    I0 [fillcolor="{DATA_BG}", label={lab("LR image X", "N × M")}];
    I1 [label={lab("3-level 2D-DWT with (h, g)", "LH<SUB>j</SUB>, HL<SUB>j</SUB>, HH<SUB>j</SUB>, j = 1,2,3  and  LL<SUB>3</SUB>  (Fig. 1)")}];
    I2 [label={lab("Trans-band computation  (Sect. 2-E)", "LH: cubic spline row-wise, curvature-preserving fit column-wise", "HL: transposed rule;  HH: spline in both directions", "level-0 sample p at level-1 coordinate p/2 − ¼")}];
    I3 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("Coarse-to-fine chains", "levels 3, 2, 1 observed; level 0 hidden", "forward filtering → P(z<SUB>0</SUB> = k | y<SUB>3</SUB>, y<SUB>2</SUB>, y<SUB>1</SUB>)")}];
    I4 [label={lab("Gain map", "G = Σ<SUB>k</SUB> P(z<SUB>0</SUB> = k) a<SUB>k</SUB>, averaged over posterior samples")}];
    I5 [label={lab("Level-0 sub-bands", "LH<SUB>0</SUB>, HL<SUB>0</SUB>, HH<SUB>0</SUB> = (G ↑2) ⊙ T")}];
    I6 [label={lab("Inverse 2D-DWT  (Fig. 2, Fig. 9)", "LL<SUB>0</SUB> = 2X  (LR image as the level-0 LL sub-band)")}];
    I7 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("HR image Ŷ", "2N × 2M")}];
    I0 -> I1 -> I2 -> I5; I1 -> I3 -> I4 -> I5; I5 -> I6; I0 -> I6 [label=" LL₀ = 2X"]; I6 -> I7;
  }}
  T6 -> I1 [lhead=cluster_infer, color="{GREEN}", penwidth=1.6, label=" filters"];
  T9 -> I4 [color="{GREEN}", penwidth=1.6, label=" posterior"];
}}
"""


# ----------------------------------------------------------------------------------- 2
def filter_bank() -> str:
    def stage(prefix: str, src: str, lvl: int) -> str:
        return f"""
    {prefix}_r_h [label=<row-wise<BR/>LPF ↓2>]; {prefix}_r_g [label=<row-wise<BR/>HPF ↓2>];
    {src} -> {prefix}_r_h; {src} -> {prefix}_r_g;
    {prefix}_LL [fillcolor="{DATA_BG}", label=<LL<SUB>{lvl}</SUB>>]; {prefix}_LH [fillcolor="{BLUE_BG}", color="{BLUE}", label=<LH<SUB>{lvl}</SUB>>];
    {prefix}_HL [fillcolor="{BLUE_BG}", color="{BLUE}", label=<HL<SUB>{lvl}</SUB>>]; {prefix}_HH [fillcolor="{BLUE_BG}", color="{BLUE}", label=<HH<SUB>{lvl}</SUB>>];
    {prefix}_r_h -> {prefix}_LL [label="col LPF ↓2"]; {prefix}_r_h -> {prefix}_LH [label="col HPF ↓2"];
    {prefix}_r_g -> {prefix}_HL [label="col LPF ↓2"]; {prefix}_r_g -> {prefix}_HH [label="col HPF ↓2"];
"""
    return f"""digraph fb {{
{HEADER}
  rankdir=LR; nodesep=0.18; ranksep=0.45;
  label=<<B>Analysis, trans-band computation and synthesis (Fig. 9 written as matrices)</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">LH = A<SUB>g</SUB> X A<SUB>h</SUB><SUP>T</SUP>,  HL = A<SUB>h</SUB> X A<SUB>g</SUB><SUP>T</SUP>,  HH = A<SUB>g</SUB> X A<SUB>g</SUB><SUP>T</SUP>,  LL = A<SUB>h</SUB> X A<SUB>h</SUB><SUP>T</SUP>;   synthesis = transpose;   half-sample symmetric extension</FONT>>;
  labelloc=t; fontsize=12;
  X [fillcolor="{DATA_BG}", label=<<B>LR image X</B><BR/><FONT POINT-SIZE="9" COLOR="{INK2}">N × M</FONT>>];
  subgraph cluster_l1 {{ label="level 1"; style=rounded; color="#c2c2c2"; {stage('a', 'X', 1)} }}
  subgraph cluster_l2 {{ label="level 2"; style=rounded; color="#c2c2c2"; {stage('b', 'a_LL', 2)} }}
  subgraph cluster_l3 {{ label="level 3"; style=rounded; color="#c2c2c2"; {stage('c', 'b_LL', 3)} }}
  TB [shape=box, fillcolor="{BLUE_BG}", color="{BLUE}", label=<<B>trans-band computation</B><BR/><FONT POINT-SIZE="9" COLOR="{INK2}">LH<SUB>1</SUB>, HL<SUB>1</SUB>, HH<SUB>1</SUB> → 2× expansion<BR/>levels 3→2→1 chains → gains (HDP-HMM)</FONT>>];
  a_LH -> TB; a_HL -> TB; a_HH -> TB;
  b_LH -> TB [style=invis]; c_LH -> TB [color="{BLUE}", label="chains"]; b_HL -> TB [color="{BLUE}"];
  LL0 [fillcolor="{DATA_BG}", label=<LL<SUB>0</SUB> = 2X>]; LH0 [fillcolor="{OUT_BG}", color="{GREEN}", label=<LH<SUB>0</SUB>>];
  HL0 [fillcolor="{OUT_BG}", color="{GREEN}", label=<HL<SUB>0</SUB>>]; HH0 [fillcolor="{OUT_BG}", color="{GREEN}", label=<HH<SUB>0</SUB>>];
  X -> LL0 [label="×2", constraint=false]; TB -> LH0; TB -> HL0; TB -> HH0;
  s_cl [label=<↑2 col LPF>]; s_ch [label=<↑2 col HPF>]; s_cl2 [label=<↑2 col LPF>]; s_ch2 [label=<↑2 col HPF>];
  LL0 -> s_cl; LH0 -> s_ch; HL0 -> s_cl2; HH0 -> s_ch2;
  plus1 [shape=circle, label="+", width=0.3, fixedsize=true]; plus2 [shape=circle, label="+", width=0.3, fixedsize=true];
  s_cl -> plus1; s_ch -> plus1; s_cl2 -> plus2; s_ch2 -> plus2;
  s_rl [label=<↑2 row LPF>]; s_rh [label=<↑2 row HPF>];
  plus1 -> s_rl; plus2 -> s_rh;
  plus3 [shape=circle, label="+", width=0.3, fixedsize=true];
  s_rl -> plus3; s_rh -> plus3;
  HR [fillcolor="{OUT_BG}", color="{GREEN}", label=<<B>HR image Ŷ</B><BR/><FONT POINT-SIZE="9" COLOR="{INK2}">2N × 2M</FONT>>];
  plus3 -> HR;
}}
"""


# ----------------------------------------------------------------------------------- 3
def graphical_model_png() -> None:
    """Plate diagram of the HDP-HMM drawn with matplotlib (exact placement, 1 unit = 1 inch)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    plt.rcParams["font.family"] = "DejaVu Sans"
    W, Hh = 14.0, 7.7
    fig = plt.figure(figsize=(W, Hh), dpi=170)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, Hh)
    ax.axis("off")
    R = 0.3

    def node(x, y, txt, observed=False, target=False):
        fc = DATA_BG if observed else (BLUE_BG if target else "white")
        ax.add_patch(Circle((x, y), R, facecolor=fc, edgecolor=BLUE if target else INK2, lw=1.3, zorder=3))
        ax.text(x, y, txt, ha="center", va="center", fontsize=13, color=INK, zorder=4)

    def box(x0, y0, w, h, title, sub=None, color=INK2, tcolor=INK):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    facecolor="none", edgecolor=color, lw=1.2, zorder=1))
        ax.text(x0 + 0.18, y0 + h - 0.14, title, ha="left", va="top", fontsize=11.5, color=tcolor,
                fontweight="bold", zorder=2)
        if sub:
            ax.text(x0 + 0.18, y0 + h - 0.48, sub, ha="left", va="top", fontsize=10, color=INK2, zorder=2)

    def arrow(p, q, color=EDGE, dashed=False, sa=22, sb=22, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.25,
                                     linestyle=(0, (4, 3)) if dashed else "-", shrinkA=sa, shrinkB=sb,
                                     connectionstyle=f"arc3,rad={rad}", zorder=2))

    def note(x, y, txt):
        ax.text(x, y, txt, fontsize=10, color=INK2, ha="left", va="center")

    ax.text(W / 2, Hh - 0.2, "HDP-HMM as implemented (Eq. 1–3, Fig. 5–6)", ha="center", va="top",
            fontsize=15, fontweight="bold", color=INK)
    ax.text(W / 2, Hh - 0.6, "shaded = observed   ·   boxes = repetition   ·   groups Gⱼ = transition "
            "distributions out of each state (G-Blue, G-Red, … opened on demand)", ha="center", va="top",
            fontsize=10.5, color=INK2)
    # ---- global measures (left)
    ax.text(0.8, 6.3, "γ", fontsize=16, ha="center", va="center", color=INK)
    node(0.8, 5.2, "β")
    arrow((0.8, 6.3), (0.8, 5.2), sa=10)
    note(0.92, 5.78, "Dir(γ/K)")
    ax.text(3.6, 6.3, "α", fontsize=16, ha="center", va="center", color=INK)
    box(1.6, 3.95, 2.75, 1.75, "groups j = 1…K", "(G-Blue, G-Red, …)", color=BLUE, tcolor=BLUE)
    node(3.6, 4.45, "πⱼ")
    arrow((3.6, 6.3), (3.6, 4.45), sa=10)
    note(3.72, 5.95, "Dir(αβ)")
    arrow((0.8, 5.2), (3.6, 4.45), rad=0.15)
    ax.text(3.2, 3.25, "H = NIG(m₀, k₀, a₀, b₀)", fontsize=12, ha="center", va="center", color=INK)
    box(1.3, 0.9, 2.7, 1.6, "atoms k = 1…K", color="#c2c2c2")
    node(3.3, 1.4, "θₖ")
    arrow((3.3, 3.05), (3.3, 1.4), sa=4)
    note(3.42, 2.75, "θₖ = (μₖ, σ²ₖ)")
    # ---- filter-learning chain (top right)
    box(4.7, 3.85, 9.1, 2.8, "filter learning — one chain over the frequency bins t = 1…7",
        "aᵢₜ ~ N(μ(zₜ), σ²(zₜ) / wᵢₜ),  i = 1…J pairs,  wᵢₜ = precision of pair i's Laplace likelihood")
    xs = [5.8, 7.5, 9.2, 10.9]
    for i, (x, zl, al) in enumerate(zip(xs, ["z₁", "z₂", "…", "z₇"], ["aᵢ₁", "aᵢ₂", "…", "aᵢ₇"])):
        if zl == "…":
            ax.text(x, 5.3, "…", fontsize=18, ha="center", va="center", color=INK2)
            ax.text(x, 4.3, "…", fontsize=18, ha="center", va="center", color=INK2)
        else:
            node(x, 5.3, zl)
            node(x, 4.3, al, observed=True)
            arrow((x, 5.3), (x, 4.3))
        if i < 3:
            arrow((x, 5.3), (xs[i + 1], 5.3), sa=22 if zl != "…" else 12, sb=22 if i + 1 != 2 else 12)
    note(11.6, 4.8, "blue (passband) → transition\n→ red (stopband) bins")
    # ---- inter-scale chain (bottom right)
    box(4.7, 0.3, 9.1, 3.2, "inter-scale model — one chain per level-1 coefficient",
        "quad-tree path level 3 → 0;  yₗ = standardised log2(1 + |W|);  z₀ hidden at test time")
    xs2 = [5.8, 7.5, 9.2, 10.9]
    for i, (x, zl) in enumerate(zip(xs2, ["z₃", "z₂", "z₁", "z₀"])):
        node(x, 2.0, zl, target=(zl == "z₀"))
        if i < 3:
            node(x, 1.0, ["y₃", "y₂", "y₁"][i], observed=True)
            arrow((x, 2.0), (x, 1.0))
            arrow((x, 2.0), (xs2[i + 1], 2.0))
    ax.add_patch(FancyBboxPatch((10.15, 0.72), 1.5, 0.56, boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor=DATA_BG, edgecolor=INK2, lw=1.1, zorder=3))
    ax.text(10.9, 1.08, "(w, t) × 4 children", fontsize=9.5, ha="center", va="center", color=INK, zorder=4)
    ax.text(10.9, 0.86, "w ~ N(aₖ t, s²ₖ)", fontsize=9, ha="center", va="center", color=INK2, zorder=4)
    arrow((10.9, 2.0), (10.9, 1.28), sb=2)
    note(11.85, 1.6, "training only:\ngain aₖ per state")
    # ---- couplings
    arrow((3.6, 4.45), (5.8, 5.3), color=BLUE, dashed=True)
    arrow((3.6, 4.45), (5.8, 2.0), color=BLUE, dashed=True, rad=-0.25)
    arrow((3.3, 1.4), (5.8, 4.3), dashed=True, rad=-0.1)
    arrow((3.3, 1.4), (5.8, 1.0), dashed=True)
    save(fig, "hdp_hmm_graphical_model")
    print("wrote hdp_hmm_graphical_model")


# ----------------------------------------------------------------------------------- 4
def gibbs_cycle() -> str:
    return f"""digraph gibbs {{
{HEADER}
  rankdir=TB; nodesep=0.3; ranksep=0.32;
  label=<<B>One blocked Gibbs sweep ("full cycle", Fig. 3: learning box steps 3 → 2 → 1)</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">random numbers are consumed in exactly this order in Python and MATLAB (portable MINSTD generator)</FONT>>;
  labelloc=t; fontsize=12;
  A [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("① state update  — posterior of the clusters", "filter learning: each frequency bin (block of J observations) re-seated with", "P(zₜ = k | ·) ∝ Π[z(t−1), k] · Π[k, z(t+1)] · p(a(·, t) | other blocks in k)   (Eq. 4–10, one uniform per bin)", "inter-scale model: forward filtering, backward sampling of all chains (one uniform per node)")}];
  B [label={lab("② transition counts", "n<SUB>0k</SUB> (first node), n<SUB>jk</SUB> (j → k)")}];
  C [label={lab("③ auxiliary table counts (Chinese restaurant tables)", "mⱼₖ = Σ (i = 1…nⱼₖ) Bernoulli( αβₖ / (αβₖ + i − 1) )")}];
  D [label={lab("④ global weights", "β ~ Dir(γ/K + Σ<SUB>j</SUB> m<SUB>jk</SUB>)")}];
  E [label={lab("⑤ group weights  (G-Blue, G-Red, …)", "π₀ ~ Dir(αβ + n₀),   πⱼ ~ Dir(αβ + nⱼ)   (nⱼ = counts out of state j)")}];
  F [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("⑥ mixture parameters  (μ, σ)", "σ²<SUB>k</SUB> ~ IG(a<SUB>n</SUB>, b<SUB>n</SUB>),  μ<SUB>k</SUB> ~ N(m<SUB>n</SUB>, σ²<SUB>k</SUB>/k<SUB>n</SUB>)   (precision-weighted NIG)", "inter-scale leaf: s²<SUB>k</SUB> ~ IG,  a<SUB>k</SUB> ~ N   (Bayesian regression gain)")}];
  G [label={lab("⑦ hyper-parameters  (α, G)", "α | tables: Beta/Bernoulli auxiliaries, Gamma draw;  γ | dishes: η ~ Beta, Gamma mixture")}];
  K [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("keep sample after burn-in", "filter: running mean of μ(zₜ) per bin;  inter-scale: thinned snapshots")}];
  A -> B -> C -> D -> E -> F -> G -> K;
  K -> A [label=" next sweep", constraint=false, color="{BLUE}", fontcolor="{BLUE}"];
}}
"""


# ----------------------------------------------------------------------------------- 5
def two_state_png() -> None:
    """Fig. 5 analogue: two-state transitions between consecutive nodes plus HDP-opened states."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    plt.rcParams["font.family"] = "DejaVu Sans"
    W, Hh = 11.0, 6.4
    fig = plt.figure(figsize=(W, Hh), dpi=170)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, Hh)
    ax.axis("off")

    def state(x, y, title, sub, fc, ec, dashed=False):
        ax.add_patch(FancyBboxPatch((x - 1.05, y - 0.38), 2.1, 0.76, boxstyle="round,pad=0.02,rounding_size=0.14",
                                    facecolor=fc, edgecolor=ec, lw=1.4, linestyle=(0, (4, 3)) if dashed else "-",
                                    zorder=3))
        ax.text(x, y + 0.1, title, ha="center", va="center", fontsize=11.5, fontweight="bold",
                color=INK if not dashed else INK2, zorder=4)
        ax.text(x, y - 0.18, sub, ha="center", va="center", fontsize=9.5, color=INK2, zorder=4)

    def arrow(p, q, color=EDGE, lw=1.3, dashed=False, rad=0.0, label=None, lpos=0.5, loff=(0, 0.12)):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                     linestyle=(0, (4, 3)) if dashed else "-",
                                     connectionstyle=f"arc3,rad={rad}", zorder=2))
        if label:
            x = p[0] + lpos * (q[0] - p[0]) + loff[0]
            y = p[1] + lpos * (q[1] - p[1]) + loff[1]
            ax.text(x, y, label, fontsize=12, color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"), zorder=5)

    ax.text(W / 2, Hh - 0.22, "Two-state model (Fig. 4–5) and its nonparametric extension", ha="center",
            va="top", fontsize=14, fontweight="bold", color=INK)
    ax.text(W / 2, Hh - 0.62, r"$f_W(w)=P(\mathrm{red})\,\mathcal{N}(w;\mu_{red},\sigma^2_{red})"
            r"+P(\mathrm{blue})\,\mathcal{N}(w;\mu_{blue},\sigma^2_{blue})$   (Eq. 2) is the K = 2 case",
            ha="center", va="top", fontsize=11, color=INK2)
    xl, xr = 2.4, 8.6
    for x, k in ((xl, "k − 1"), (xr, "k")):
        ax.add_patch(FancyBboxPatch((x - 1.45, 1.35), 2.9, 3.85, boxstyle="round,pad=0.02,rounding_size=0.18",
                                    facecolor="none", edgecolor="#c2c2c2", lw=1.1, zorder=1))
        ax.text(x, 5.02, f"node {k}", ha="center", va="center", fontsize=11.5, color=INK)
        state(x, 4.25, "state 0 (blue)", "large / central", BLUE_BG, BLUE)
        state(x, 3.05, "state 1 (red)", "small / marginal", RED_BG, RED)
        state(x, 1.9, "new state", "opened by the HDP", "white", "#c2c2c2", dashed=True)
        ax.add_patch(FancyBboxPatch((x - 0.55, 0.25), 1.1, 0.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor=DATA_BG, edgecolor=INK2, lw=1.2, zorder=3))
        sup = "k-1" if "1" in k else "k"
        ax.text(x, 0.55, f"$W_i^{{{sup}}}$", ha="center", va="center", fontsize=13, color=INK, zorder=4)
        ax.plot([x, x], [1.35, 0.85], color=INK2, lw=1.1, zorder=1)
    a, b = xl + 1.05, xr - 1.05
    arrow((a, 4.25), (b, 4.25), label="$T^{00}$", lpos=0.5)
    arrow((a, 3.05), (b, 3.05), label="$T^{11}$", lpos=0.5)
    arrow((a, 4.2), (b, 3.1), label="$T^{01}$", lpos=0.28, loff=(0, 0.05))
    arrow((a, 3.1), (b, 4.2), label="$T^{10}$", lpos=0.72, loff=(0, 0.05))
    arrow((a, 4.1), (b, 1.95), color="#b5b5b5", dashed=True)
    arrow((a, 2.95), (b, 1.85), color="#b5b5b5", dashed=True)
    ax.text(W / 2, 1.25, "transition rows πⱼ ~ DP(α, β): each state can open new states", ha="center",
            va="center", fontsize=9.5, color=INK2)
    save(fig, "two_state_model")
    print("wrote two_state_model")


# ----------------------------------------------------------------------------------- 6
def sequential() -> str:
    cells = []
    for j, lbl in ((1, "1"), (2, "2"), (3, "…"), (4, "J")):
        cells.append(f'p{j} [fillcolor="{DATA_BG}", label=<<B>pair {lbl}</B><BR/><FONT POINT-SIZE="9" COLOR="{INK2}">(X, Y)</FONT>>];')
        cells.append(f'f{j} [label=<<B>LM fit</B><BR/><FONT POINT-SIZE="9" COLOR="{INK2}">highest PSNR</FONT>>];')
        cells.append(f'g{j} [fillcolor="{BLUE_BG}", color="{BLUE}", label=<<B>Gibbs cycle</B><BR/><FONT POINT-SIZE="9" COLOR="{INK2}">{"1,000" if lbl == "J" else "100"} sweeps</FONT>>];')
        cells.append(f'p{j} -> f{j} -> g{j};')
    links = "\n  ".join(f'g{j} -> f{j + 1} [label=" posterior filter\\n = start", color="{BLUE}", fontcolor="{BLUE}"];' for j in range(1, 4))
    return f"""digraph seq {{
{HEADER}
  rankdir=LR; nodesep=0.3; ranksep=0.35;
  label=<<B>Sequential learning: "the algorithm takes the output as initial distribution for the next LR–HR set"</B>>; labelloc=t; fontsize=12;
  seed [fillcolor="{BLUE_BG}", color="{BLUE}", label=<<B>Daub-8 two-state seed</B>>];
  {' '.join(cells)}
  seed -> f1; seed -> g1 [label=" CRP seating"];
  {links}
  out [fillcolor="{OUT_BG}", color="{GREEN}", label=<<B>learned filter bank</B>>];
  g4 -> out;
}}
"""


# ----------------------------------------------------------------------------------- 7
def gibbs_workflow() -> str:
    """Complete sampling workflow of the filter learner, from data to filter, with diagnostics."""
    return f"""digraph gw {{
{HEADER}
  rankdir=TB; nodesep=0.28; ranksep=0.34; compound=true;
  label=<<B>Gibbs sampling workflow of the filter learner</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">data → initial state → sweeps → draws → diagnostics → posterior summaries → symmetric filter</FONT>>;
  labelloc=t; fontsize=12;
  data [fillcolor="{DATA_BG}", label={lab("data", "J LR–HR pairs → LM fit of each pair → amplitudes a<SUB>j</SUB>(bins 1…7)", "Laplace variances v<SUB>j</SUB> → precision weights w<SUB>j</SUB> = median(v) / v<SUB>j</SUB>")}];
  subgraph cluster_init {{ label=<<B>initial state</B>>; style="rounded,dashed"; color="{INK2}"; fontsize=10;
    i1 [label={lab("two-state seed", "Daub-8 split at 0.5:", "blue = bins 1–4, red = 5–7")}];
    i2 [label={lab("CRP seating", "first pair seated", "one bin at a time (Eqs. 4–10)")}];
    i3 [label={lab("alternatives (test runs)", "one state · seven states ·", "random path")}];
    i1 -> i2;
  }}
  subgraph cluster_sweep {{ label=<<B>one sweep (blocked Gibbs)</B>>; style="rounded"; color="{BLUE}"; fontcolor="{BLUE}"; fontsize=10;
    s1 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("① bins re-seated (collapsed)", "P(zₜ = k | ·) ∝ Π[z(t−1),k] Π[k,z(t+1)] · Z(Sₖ ∪ bin t)/Z(Sₖ)")}];
    s2 [label={lab("② counts → ③ CRT tables", "n<SUB>jk</SUB>, m<SUB>jk</SUB>")}];
    s3 [label={lab("④ β → ⑤ π₀, πⱼ", "Dirichlet draws (weak limit, K = 12)")}];
    s4 [label={lab("⑥ μₖ, σₖ²", "weighted NIG posterior")}];
    s5 [label={lab("⑦ α, γ", "auxiliary-variable updates")}];
    s1 -> s2 -> s3 -> s4 -> s5;
  }}
  draws [label={lab("draws of sweep s", "path z<SUP>(s)</SUP> (7 bins), amplitudes μ(zₜ)<SUP>(s)</SUP>,", "occupied states, α, γ, log-likelihood")}];
  subgraph cluster_diag {{ label=<<B>diagnostics (several chains)</B>>; style="rounded"; color="{RED}"; fontcolor="{RED}"; fontsize=10;
    d1 [fillcolor="{RED_BG}", color="{RED}", label={lab("burn-in", "first half of each cycle")}];
    d2 [fillcolor="{RED_BG}", color="{RED}", label={lab("split R̂", "rank-normalised, chains from", "different initial states")}];
    d3 [fillcolor="{RED_BG}", color="{RED}", label={lab("ESS / autocorrelation", "integrated autocorrelation time")}];
    d4 [fillcolor="{RED_BG}", color="{RED}", label={lab("label-invariant summaries", "μ(zₜ) per bin, co-assignment P(zₛ = zₜ)")}];
    {{ rank=same; d1; d2; d3; d4; }}
  }}
  post [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("posterior summary", "â<SUB>t</SUB> = mean of μ(zₜ), posterior s.d., tied bins")}];
  sym [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("symmetrising step → filter bank", "c = D⁻¹ √2 [1, â₁…â₇],  h = [c₇…c₀ c₀…c₇],  g = QMF(h)")}];
  data -> i1 [lhead=cluster_init];
  i2 -> s1 [lhead=cluster_sweep, label=" start"];
  i3 -> s1 [lhead=cluster_sweep, style=dashed];
  s5 -> draws;
  draws -> s1 [label=" next sweep", constraint=false, color="{BLUE}", fontcolor="{BLUE}"];
  draws -> d1 [lhead=cluster_diag];
  d1 -> d2 [style=invis]; d2 -> d3 [style=invis]; d3 -> d4 [style=invis];
  d2 -> post [ltail=cluster_diag];
  post -> sym;
}}
"""


# ----------------------------------------------------------------------------------- 8
def dp_hierarchy() -> str:
    """From the Dirichlet distribution to the HDP-HMM, and where each level sits in the method."""
    return f"""digraph dph {{
{HEADER}
  rankdir=LR; nodesep=0.3; ranksep=0.42;
  label=<<B>From the Dirichlet distribution to the HDP-HMM</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">each step adds one idea; the bottom row shows where it is used in the method</FONT>>;
  labelloc=t; fontsize=12;
  a [label={lab("Dirichlet distribution", "π ~ Dir(α₁, …, αₖ)", "finitely many probabilities")}];
  b [label={lab("Dirichlet process", "G ~ DP(α, H)", "infinitely many atoms:", "stick breaking / CRP")}];
  c [label={lab("DP mixture", "θᵢ ~ G,  yᵢ ~ F(θᵢ)", "number of clusters inferred", "(Eq. 1)")}];
  d [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("hierarchical DP", "G₀ ~ DP(γ, H),  Gⱼ ~ DP(α, G₀)", "groups share atoms", "(Eq. 3, Fig. 6)")}];
  e [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("HDP-HMM", "group j = current state:", "πⱼ ~ DP(α, β), β ~ GEM(γ)", "transition rows share states")}];
  f [label={lab("weak limit", "β ~ Dir(γ/K…), πⱼ ~ Dir(αβ)", "K = 12, blocked Gibbs")}];
  a -> b [label=" K → ∞"]; b -> c [label=" + likelihood"]; c -> d [label=" + groups"]; d -> e [label=" + Markov chain"]; e -> f [label=" truncation"];
  ua [fillcolor="{DATA_BG}", label={lab("used for", "β, π₀, πⱼ draws", "of every sweep")}];
  ub [fillcolor="{DATA_BG}", label={lab("used for", "new states: a bin or a chain", "can open an empty state")}];
  uc [fillcolor="{DATA_BG}", label={lab("used for", "CRP seating of the", "first pair (Eqs. 7–10)")}];
  ud [fillcolor="{DATA_BG}", label={lab("used for", "blue / red / … states", "shared by all transition rows")}];
  ue [fillcolor="{DATA_BG}", label={lab("used for", "chains over frequency bins (filter)", "and over scales 3 → 2 → 1 → 0")}];
  uf [fillcolor="{DATA_BG}", label={lab("used for", "the implementation of both", "samplers (Sect. 2.5)")}];
  a -> ua [style=dashed, arrowhead=none]; b -> ub [style=dashed, arrowhead=none]; c -> uc [style=dashed, arrowhead=none];
  d -> ud [style=dashed, arrowhead=none]; e -> ue [style=dashed, arrowhead=none]; f -> uf [style=dashed, arrowhead=none];
  {{ rank=same; a; ua; }} {{ rank=same; b; ub; }} {{ rank=same; c; uc; }} {{ rank=same; d; ud; }} {{ rank=same; e; ue; }} {{ rank=same; f; uf; }}
}}
"""


# ----------------------------------------------------------------------------------- 9
def filter_design_workflow() -> str:
    """How eight numbers become a 2D-DWT filter bank, and where the learning acts."""
    return f"""digraph fd {{
{HEADER}
  rankdir=LR; nodesep=0.3; ranksep=0.4;
  label=<<B>Coefficient design: from eight amplitude samples to a 2D-DWT filter bank</B>>; labelloc=t; fontsize=12;
  amp [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("amplitude samples", "A<SUB>k</SUB> = A(πk/8), k = 0…7", "A₀ = √2 (DC fixed)", "A(π) = 0 automatically")}];
  half [label={lab("half filter", "c = D⁻¹ A", "D<SUB>km</SUB> = 2 cos(πk(m + ½)/8)", "(scaled DCT-II)")}];
  full [label={lab("scaling filter h", "16 taps, symmetric:", "[c₇ … c₀ c₀ … c₇]", "linear phase")}];
  qmf [label={lab("wavelet filter g", "g[n] = (−1)ⁿ h[15 − n]", "antisymmetric, highpass")}];
  mats [label={lab("analysis matrices", "A<SUB>h</SUB>, A<SUB>g</SUB> (n/2 × n)", "half-sample symmetric", "extension")}];
  dwt [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("2D-DWT / IDWT", "LL = A<SUB>h</SUB> X A<SUB>h</SUB>ᵀ …", "synthesis = transpose")}];
  wzp [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("interpolation kernel", "WZP: A<SUB>h</SUB>ᵀ (2X) A<SUB>h</SUB>", "1-D kernel √2 h[t] at", "offsets t/2 − 3.75")}];
  amp -> half -> full -> qmf -> mats -> dwt;
  full -> wzp;
  lm [fillcolor="{DATA_BG}", label={lab("per pair", "LM: highest PSNR", "of A<SUB>h</SUB>ᵀ(2X)A<SUB>h</SUB> vs Y")}];
  hdp [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("HDP-HMM", "ties bins 1…7 into states,", "posterior mean amplitudes")}];
  lm -> hdp [label=" a<SUB>j</SUB>, v<SUB>j</SUB>"];
  hdp -> amp [label=" â (bins 1…7)", color="{BLUE}", fontcolor="{BLUE}"];
}}
"""


# ---------------------------------------------------------------------------------- 10
ORANGE = "#f47230"
ORANGE_BG = "#fdeee5"
VIOLET = "#6a4ce2"
VIOLET_BG = "#efecfc"


def stochastic_study() -> str:
    """The staged study of chapters 16-18: system, computation and measurement of every stage."""
    rows = [
        ("0", "Validation", BLUE, BLUE_BG, ("Small forests", "7 nodes, 877 partitions;", "30 and 42 nodes, drawn from the prior"),
         ("5 samplers against exact laws", "4 × 250,000 sweeps on every forest;", "2,000 prior draws per sampler and forest"),
         ("distance to the exact law", "calibration of the ranks")),
        ("1", "The sampler as a Markov chain", BLUE, BLUE_BG, ("Filter learner", "68 galleries and simulated problems;", "two levels at any distance, J = 2 … 500"),
         ("877 × 877 transition matrices", "computed, not simulated;", "powers b = 1/64 … 64 of the likelihood"),
         ("spectrum, mixing and hitting times", "error bars, coexistence of modes")),
        ("2", "Gibbs and EM on one recursion", VIOLET, VIOLET_BG, ("Known sequences", "24 two-state problems;", "four and eight states"),
         ("EM rate matrix, Gibbs autocorrelation", "400 starts × 5 algorithms;", "escape from one state, 8 schemes"),
         ("speed near the solution", "share of starts that reach it")),
        ("3", "Twelve synthetic processes", ORANGE, ORANGE_BG, ("Inside and outside the model", "20 data sets of each process,", "exact likelihood known"),
         ("7 Gibbs learners, 7 EM learners", "same data, same prior,", "new sequences for the test"),
         ("excess predictive loss, states,", "memory of the process, cost")),
        ("4", "Regimes", ORANGE, ORANGE_BG, ("One factor at a time", "n = 100 … 10,000;", "persistence × distance of the states"),
         ("Gibbs and EM along the axes", "intervals: credible against Wald,", "2,700 data sets"),
         ("learning curves, phase maps,", "coverage of the intervals")),
        ("5", "Synthetic wavelet trees", GREEN, OUT_BG, ("Hidden Markov trees", "known states and gains,", "J = 1 … 16 training pairs"),
         ("trees and chains, Gibbs and EM", "against the Bayes estimator", "with the true parameters"),
         ("PSNR, gains, loss of the", "level-0 coefficients")),
        ("6", "Images", GREEN, OUT_BG, ("Photographs and synthetic images", "10 folds, 42 test images;", "100 galleries of 1 … 16 pairs"),
         ("the complete method", "filter and details learned", "by Gibbs or by EM"),
         ("PSNR, predicted error maps,", "regret of small galleries")),
    ]
    out = []
    for i, (n, name, c, bg, a, b, d) in enumerate(rows):
        out.append(f"""
  s{i} [fillcolor="{bg}", color="{c}", width=2.35, label={lab(f"Stage {n}", name, size=10)}];
  a{i} [fillcolor="{DATA_BG}", width=2.75, label={lab(*a)}];
  b{i} [width=2.95, label={lab(*b)}];
  c{i} [fillcolor="{OUT_BG}", color="{GREEN}", width=2.55, label=<{'<BR/>'.join(d)}>];
  s{i} -> a{i} -> b{i} -> c{i};""")
    down = "".join(f"\n  s{i} -> s{i + 1} [color=\"{INK2}\", style=dashed, constraint=false];" for i in range(len(rows) - 1))
    order = " ".join(f"{{ rank=same; {'; '.join(f'{k}{i}' for i in range(len(rows)))}; }}" for k in "sabc")
    return f"""digraph study {{
{HEADER}
  rankdir=LR; nodesep=0.16; ranksep=0.42; newrank=true;
  label=<<B>Gibbs sampling and EM as stochastic processes: seven stages, from exact laws to images</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">system → computation → measurement;  chapter 16: stages 0–2,  chapter 17: stages 2–4,  chapter 18: stages 5–6</FONT>>;
  labelloc=t; fontsize=13;
  {''.join(out)}
  {down}
  {order}
}}
"""


# ---------------------------------------------------------------------------------- 11
def one_pass_four_ways() -> str:
    """One upward pass, four ways down: Gibbs, stochastic EM, EM and hard EM."""
    return f"""digraph ways {{
{HEADER}
  rankdir=TB; nodesep=0.28; ranksep=0.40; newrank=true;
  label=<<B>One upward pass, four ways down</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">hidden Markov model on a forest: sequences (one child per node) and wavelet quad-trees (four children)</FONT>>;
  labelloc=t; fontsize=13;
  theta [fillcolor="{DATA_BG}", label={lab("parameters θ of pass s", "π₀, Π, (μₖ, σₖ²), leaves (aₖ, sₖ²);", "Gibbs also β, S, ρ, γ")}];
  data [fillcolor="{DATA_BG}", label={lab("data on a forest", "one observation yᵢ per node,", "leaves of a wavelet tree: pairs (w, t)")}];
  up [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("upward pass, children to parents", "Bᵢ(k) = p(yᵢ | k) · ∏ over the children j of Σₗ Π[k, l] Bⱼ(l)", "at the roots: log p(y | θ)")}];
  draw [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("draw", "zᵢ ~ Π[state of the parent, ·] Bᵢ", "one random configuration")}];
  avg [fillcolor="{ORANGE_BG}", color="{ORANGE}", label={lab("average", "P(zᵢ = k | y),  E[nⱼₖ | y]", "expected counts")}];
  mx [fillcolor="{ORANGE_BG}", color="{ORANGE}", label={lab("maximise", "most probable configuration", "(Viterbi)")}];
  g [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("Gibbs sampling", "θ drawn: tables → β → rows ~ Dir,", "(μₖ, σₖ²) ~ NIG, concentrations")}];
  se [fillcolor="{VIOLET_BG}", color="{VIOLET}", label={lab("stochastic EM", "θ at its mode", "given the drawn z")}];
  em [fillcolor="{ORANGE_BG}", color="{ORANGE}", label={lab("EM", "θ at the mode of", "E[log p(y, z | θ)]")}];
  he [fillcolor="{ORANGE_BG}", color="{ORANGE}", label={lab("hard EM", "θ at its mode", "given the best z")}];
  rg [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("Markov chain on (z, θ)", "stationary law = posterior", "result: average over the draws")}];
  rs [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("Markov chain on θ", "fluctuates around a mode", "with spread ~ 1/√n")}];
  re [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("deterministic map", "fixed points = stationary points,", "contraction = missing information")}];
  rh [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("deterministic, finite", "ends in one configuration,", "biased when states overlap")}];
  theta -> up; data -> up;
  {{ rank=same; data -> theta [style=invis]; }}
  up -> draw; up -> avg; up -> mx;
  draw -> g; draw -> se; avg -> em; mx -> he;
  g -> rg; se -> rs; em -> re; he -> rh;
  {{ rank=same; draw; avg; mx; }} {{ rank=same; g; se; em; he; }} {{ rank=same; rg; rs; re; rh; }}
  g:e -> theta:e [label=" pass s + 1\\n (all four) ", color="{BLUE}", fontcolor="{BLUE}", constraint=false, style=dashed];
}}
"""


# ---------------------------------------------------------------------------------- 12
def sampler_family() -> str:
    """One sweep of the sampler family: where the variants differ."""
    return f"""digraph fam {{
{HEADER}
  rankdir=TB; nodesep=0.24; ranksep=0.40; newrank=true; compound=true;
  label=<<B>One sweep of the sampler family</B><BR/><FONT POINT-SIZE="10" COLOR="{INK2}">all variants share one C kernel; they differ in how the states are drawn and in how the infinite state space is handled</FONT>>;
  labelloc=t; fontsize=13;
  start [fillcolor="{DATA_BG}", label={lab("state of the chain", "z, β, π₀, Π, (μₖ, σₖ²), S = α + κ, ρ, γ")}];
  temp [fillcolor="{ORANGE_BG}", color="{ORANGE}", label={lab("temperature (blocked family)", "likelihood raised to the power b;  annealing: b = 0.02 → 1;", "tempering: replicas at b = 1, 0.6, 0.36, … swap their states")}];
  subgraph cluster_z {{ label=<<B>1  states z</B>>; style="rounded"; color="{BLUE}"; fontcolor="{BLUE}"; fontsize=11;
    {{ rank=same;
    z1 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("blocked · sticky · finite", "upward pass, then all states", "drawn from the roots down")}];
    z2 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("single-site", "one node at a time given its", "parent and its children")}];
    z3 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("direct assignment", "one node at a time; Π and (μ, σ²)", "integrated out, new states from β")}];
    z4 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("beam", "random slices uᵢ below Π leave finitely", "many moves; then as blocked")}]; }}
    z1 -> z2 -> z3 -> z4 [style=invis];
  }}
  {{ rank=same; temp -> start [style=invis]; }}
  temp -> z2 [lhead=cluster_z, style=dashed, color="{ORANGE}"]; start -> z3 [lhead=cluster_z];
  tab [label={lab("2  tables", "mⱼₖ from the transition counts nⱼₖ", "(Chinese restaurant franchise)")}];
  ovr [fillcolor="{VIOLET_BG}", color="{VIOLET}", label={lab("sticky only: overrides", "tables that owe their dish", "to the self-transition bias")}];
  hyp [label={lab("3  concentrations", "S, γ by auxiliary variables;", "sticky: ρ ~ Beta")}];
  z2 -> tab [ltail=cluster_z]; tab -> ovr [constraint=false]; tab -> hyp; ovr -> hyp;
  z4 -> ovr [style=invis];
  {{ rank=same; tab; ovr; }}
  beta [label={lab("4  global weights β", "weak limit: Dir(γ/K + mₖ)")}];
  bet2 [fillcolor="{VIOLET_BG}", color="{VIOLET}", label={lab("direct, beam: exact HDP", "Dir(m₁, m₂, …, γ), the rest", "broken off when it is needed")}];
  row [label={lab("5  transition rows", "Πⱼ ~ Dir(S((1−ρ)β + ρδⱼ) + nⱼ)", "finite: Dir(1 + nⱼ), no steps 2–4")}];
  emi [label={lab("6  emissions", "(μₖ, σₖ²) ~ NIG,  leaves (aₖ, sₖ²) ~ NIG")}];
  keep [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("draw kept", "after burn-in, thinned")}];
  hyp -> beta; hyp -> bet2; beta -> row; bet2 -> row;
  {{ rank=same; beta; bet2; }}
  {{ rank=same; row; emi; keep; }}
  row -> emi -> keep;
  emi -> start [label=" next sweep", constraint=false, color="{BLUE}", fontcolor="{BLUE}", style=dashed];
}}
"""


# ---------------------------------------------------------------------------------- 13
def exact_chain() -> str:
    """How the properties of the filter learner's sampler are computed instead of estimated."""
    return f"""digraph ex {{
{HEADER}
  rankdir=TB; nodesep=0.26; ranksep=0.38; newrank=true;
  label=<<B>The sampler written down: from a gallery to every property of its Markov chain</B>>; labelloc=t; fontsize=13;
  d [fillcolor="{DATA_BG}", label={lab("gallery of J pairs", "amplitudes Y and precisions W, J × 7 bins")}];
  e [label={lab("evidence of the 127 sets of bins", "p(Y in one level), NIG closed form")}];
  h [label={lab("prior of the 877 partitions", "weak-limit HDP-HMM, α and γ", "integrated on a grid")}];
  t [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("posterior π on 877 partitions", "also with the likelihood", "raised to a power b")}];
  p [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("seven updates P₁ … P₇", "bin t redrawn given the other six:", "projections, sparse, reversible")}];
  k [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("one sweep K = P₁ P₂ … P₇", "877 × 877, not reversible;", "random order: reversible")}];
  q [fillcolor="{VIOLET_BG}", color="{VIOLET}", label={lab("split–merge moves", "two blocks joined or one", "divided in a single step")}];
  a [fillcolor="{ORANGE_BG}", color="{ORANGE}", label={lab("coordinate ascent", "limit b → ∞: every update", "takes the best block")}];
  m1 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("eigenvalues", "relaxation time")}];
  m2 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("powers of K", "distance to π,", "mixing time")}];
  m3 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("linear systems", "hitting times")}];
  m4 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("Poisson equation", "variance of a", "run's average")}];
  m5 [fillcolor="{OUT_BG}", color="{GREEN}", label={lab("local maxima", "and their basins")}];
  r [fillcolor="{DATA_BG}", label={lab("repository's sampler", "4,000 runs from two starts,", "law after every sweep")}];
  {{ rank=same; e; h; }}
  d -> e -> t; h -> t; t -> p; p -> k; p -> a; t -> q [style=dashed]; q -> k [style=dashed, constraint=false];
  {{ rank=same; p; q; }} {{ rank=same; k; a; }}
  k -> m1; k -> m2; k -> m3; k -> m4; a -> m5;
  {{ rank=same; m1; m2; m3; m4; m5; }}
  r -> m2 [style=dashed, label=" compared", constraint=false]; m2 -> r [style=invis];
}}
"""


# ---------------------------------------------------------------------------------- 14
def process_family() -> str:
    """Twelve synthetic processes: where each one departs from the plain hidden Markov model."""
    box = lambda n, t, *l: f'{n} [label={lab(t, *l)}];'
    return f"""digraph pf {{
{HEADER}
  rankdir=LR; nodesep=0.14; ranksep=0.50; newrank=true;
  label=<<B>Twelve synthetic processes and the part of the model that each one stresses</B>>; labelloc=t; fontsize=13;
  subgraph cluster_model {{ label=<<B>hidden Markov model assumed by every learner</B>>; style=rounded; color="{INK2}";
    m1 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("number of states", "K")}];
    m2 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("transitions", "zₜ ~ Π[zₜ₋₁, ·], the same at every t")}];
    m3 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("dwell times", "geometric")}];
    m4 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("emissions", "yₜ ~ N(μₖ, σₖ²)")}];
    m5 [fillcolor="{BLUE_BG}", color="{BLUE}", label={lab("noise", "independent given the states")}];
    m1 -> m2 -> m3 -> m4 -> m5 [style=invis];
    {{ rank=same; m1; m2; m3; m4; m5; }}
  }}
  subgraph cluster_in {{ label=<<B>inside the model</B>>; style=rounded; color="{GREEN}"; fontcolor="{GREEN}";
    node [fillcolor="{OUT_BG}", color="{GREEN}"];
    {box("p1", "persistent", "4 states, self-transition 0.95")}
    {box("p2", "fast switching", "states drawn independently")}
    {box("p3", "cyclic", "states 2 and 4 emit the same law")}
    {box("p4", "rare state", "1 % of the time")}
    {box("p5", "overlapping states", "neighbours 1.2 s.d. apart")}
    {box("p6", "eight states", "new sparse matrix each time")}
    {box("p7", "drawn from the HDP", "parameters from the prior itself")}
    {box("p8", "left to right", "20 short sequences, absorbing end")}
  }}
  subgraph cluster_out {{ label=<<B>outside the model</B>>; style=rounded; color="{ORANGE}"; fontcolor="{ORANGE}";
    node [fillcolor="{ORANGE_BG}", color="{ORANGE}"];
    {box("q1", "drifting transitions", "self-transition 0.99 → 0.60")}
    {box("q2", "semi-Markov dwell times", "1 + Poisson(19) steps")}
    {box("q3", "heavy-tailed noise", "Student t, 3 degrees of freedom")}
    {box("q4", "autocorrelated noise", "AR(1), coefficient 0.7")}
  }}
  edge [dir=none];
  p6 -> m1; p7 -> m1; p1 -> m2; p2 -> m2; p3 -> m2; p8 -> m2; p4 -> m4; p5 -> m4;
  m2 -> q1; m3 -> q2; m4 -> q3; m5 -> q4;
}}
"""


# ---------------------------------------------------------------------------------- 15
def wavelet_forest_png() -> None:
    """Quad-tree of the wavelet coefficients (one orientation) and the chains that the method cuts out of it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Polygon
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.6), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.06})
    # planes in an oblique projection: (column, row) of a unit square -> page
    H = {3: 9.0, 2: 6.35, 1: 3.55, 0: 0.35}
    W, sh, tl = 6.6, 0.42, 0.34
    P = lambda l, x, y: (W * (x - 0.5) + sh * W * (y - 0.5), H[l] - tl * W * (y - 0.5))
    ax = axes[0]
    n = {3: 2, 2: 4, 1: 8, 0: 16}
    name = {3: "level 3", 2: "level 2", 1: "level 1", 0: "level 0"}
    col = {3: "#d5e6fb", 2: "#d5e6fb", 1: "#d5e6fb", 0: "#dff2e3"}
    rng = np.random.default_rng(12)
    # one hidden Markov tree with three states, drawn from the root down
    A = np.array([[0.88, 0.12, 0.0], [0.12, 0.74, 0.14], [0.0, 0.26, 0.74]])
    z = {3: np.array([[2, 0], [1, 1]])}
    for l in (2, 1, 0):
        up = np.repeat(np.repeat(z[l + 1], 2, 0), 2, 1) if l else z[1]
        z[l] = np.array([[rng.choice(3, p=A[v]) for v in r] for r in up])
    sc = ["#9cc3f5", "#f2a600", "#ec4647"]
    for l in (0, 1, 2, 3):
        m = n[l] if l else 8                                           # level 0: one leaf (2 x 2 block) per level-1 node
        for r in range(m):
            for c in range(m):
                q = [P(l, (c + a) / m, (r + b) / m) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                on = r < m // 2 and c < m // 2
                ax.add_patch(Polygon(q, closed=True, facecolor=col[l], edgecolor="white" if l else "#a9cfb0", lw=1.0, alpha=1.0 if on else 0.55, zorder=1))
        q = [P(l, a, b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        ax.add_patch(Polygon(q, closed=True, fill=False, edgecolor=BLUE if l else GREEN, lw=1.2, zorder=2))
        x, y = P(l, 1.0, 0.5)
        ax.text(x + 1.75, y + 0.05, f"{name[l]}", fontsize=11, fontweight="bold", color=INK, va="center")
        ax.text(x + 1.75, y - 0.42, "log₂(1 + |W|) observed" if l else "2 × 2 values w per leaf,\nw = gain · t + noise,\nhidden", fontsize=9, color=INK2, va="center" if l else "top")
    cen = lambda l, r, c: P(l, (c + 0.5) / (n[l] if l else 8), (r + 0.5) / (n[l] if l else 8))
    for l in (3, 2, 1):                                                # edges of the tree below the first level-3 node
        k = n[l] // 2
        for r in range(k):
            for c in range(k):
                kids = [(2 * r + a, 2 * c + b) for a in (0, 1) for b in (0, 1)] if l > 1 else [(r, c)]
                for a, b in kids:
                    (x0, y0), (x1, y1) = cen(l, r, c), cen(l - 1, a, b)
                    ax.plot([x0, x1], [y0, y1], color="#7a7a7a", lw=1.0 if l > 1 else 0.7, zorder=3, alpha=0.9)
    for l in (3, 2, 1, 0):
        k = (n[l] if l else 8) // 2
        for r in range(k):
            for c in range(k):
                x, y = cen(l, r, c)
                ax.scatter([x], [y], s={3: 190, 2: 105, 1: 52, 0: 34}[l], color=sc[z[l][r, c]], edgecolor="white", lw=0.9, zorder=4, marker="o" if l else "s")
    ax.set_title("Hidden Markov tree: every coefficient is one node", fontsize=12, color=INK)
    ax.set_xlim(-5.3, 7.9)
    ax.set_ylim(-1.6, 10.9)
    # ---- chains
    ax = axes[1]
    lev = [9.0, 6.35, 3.55, 0.35]
    show = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)]
    for i, (r, c) in enumerate(show):
        x = 0.7 + i * 0.86
        st = [z[3][0, 0], z[2][r // 2, c // 2], z[1][r, c], z[0][r, c]]
        ax.plot([x, x], [lev[0], lev[3]], color="#7a7a7a", lw=1.0, zorder=1)
        for k, v in enumerate(st):
            ax.scatter([x], [lev[k]], s=[190, 105, 52, 34][k], color=sc[v], edgecolor="white", lw=0.9, zorder=3, marker="o" if k < 3 else "s")
    x0, x1 = 0.7, 0.7 + 7 * 0.86
    ax.annotate("", xy=(x0 - 0.3, 9.62), xytext=(x1 + 0.3, 9.62), arrowprops=dict(arrowstyle="|-|", color=RED, lw=1.2, mutation_scale=4))
    ax.text((x0 + x1) / 2, 9.85, "one coefficient, counted 16 times", ha="center", fontsize=9.5, color=RED)
    for a in (0, 4):
        ax.annotate("", xy=(0.7 + a * 0.86 - 0.3, 6.95), xytext=(0.7 + (a + 3) * 0.86 + 0.3, 6.95), arrowprops=dict(arrowstyle="|-|", color=RED, lw=1.2, mutation_scale=4))
        ax.text(0.7 + (a + 1.5) * 0.86, 7.28, "one, counted 4 times", ha="center", va="center", fontsize=9.5, color=RED, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.text((x0 + x1) / 2, -0.75, "one chain 3 → 2 → 1 → 0 per level-1 coefficient\n(8 of the 16 shown)", ha="center", va="center", fontsize=9.5, color=INK2)
    ax.set_title("Chains of the method: independent paths through the tree", fontsize=12, color=INK)
    ax.set_xlim(-0.2, 7.6)
    ax.set_ylim(-1.6, 10.9)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", lw=0, ms=9, color=c, label=t) for c, t in zip(sc, ("state 1: small coefficients", "state 2: medium", "state 3: large"))],
                   loc="lower left", bbox_to_anchor=(0.0, -0.08), ncols=3, frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.2)
    for a in axes:
        a.axis("off")
    save(fig, "wavelet_forest", dpi=170, bbox_inches="tight")
    print("wrote wavelet_forest")



def main() -> None:
    render("pipeline_overview", pipeline_overview())
    render("filter_bank", filter_bank())
    graphical_model_png()
    render("blocked_gibbs_cycle", gibbs_cycle())
    two_state_png()
    render("sequential_learning", sequential())
    render("gibbs_workflow", gibbs_workflow())
    render("dp_hierarchy", dp_hierarchy())
    render("filter_design_workflow", filter_design_workflow())
    render("stochastic_study", stochastic_study())
    render("one_pass_four_ways", one_pass_four_ways())
    render("sampler_family", sampler_family())
    render("exact_chain", exact_chain())
    render("process_family", process_family())
    wavelet_forest_png()


if __name__ == "__main__":
    main()
