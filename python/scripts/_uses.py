"""Which figure and which table of the documents uses a stored result?  Read off the source of the figure and table scripts.

``reproduce.py manifest`` writes the answer into results/MANIFEST.csv.  A figure uses the files that its function reads, or
that another function reads for it.  For the tables of make_tables.py the files are followed from variable to
variable, statement by statement, up to the entry of the table.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

HERE = Path(__file__).resolve().parent
READERS = {"csv", "npz"}                                               # helpers that take the name without its ending
FIGURES = {"make_figures.py": "", "figures_gibbs.py": "gibbs/", "figures_dp.py": "dp/", "figures_wavelets.py": "wavelets/",
           "figures_effects.py": "effects/", "figures_inference.py": "inference/", "figures_stochastic.py": "stochastic/",
           "make_animations.py": "motion/"}


def _name(call: ast.Call) -> str:
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def _reads(node: ast.AST, stored: dict) -> set:
    """Stored files that are named below ``node``; ``stored`` maps file names to paths."""
    out = set()
    for c in ast.walk(node):
        if isinstance(c, ast.Constant) and c.value in stored:
            out.add(stored[c.value])
        elif isinstance(c, ast.Call) and _name(c) in READERS and c.args and _entry(c.args[0]):
            out |= {stored[k] for k in stored if fnmatch(k, _entry(c.args[0]) + ".csv") or fnmatch(k, _entry(c.args[0]) + ".npz")}
    return out


def _local(node: ast.AST) -> set:
    """Names that comprehensions and lambdas below ``node`` bind for themselves."""
    out = set()
    for c in ast.walk(node):
        if isinstance(c, ast.comprehension):
            out |= {q.id for q in ast.walk(c.target) if isinstance(q, ast.Name)}
        elif isinstance(c, ast.Lambda):
            out |= {a.arg for a in c.args.args}
    return out


def _entry(node: ast.AST) -> str:
    """The text of a constant or f-string, with * for what is filled in: one table or picture per image or metric."""
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "*" for v in node.values)
    return node.value if isinstance(node, ast.Constant) else ""


def _functions(script: str) -> dict:
    tree = ast.parse((HERE / script).read_text(encoding="utf-8"))
    return {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}


def _closure(fns: dict, stored: dict) -> dict:
    """{function: files that it reads, or a function called by it: of the same script or of run_stochastic.py}"""
    fns = {**_functions("run_stochastic.py"), **fns}
    reads = {n: _reads(f, stored) for n, f in fns.items()}
    calls = {n: {_name(c) for c in ast.walk(f) if isinstance(c, ast.Call)} & set(fns) - {n} for n, f in fns.items()}
    for _ in fns:
        reads = {n: r.union(*(reads[c] for c in calls[n])) for n, r in reads.items()}
    return reads


def _pictures(f: ast.FunctionDef) -> list:
    out = []
    for c in ast.walk(f):
        if isinstance(c, ast.Call) and _name(c) == "save" and len(c.args) == 2:
            out += [_entry(c.args[1])] if _entry(c.args[1]) else []
        elif isinstance(c, ast.Call) and _name(c) == "Reel":           # a moving figure: Reel(name, title)
            out.append(_entry(c.args[0]))
    return out


def _tables(f: ast.FunctionDef, stored: dict, closure: dict) -> dict:
    """{table: files} of one function of make_tables.py"""
    seen: dict = defaultdict(set)
    out: dict = defaultdict(set)

    def files(node) -> set:
        r, own = _reads(node, stored), _local(node)
        for q in ast.walk(node):
            if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Load) and q.id not in own:
                r |= seen[q.id]
            elif isinstance(q, ast.Call) and _name(q) in closure:
                r |= closure[_name(q)]
        return r

    def bind(target, r, add=False):
        if isinstance(target, ast.Subscript) and getattr(target.value, "id", "") == "T":
            out[_entry(target.slice)] |= r
            return
        for q in ast.walk(target):
            if isinstance(q, ast.Name):
                seen[q.id] = (seen[q.id] if add or isinstance(target, (ast.Subscript, ast.Attribute)) else set()) | r

    def entries(d: ast.Dict):
        for k, v in zip(d.keys, d.values):
            if isinstance(k, ast.Constant):
                out[k.value] |= files(v)

    def walk(body):
        for s in body:
            if isinstance(s, ast.Assign):
                if any(getattr(t, "id", "") == "T" for t in s.targets) and isinstance(s.value, ast.Dict):
                    entries(s.value)
                    continue
                r = files(s.value)
                for t in s.targets:
                    bind(t, r)
            elif isinstance(s, ast.AnnAssign) and s.value is not None and getattr(s.target, "id", "") != "T":
                bind(s.target, files(s.value))
            elif isinstance(s, ast.AugAssign):
                bind(s.target, files(s.value), add=True)
            elif isinstance(s, ast.For):
                bind(s.target, files(s.iter))
                for _ in range(2):                                     # what one pass appends, the next one may read
                    walk(s.body)
            elif isinstance(s, (ast.If, ast.With)):
                walk(s.body)
                walk(getattr(s, "orelse", []))
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute):
                bind(s.value.func.value, set().union(*(files(a) for a in s.value.args), set()), add=True)      # rows.append(...)
            elif isinstance(s, ast.Return) and isinstance(s.value, ast.Dict):
                entries(s.value)

    walk(f.body)
    return out


def uses(paths: list) -> dict:
    """{path of a stored file: "figures and tables that use it"}; ``paths`` are relative to the repository."""
    stored = {Path(p).name: p for p in paths if p.startswith(("results/", "paper_results/")) and "/checkpoints/" not in p}
    pictures, tables = defaultdict(set), defaultdict(set)
    for script, folder in FIGURES.items():
        fns = _functions(script)
        closure = _closure(fns, stored)
        for n, f in fns.items():
            for p in _pictures(f):
                for r in closure[n]:
                    pictures[r].add(folder + p)
    docs = [HERE.parents[1] / "README.md", *(HERE.parents[1] / "docs").glob("*.md")]
    shown = {t for d in docs for t in re.findall(r"<!-- BEGIN:(\S+) -->", d.read_text(encoding="utf-8"))}
    fns = _functions("make_tables.py")
    closure = _closure(fns, stored)
    for f in fns.values():
        for t, rs in _tables(f, stored, closure).items():
            for r in rs:
                tables[r] |= {n for n in shown if fnmatch(n, t)}
    for r in [p for p in paths if p.startswith("results/benchmark/")] + [stored[k] for k in ("processes.csv", "processes_smoothing.csv") if k in stored]:
        tables[r] |= {"st_leaderboard", "st_leaderboard_top"} & shown  # by way of benchmark_reference.csv
    join = lambda title, s: f"{title}{'s' * (len(s) > 1)} {', '.join(sorted(s))}" if s else ""
    return {p: "; ".join(filter(None, (join("figure", pictures[p]), join("table", tables[p])))) for p in paths}


if __name__ == "__main__":
    from reproduce import ROOT, tracked
    for k, v in uses([p.relative_to(ROOT).as_posix() for p in tracked()]).items():
        if v or (k.startswith("results/") and "checkpoints" not in k):
            print(f"{k:50s} {v or '-'}")
