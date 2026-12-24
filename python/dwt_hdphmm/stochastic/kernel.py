"""Python access to the C kernel ``_kernel.c`` (hidden Markov models on forests, Gibbs samplers, EM).

The kernel is compiled on first use with the system's C compiler (``cc``, ``gcc`` or ``clang``) and
cached next to this file, or in ``~/.cache/dwt_hdphmm`` when that folder is read-only.  It needs no
library beyond libc and libm.  The rest of the package does not depend on it.

Results are bit-identical for every compiler and CPU: see the note on reproducibility in the C file.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

__all__ = ["KernelRNG", "Cfg", "lib", "compile_kernel", "KMAX"]

KMAX = 64
SOURCE = Path(__file__).with_name("_kernel.c")
FLAGS = ["-std=c11", "-O3", "-march=native", "-ffp-contract=off", "-fno-math-errno", "-shared", "-fPIC"]


class Cfg(ct.Structure):
    """Mirror of ``cfg_t``; see the C file for the meaning of every field."""

    _fields_ = ([(k, ct.c_int64) for k in ("n", "K", "sweeps", "burn", "thin", "update", "trans_prior", "sticky",
                                           "fix_hyper", "leaf", "ktrue", "stop", "kout")]
                + [(k, ct.c_double) for k in ("m0", "k0", "a0", "b0", "r0", "l0", "c0", "d0", "a_S", "b_S", "a_g", "b_g",
                                              "a_rho", "b_rho", "c_dir", "stop_err")])


class _RNG(ct.Structure):
    _fields_ = [("s", ct.c_uint64 * 4), ("kind", ct.c_int64), ("n", ct.c_int64)]


def compile_kernel(out: Path, compiler: str | None = None, flags=None) -> Path:
    """Compile the kernel to the shared library ``out``."""
    cc = compiler or os.environ.get("CC") or next((c for c in ("cc", "gcc", "clang") if shutil.which(c)), None)
    if cc is None:
        raise RuntimeError("the study of chapters 16-18 needs a C compiler (cc, gcc or clang) on the PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        so = Path(tmp) / "kernel.so"
        cmd = [cc, *(FLAGS if flags is None else flags), "-o", str(so), str(SOURCE), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode and "-march=native" in cmd:                 # compilers without native tuning
            cmd.remove("-march=native")
            res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError("kernel compilation failed:\n" + res.stderr)
        so.replace(out)
    return out


def _processor() -> str:
    """What -march=native compiles for: a folder that several kinds of machine share keeps one library for each."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            return next(line for line in f if line.startswith(("flags", "Features")))
    except (OSError, StopIteration):
        return platform.processor()


def _library_path() -> Path:
    tag = hashlib.sha256(SOURCE.read_bytes() + " ".join([*FLAGS, platform.machine(), _processor()]).encode()).hexdigest()[:16]
    here = SOURCE.parent / "_build"
    try:
        here.mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=here):
            pass
    except OSError:
        here = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dwt_hdphmm"
    return here / f"kernel_{tag}.so"


_LIB = None


def load(path: Path) -> ct.CDLL:
    """Load a compiled kernel and declare its functions."""
    so = ct.CDLL(str(path))
    v, i8, f8, r, c = ct.c_void_p, ct.c_int64, ct.c_double, ct.POINTER(_RNG), ct.POINTER(Cfg)
    sig = {
        "rng_seed": (None, [r, i8, i8, i8]),
        "fill_uniform": (None, [r, i8, v]), "fill_normal": (None, [r, i8, v]),
        "fill_gamma": (None, [r, f8, i8, v]), "fill_dirichlet": (None, [r, v, i8, i8, v]),
        "eval_math": (None, [i8, i8, v, v]),
        "gibbs_run": (i8, [c, v, v, v, v, v, v, r] + [v] * 9 + [v] * 9),
        "da_run": (i8, [c, v, v, r, v, v, v, v, v, v, v, v, v, v, v]),
        "beam_run": (i8, [c, v, v, r, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v]),
        "em_run": (i8, [c, v, v, v, v, v, i8, i8, f8, r] + [v] * 9),
        "eval_loglik": (None, [i8, v, v, v, v, v, i8, i8, i8, v, v, i8, v]),
        "eval_smooth": (None, [i8, v, v, v, v, v, i8, i8, i8, v, v, v, v, v]),
        "eval_viterbi": (f8, [i8, v, v, v, v, v, i8, i8, v, v]),
        "sim_states": (None, [i8, v, i8, v, v, r, v]),
        "kernel_abi": (i8, []),
    }
    for name, (res, args) in sig.items():
        fn = getattr(so, name)
        fn.restype = res
        fn.argtypes = args
    if so.kernel_abi() != ct.sizeof(Cfg) * 1000 + ct.sizeof(_RNG):
        raise RuntimeError("kernel and Python disagree about the layout of the configuration")
    return so


def lib() -> ct.CDLL:
    """The compiled kernel (compiled on first use)."""
    global _LIB
    if _LIB is None:
        path = _library_path()
        if not path.exists():
            compile_kernel(path)
        _LIB = load(path)
    return _LIB


def ptr(a):
    """Pointer to the data of an array, NULL for None."""
    return None if a is None else a.ctypes.data


class KernelRNG:
    """Random numbers of the kernel: xoshiro256++ seeded from (seed, stream).

    ``kind=1`` selects the repository's portable MINSTD generator (:class:`dwt_hdphmm.rng.PortableRNG`),
    which the parity tests use.  Every experiment gives each data set and each chain a stream of its own.
    """

    def __init__(self, seed: int, stream: int = 0, kind: int = 0):
        self.c = _RNG()
        self.seed, self.stream = int(seed), int(stream)
        lib().rng_seed(ct.byref(self.c), self.seed, self.stream, int(kind))

    @property
    def n_drawn(self) -> int:
        return int(self.c.n)

    def _fill(self, fn, shape, *args):
        x = np.empty(shape, dtype=np.float64)
        fn(ct.byref(self.c), *args, x.size, x.ctypes.data)
        return x

    def uniform(self, shape=1):
        return self._fill(lib().fill_uniform, shape)

    def normal(self, shape=1):
        return self._fill(lib().fill_normal, shape)

    def gamma(self, a: float, shape=1):
        return self._fill(lib().fill_gamma, shape, float(a))

    def dirichlet(self, alpha, size: int = 1):
        alpha = np.ascontiguousarray(alpha, dtype=np.float64)
        x = np.empty((size, alpha.size))
        lib().fill_dirichlet(ct.byref(self.c), alpha.ctypes.data, alpha.size, size, x.ctypes.data)
        return x

    def beta(self, a: float, b: float, shape=1):
        ga = self.gamma(a, shape)
        return ga / (ga + self.gamma(b, shape))

    def integers(self, high: int, shape=1):
        return np.minimum((self.uniform(shape) * high).astype(np.int64), high - 1)

    def permutation(self, n: int):
        return np.argsort(self.uniform(n), kind="stable")


def eval_math(what: str, x):
    """The kernel's exp, log, lgamma and cos(2 pi x) (tests)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.empty_like(x)
    lib().eval_math({"exp": 0, "log": 1, "lgamma": 2, "cos2pi": 3}[what], x.size, x.ctypes.data, y.ctypes.data)
    return y
