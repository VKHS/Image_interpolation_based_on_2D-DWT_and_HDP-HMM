"""Imported by every experiment script before NumPy: the settings under which a run repeats bit for bit.

Four things differ between processors in the last bit of a result, and each is set to what nearly every x86-64 processor has:

* **Threads.**  A matrix product that is split between threads rounds differently, so there is one thread.
* **Matrix kernels.**  OpenBLAS chooses its kernels by processor type.  The least-squares fits of the filter learner stop after a
  fixed number of steps and pass the rounding on: two processor types give amplitudes that differ by 1e-8.  The AVX2 kernels
  ("Haswell") give the same bits on all processors that have them.
* **Block sizes.**  On AMD Zen 4 and Zen 5 the OpenBLAS of NumPy 2.5 (0.3.34) sets block sizes of its own, also for the AVX2
  kernels, which then crash in the first product of large matrices.  It recognises these processors by their 1 MB of L2 cache.
  With 512 kB stated here it keeps the usual block sizes, and the bits are those of all other processors.
* **Elementary functions.**  On processors with AVX-512 NumPy takes exp, log and power from another library, and one exp in twenty
  comes out one bit away.  These units are switched off.

The samplers and EM of chapters 16-18 need none of this: their C kernel has its own arithmetic (docs/19, Sect. 19.2).
Settings that were made before are kept, for example ``OPENBLAS_CORETYPE=SkylakeX python python/scripts/...``.
"""

import os
import platform


def has_avx2() -> bool:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            return any("avx2" in line.split() for line in f if line.startswith("flags"))
    except OSError:
        pass
    if platform.system() == "Windows":
        import ctypes
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    return False


for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
if platform.machine().lower() in ("x86_64", "amd64") and has_avx2():
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
    os.environ.setdefault("OPENBLAS_L2_SIZE", "512")
    # the names of the AVX-512 units in NumPy 2.4 and later (X86_V4) and before; a version ignores the names that it does not know
    os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V4 AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR")
