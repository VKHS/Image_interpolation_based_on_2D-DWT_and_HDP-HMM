"""Side examples that explain the building blocks of the method on small, transparent problems.

* :mod:`~dwt_hdphmm.examples.gibbs`    Gibbs sampling: bivariate normal, finite mixture,
  single-site vs blocked (FFBS) state updates of an HMM, label matching.
* :mod:`~dwt_hdphmm.examples.dp`       Dirichlet distribution, stick breaking, Dirichlet process,
  Chinese restaurant process, DP mixture (collapsed Gibbs), hierarchical DP, Chinese restaurant
  franchise, Chinese restaurant table (CRT) distribution, weak-limit approximation.
* :mod:`~dwt_hdphmm.examples.wavelets` cascade algorithm (scaling functions and wavelets),
  perfect-reconstruction checks, interpolation kernels, coefficient-design landscapes,
  sub-band statistics.
* :mod:`~dwt_hdphmm.examples.targets`  synthetic test images (slanted edge, bar chart, dead leaves,
  fractal noise, rotated checkerboard, Shepp-Logan phantom, blobs, rendered document).
* :mod:`~dwt_hdphmm.examples.effects`  measurements of the effect of an interpolator: MTF from a
  slanted edge, radial power spectrum, grating modulation, ramp reproduction, white-noise gain.

All random draws come from :class:`~dwt_hdphmm.rng.PortableRNG`, so every example is
reproducible and the MATLAB demos follow the same streams.
"""
