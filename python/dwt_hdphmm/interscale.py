"""Inter-scale dependency model (Sect. 2-C): HDP-HMM over coarse-to-fine wavelet chains.

For every level-1 coefficient of the LR image and every orientation, the
quad-tree path through levels 3 -> 2 -> 1 -> 0 forms a chain (Fig. 5:
W_i^{k-1} -> W_i^k).  Hidden states sit on the chain nodes; the observed states
are the coarse coefficients and the hidden finest node is level 0:

    node 0 (level 3) : y = std. log2(1 + |W_3(r//4, c//4)|)    Gaussian emission
    node 1 (level 2) : y = std. log2(1 + |W_2(r//2, c//2)|)    Gaussian emission
    node 2 (level 1) : y = std. log2(1 + |W_1(r, c)|)          Gaussian emission
    node 3 (level 0) : the 2x2 children (w_c, t_c) of (r, c)   regression emission
                       w_c ~ N(a_k t_c, s2_k)  (training only; hidden at test time)

``t_c`` is the trans-band estimate of the child and ``w_c`` the true level-0
coefficient (detail of the HR residual that the LL path leaves).  The state of
node 3 selects a gain ``a_k``; the HDP lets the data decide how many gain
regimes (hidden states) exist, and the transition matrix carries the
inter-scale dependency from the observed coarse states to the hidden finest
state ("hidden states of the HMM correspond to the finer scale of DWT, and
observed states correspond to the coarse scale").

Prediction for a test image (Bayesian model averaging over kept sweeps):

    P(z_0 = k | y_3, y_2, y_1) = sum_j alpha_1(j) Pi[j, k],     G = sum_k P(z_0 = k) a_k,
    W_0_hat(child) = G(parent) * t(child).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .dwt import dwt2, wavedec2, wzp
from .hdphmm import HDPHMM, HDPHMMConfig, LOG2PI, two_state_assignment
from .rng import PortableRNG
from .transband import ORIENTATIONS, transband


@dataclass
class InterscaleConfig:
    sweeps: int = 150
    burn_in: int = 75
    thin: int = 15
    max_chains_per_pair: int = 512
    hdp: HDPHMMConfig = field(default_factory=lambda: HDPHMMConfig(
        K=12, alpha=1.0, gamma=1.0, m0=0.0, k0=0.01, a0=2.0, b0=0.05,
        leaf=True, r0=0.0, l0=1.0, c0=2.0, d0=1.0))
    gain_model: str = "hdp"              # "hdp" | "constant" | "edge" | "none" | "oracle"
    edge_gain: float = float(np.sqrt(2.0))  # fixed gain of the "edge" variant (step-edge decay)
    transband_mode: str = "paper"        # "paper" | "spline"
    alignment: str = "centered"          # "centered" | "grid"
    mode: str = "symmetric"


@dataclass
class OrientationModel:
    mean: np.ndarray                     # (3,) standardisation of levels 3,2,1
    std: np.ndarray
    samples: list                        # kept HDPHMMState snapshots
    constant_gain: float
    n_states_trace: list
    loglik_trace: list
    final_z: np.ndarray | None = None
    n_chains: int = 0


@dataclass
class InterscaleModel:
    orient: dict                         # "LH" / "HL" / "HH" -> OrientationModel
    cfg: InterscaleConfig
    seconds: float = 0.0


# ------------------------------------------------------------------------- features
def chain_observations(dec: dict, o: int) -> np.ndarray:
    """Raw log-magnitudes (N x 3) of the chains (levels 3, 2, 1) for orientation o."""
    B1, B2, B3 = dec[1][o], dec[2][o], dec[3][o]
    n1, m1 = B1.shape
    r = np.arange(n1)[:, None]
    c = np.arange(m1)[None, :]
    y1 = np.log2(1.0 + np.abs(B1))
    y2 = np.log2(1.0 + np.abs(B2[r // 2, c // 2]))
    y3 = np.log2(1.0 + np.abs(B3[r // 4, c // 4]))
    return np.stack([y3.ravel(), y2.ravel(), y1.ravel()], axis=1)


def children(B0: np.ndarray) -> np.ndarray:
    """(2n x 2m) level-0 band -> (n*m x 4) children in the order (0,0),(0,1),(1,0),(1,1)."""
    return np.stack([B0[0::2, 0::2].ravel(), B0[0::2, 1::2].ravel(),
                     B0[1::2, 0::2].ravel(), B0[1::2, 1::2].ravel()], axis=1)


def upsample_parent(G: np.ndarray) -> np.ndarray:
    """Copy a level-1 map to its 2x2 children."""
    return np.repeat(np.repeat(G, 2, axis=0), 2, axis=1)


def residual_details(X: np.ndarray, Y: np.ndarray, h, mode: str = "symmetric"):
    """True level-0 detail sub-bands that the LL path (wavelet zero padding) leaves out."""
    R = Y - wzp(X, h, mode)
    _, LH, HL, HH = dwt2(R, h, mode)
    return LH, HL, HH


def training_chains(pairs, h, cfg: InterscaleConfig):
    """Collect chains, trans-band shapes and targets for the three orientations."""
    data = {o: ([], [], []) for o in ORIENTATIONS}
    for j, (X, Y) in enumerate(pairs):
        dec = wavedec2(X, h, 3, cfg.mode)
        W0 = residual_details(X, Y, h, cfg.mode)
        for o, name in enumerate(ORIENTATIONS):
            T = transband(dec[1][o], name, cfg.transband_mode, cfg.alignment)
            obs = chain_observations(dec, o)
            Wc = children(W0[o])
            Tc = children(T)
            N = obs.shape[0]
            stride = max(1, int(np.ceil(N / cfg.max_chains_per_pair)))
            sel = np.arange(j % stride, N, stride)
            data[name][0].append(obs[sel])
            data[name][1].append(Wc[sel])
            data[name][2].append(Tc[sel])
    return {o: tuple(np.vstack(v) for v in data[o]) for o in ORIENTATIONS}


# --------------------------------------------------------------------------- training
def train_interscale(pairs, h, cfg: InterscaleConfig, rng: PortableRNG, verbose: bool = False
                     ) -> InterscaleModel:
    t0 = time.perf_counter()
    chains = training_chains(pairs, h, cfg)
    out = {}
    for name in ORIENTATIONS:
        obs, Wc, Tc = chains[name]
        mean = obs.mean(axis=0)
        std = obs.std(axis=0) + 1e-12
        Ys = (obs - mean) / std
        Y4 = np.hstack([Ys, np.full((Ys.shape[0], 1), np.nan)])
        leaf = (Wc, Tc)
        const_gain = float(np.sum(Tc * Wc) / max(np.sum(Tc * Tc), 1e-12))
        samples, ns, ll, z = [], [], [], None
        if cfg.gain_model == "hdp":
            model = HDPHMM(cfg.hdp, rng)
            z3 = two_state_assignment(Ys, 0.0)              # blue (large) / red (small) start
            z = np.hstack([z3, z3[:, 2:3]])                  # finest node starts with its parent
            model.init_params_from_assignment(Y4, z, leaf)
            for it in range(cfg.sweeps):
                z = model.sweep(Y4, leaf, z)
                if it >= cfg.burn_in and (it - cfg.burn_in) % cfg.thin == 0:
                    samples.append(model.snapshot())
            ns, ll = list(model.log.n_states), list(model.log.loglik)
            if verbose:
                print(f"  {name}: {Ys.shape[0]} chains, occupied states {ns[-1]}, "
                      f"kept samples {len(samples)}")
        out[name] = OrientationModel(mean, std, samples, const_gain, ns, ll, z, Ys.shape[0])
    return InterscaleModel(out, cfg, time.perf_counter() - t0)


# -------------------------------------------------------------------------- inference
def forward_gain(state, Ys: np.ndarray) -> np.ndarray:
    """Predictive gain sum_k P(z_0 = k | y_3, y_2, y_1) a_k for one posterior sample."""
    L = -0.5 * (LOG2PI + np.log(state.sig2))[None, None, :] \
        - (Ys[:, :, None] - state.mu[None, None, :]) ** 2 / (2.0 * state.sig2[None, None, :])
    lik = np.exp(L - L.max(axis=2, keepdims=True))
    a = state.pi0[None, :] * lik[:, 0, :] + 1e-300
    a /= a.sum(axis=1, keepdims=True)
    for t in range(1, Ys.shape[1]):
        a = (a @ state.Pi) * lik[:, t, :] + 1e-300
        a /= a.sum(axis=1, keepdims=True)
    p0 = a @ state.Pi
    return p0 @ state.ra


def state_posterior(state, Ys: np.ndarray) -> np.ndarray:
    """P(z_0 = k | coarse chain) for visualisation (N x K)."""
    L = -0.5 * (LOG2PI + np.log(state.sig2))[None, None, :] \
        - (Ys[:, :, None] - state.mu[None, None, :]) ** 2 / (2.0 * state.sig2[None, None, :])
    lik = np.exp(L - L.max(axis=2, keepdims=True))
    a = state.pi0[None, :] * lik[:, 0, :] + 1e-300
    a /= a.sum(axis=1, keepdims=True)
    for t in range(1, Ys.shape[1]):
        a = (a @ state.Pi) * lik[:, t, :] + 1e-300
        a /= a.sum(axis=1, keepdims=True)
    return a @ state.Pi


def predict_details(X: np.ndarray, h, model: InterscaleModel, Y_true: np.ndarray | None = None):
    """Level-0 detail sub-bands (LH0, HL0, HH0) of the HR image and the gain maps."""
    cfg = model.cfg
    dec = wavedec2(X, h, 3, cfg.mode)
    if cfg.gain_model == "none":
        z = np.zeros_like(X, dtype=np.float64)
        return (z, z.copy(), z.copy()), None, None
    if cfg.gain_model == "oracle":
        if Y_true is None:
            raise ValueError("oracle sub-bands need the HR image")
        return residual_details(X, Y_true, h, cfg.mode), None, None
    bands, gains, shapes = [], [], []
    for o, name in enumerate(ORIENTATIONS):
        T = transband(dec[1][o], name, cfg.transband_mode, cfg.alignment)
        om = model.orient[name]
        n1, m1 = dec[1][o].shape
        if cfg.gain_model == "edge":
            G = np.full((n1, m1), cfg.edge_gain)
        elif cfg.gain_model == "constant" or not om.samples:
            G = np.full((n1, m1), om.constant_gain)
        else:
            Ys = (chain_observations(dec, o) - om.mean) / om.std
            g = np.zeros(Ys.shape[0])
            for st in om.samples:
                g += forward_gain(st, Ys)
            G = (g / len(om.samples)).reshape(n1, m1)
        bands.append(upsample_parent(G) * T)
        gains.append(G)
        shapes.append(T)
    return tuple(bands), tuple(gains), tuple(shapes)
