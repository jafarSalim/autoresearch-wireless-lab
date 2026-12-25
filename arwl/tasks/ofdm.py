"""OFDM channel estimation from comb pilots, with a delay spread that changes from frame to frame.

64 subcarriers, a pilot on every fourth (16 pilots), a 16-tap Rayleigh channel whose exponential
power-delay profile has an rms spread drawn per frame from 1 to 6 taps, and an SNR drawn per frame
from 0 to 25 dB. The network sees the least-squares estimates at the pilots (and optionally the
SNR) and returns the channel on all 64 subcarriers. Score: NMSE in dB, averaged over test SNRs of
0, 5, 10, 15, 20 and 25 dB (lower is better).

References computed on the same frames:
* LS + linear interpolation between pilots (what a cheap receiver does);
* LMMSE with the *average* channel statistics and the true SNR (a good receiver that cannot know
  each frame's delay spread);
* genie LMMSE that knows each frame's delay spread: not reachable in practice, a ceiling.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import Task, db, fit, init_seed, mlp

N, L, STEP = 64, 16, 4
PILOTS = np.arange(0, N, STEP)
TEST_SNRS = (0, 5, 10, 15, 20, 25)
TAU_LO, TAU_HI = 1.0, 6.0


def pdp(tau: np.ndarray) -> np.ndarray:
    p = np.exp(-np.arange(L)[None, :] / np.asarray(tau)[:, None])
    return p / p.sum(1, keepdims=True)


def frames(rng: np.random.Generator, n: int, snr_db=None):
    tau = rng.uniform(TAU_LO, TAU_HI, n)
    p = pdp(tau)
    h = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) * np.sqrt(p / 2)
    H = np.fft.fft(h, N, axis=1)
    snr = rng.uniform(0, 25, n) if snr_db is None else np.full(n, float(snr_db))
    s2 = 10 ** (-snr / 10)
    noise = (rng.standard_normal((n, len(PILOTS))) + 1j * rng.standard_normal((n, len(PILOTS)))) * np.sqrt(s2[:, None] / 2)
    return H, H[:, PILOTS] + noise, snr, tau


def interp(hp: np.ndarray) -> np.ndarray:
    """Circular linear interpolation between pilots (the DFT channel is periodic in frequency)."""
    k = np.arange(N)
    i0 = (k // STEP) % len(PILOTS)
    i1 = (i0 + 1) % len(PILOTS)
    w = (k % STEP) / STEP
    return hp[:, i0] * (1 - w) + hp[:, i1] * w


def _corr(p: np.ndarray):
    """Frequency correlation of H for a power-delay profile p: R[k, m] = sum_l p_l e^{-j2pi(k-m)l/N}."""
    k = np.arange(N)
    E = np.exp(-2j * np.pi * np.outer(k, np.arange(L)) / N)
    return (E * p) @ E.conj().T


def lmmse(hp: np.ndarray, snr: np.ndarray, p: np.ndarray) -> np.ndarray:
    R = _corr(p)
    Rhp, Rpp = R[:, PILOTS], R[np.ix_(PILOTS, PILOTS)]
    out = np.empty((hp.shape[0], N), complex)
    for s in np.unique(snr):
        m = snr == s
        W = Rhp @ np.linalg.inv(Rpp + 10 ** (-s / 10) * np.eye(len(PILOTS)))
        out[m] = hp[m] @ W.T
    return out


AVG_PDP = pdp(np.linspace(TAU_LO, TAU_HI, 501)).mean(0)


def nmse_db(est, H) -> float:
    return db(np.mean(np.abs(est - H) ** 2) / np.mean(np.abs(H) ** 2))


class OFDMChannelEstimation(Task):
    def __init__(self, n_train=16000, n_test_per_snr=2000):
        super().__init__(
            name="ofdm",
            title="OFDM channel estimation (64 subcarriers, 16 pilots, varying delay spread)",
            metric="NMSE (dB)", higher_is_better=False, min_effect=0.10,
            space={"arch": ["mlp", "residual"], "width": [64, 128, 256, 512], "depth": [1, 2, 3, 4],
                   "act": ["relu", "gelu", "tanh", "silu"], "lr": [3e-4, 1e-3, 3e-3, 1e-2],
                   "epochs": [5, 10, 20, 30], "batch": [64, 128, 256, 512], "wd": [0.0, 1e-5, 1e-4, 1e-3],
                   "snr_input": [False, True]},
            default={"arch": "mlp", "width": 64, "depth": 1, "act": "relu", "lr": 1e-3, "epochs": 5,
                     "batch": 256, "wd": 0.0, "snr_input": False})
        self.n_train, self.n_test = n_train, n_test_per_snr

    def data(self, seed: int):
        rng = np.random.default_rng(10_000 + seed)
        tr = frames(rng, self.n_train)
        te = [frames(rng, self.n_test, s) for s in TEST_SNRS]
        return tr, te

    @staticmethod
    def _features(hp, snr, use_snr):
        x = np.concatenate([hp.real, hp.imag], 1)
        if use_snr:
            x = np.concatenate([x, (snr[:, None] - 12.5) / 7.5], 1)
        return torch.tensor(x, dtype=torch.float32)

    def run(self, cfg, seed, device=None):
        device = device or torch.device("cpu")
        (H, hp, snr, _), te = self.data(seed)
        init_seed(seed, cfg)
        x = self._features(hp, snr, cfg["snr_input"])
        base = interp(hp) if cfg["arch"] == "residual" else np.zeros_like(H)
        y = torch.tensor(np.concatenate([(H - base).real, (H - base).imag], 1), dtype=torch.float32)
        model = fit(mlp(x.shape[1], 2 * N, cfg["width"], cfg["depth"], cfg["act"]), x, y, cfg, seed, nn.MSELoss(), device)
        scores = []
        with torch.no_grad():
            for Ht, hpt, snrt, _ in te:
                out = model(self._features(hpt, snrt, cfg["snr_input"]).to(device)).cpu().numpy()
                est = out[:, :N] + 1j * out[:, N:] + (interp(hpt) if cfg["arch"] == "residual" else 0)
                scores.append(nmse_db(est, Ht))
        return float(np.mean(scores))

    def baselines(self, seed):
        _, te = self.data(seed)
        ls = np.mean([nmse_db(interp(hp), H) for H, hp, _, _ in te])
        avg = np.mean([nmse_db(lmmse(hp, s, AVG_PDP), H) for H, hp, s, _ in te])
        genie = []
        for H, hp, s, tau in te:                       # per-frame statistics: group frames by tau bin
            est = np.empty_like(H)
            bins = np.clip(((tau - TAU_LO) / (TAU_HI - TAU_LO) * 100).astype(int), 0, 99)
            for b in np.unique(bins):
                m = bins == b
                est[m] = lmmse(hp[m], s[m], pdp(np.array([TAU_LO + (b + 0.5) / 100 * (TAU_HI - TAU_LO)]))[0])
            genie.append(nmse_db(est, H))
        return {"LS + linear interpolation": float(ls), "LMMSE, average statistics": float(avg),
                "Genie LMMSE (knows each frame's delay spread)": float(np.mean(genie))}
