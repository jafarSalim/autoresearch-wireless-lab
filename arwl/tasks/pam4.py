"""Equalising a short-reach optical link: 56 GBd PAM4 over 4 km of standard fibre, direct detection.

The transmitter drives a Mach-Zehnder modulator (sine transfer, 90% of its range, so the outer
levels are compressed) through a bandwidth-limited driver (Gaussian, 0.55 x baud). The C-band fibre
adds 68 ps/nm of chromatic dispersion, and the square-law photodiode turns that into
frequency-selective power fading and signal-signal beating: a nonlinear channel with memory, the
classic case for neural equalisers in data-centre links. Receiver: 0.7 x baud electrical filter,
thermal noise (24 dB electrical SNR), 2 samples per symbol. Score: log10 of the bit error rate on
131,072 test symbols (lower is better; the 3.8e-3 hard-decision FEC threshold is -2.42).

References on the same waveforms: a linear feed-forward equaliser and a second-order Volterra
equaliser, both solved by least squares on the training symbols.
"""
from __future__ import annotations

import functools

import numpy as np
import torch
from torch import nn

from .base import Task, fit, init_seed, mlp

BAUD, SPS_SIM, SPS_RX = 56e9, 4, 2
LEVELS = np.array([-3, -1, 1, 3]) / 3
GRAY = np.array([0, 1, 3, 2])                 # level index -> 2-bit Gray label
N_TRAIN, N_TEST = 2 ** 16, 2 ** 17
D, L_KM, LAM = 17e-6, 4.0, 1550e-9            # s/m^2 (17 ps/nm/km), km, m
SNR_DB = 24.0                                 # electrical SNR after the photodiode


def _gauss_lp(n, fs, bw):
    f = np.fft.fftfreq(n, 1 / fs)
    return np.exp(-np.log(2) / 2 * (f / bw) ** 2)


def link(rng, n_sym):
    a = rng.integers(0, 4, n_sym)
    fs = BAUD * SPS_SIM
    v = np.repeat(LEVELS[a], SPS_SIM)
    v = np.real(np.fft.ifft(np.fft.fft(v) * _gauss_lp(len(v), fs, 0.55 * BAUD)))
    E = np.sin(np.pi / 4 * (0.9 * v + 1))                          # MZM field, quadrature bias
    f = np.fft.fftfreq(len(E), 1 / fs)
    beta = np.pi * D * LAM ** 2 * L_KM * 1e3 / 3e8                 # CD phase coefficient
    E = np.fft.ifft(np.fft.fft(E) * np.exp(1j * beta * f ** 2))
    i = np.abs(E) ** 2
    i = np.real(np.fft.ifft(np.fft.fft(i) * _gauss_lp(len(i), fs, 0.7 * BAUD)))
    i = i - i.mean()
    i = i + rng.standard_normal(len(i)) * np.sqrt(np.mean(i ** 2) * 10 ** (-SNR_DB / 10) * SPS_SIM / 2)
    r = i[:: SPS_SIM // SPS_RX]
    return (r - r.mean()) / r.std(), a


@functools.lru_cache(maxsize=16)
def _data(seed):
    rng = np.random.default_rng(30_000 + seed)
    return link(rng, N_TRAIN), link(rng, N_TEST)


def windows(r, taps):
    """One row per symbol: `taps` samples centred on that symbol (2 samples per symbol)."""
    pad = np.pad(r, (taps, taps))
    idx = np.arange(0, len(r), SPS_RX)[:, None] + np.arange(taps)[None, :] + taps - taps // 2
    return pad[idx]


def bits_errors(pred_idx, a):
    x = GRAY[pred_idx] ^ GRAY[a]
    return int(np.sum(x & 1) + np.sum(x >> 1))


def log10_ber(pred_idx, a, margin=1000):
    """The first and last `margin` symbols are left out (window edges)."""
    p, t = pred_idx[margin:-margin], a[margin:-margin]
    e = bits_errors(p, t)
    return float(np.log10(max(e, 0.5) / (2 * len(t))))


def volterra_features(W, mem):
    c = W.shape[1] // 2
    w = W[:, c - mem // 2: c + mem // 2 + 1]
    iu = np.triu_indices(w.shape[1])
    q = (w[:, :, None] * w[:, None, :])[:, iu[0], iu[1]]
    return np.concatenate([W, q, np.ones((len(W), 1))], 1)


class PAM4Equalisation(Task):
    def __init__(self):
        super().__init__(
            name="pam4",
            title="56 GBd PAM4 over 4 km SSMF, direct detection (nonlinear channel with memory)",
            metric="log10 BER", higher_is_better=False, min_effect=0.03,
            space={"taps": [11, 21, 31, 41, 61], "width": [16, 32, 64, 128], "depth": [1, 2, 3],
                   "act": ["relu", "gelu", "tanh", "silu"], "lr": [3e-4, 1e-3, 3e-3, 1e-2],
                   "epochs": [2, 4, 8, 12], "batch": [128, 256, 512, 1024], "wd": [0.0, 1e-5, 1e-4, 1e-3],
                   "loss": ["mse", "ce"]},
            default={"taps": 11, "width": 16, "depth": 1, "act": "relu", "lr": 1e-3, "epochs": 2, "batch": 512,
                     "wd": 0.0, "loss": "mse"})

    def run(self, cfg, seed, device=None):
        device = device or torch.device("cpu")
        (r, a), (rt, at) = _data(seed)
        init_seed(seed, cfg)
        X = torch.tensor(windows(r, cfg["taps"]), dtype=torch.float32)
        Xt = torch.tensor(windows(rt, cfg["taps"]), dtype=torch.float32)
        if cfg["loss"] == "ce":
            m = fit(mlp(cfg["taps"], 4, cfg["width"], cfg["depth"], cfg["act"]), X, torch.tensor(a), cfg, seed,
                    nn.CrossEntropyLoss(), device)
            with torch.no_grad():
                pred = m(Xt.to(device)).argmax(1).cpu().numpy()
        else:
            y = torch.tensor(LEVELS[a], dtype=torch.float32)[:, None]
            m = fit(mlp(cfg["taps"], 1, cfg["width"], cfg["depth"], cfg["act"]), X, y, cfg, seed, nn.MSELoss(), device)
            with torch.no_grad():
                out = m(Xt.to(device)).cpu().numpy()[:, 0]
            pred = np.argmin(np.abs(out[:, None] - LEVELS[None, :]), 1)
        return log10_ber(pred, at)

    def baselines(self, seed, taps=31, mem=9):
        (r, a), (rt, at) = _data(seed)
        W, Wt = windows(r, taps), windows(rt, taps)
        out = {}
        for name, F, Ft in (("Linear FFE, 31 taps (least squares)", np.c_[W, np.ones(len(W))], np.c_[Wt, np.ones(len(Wt))]),
                            ("2nd-order Volterra, 31 + 9 taps (least squares)", volterra_features(W, mem), volterra_features(Wt, mem))):
            w = np.linalg.lstsq(F, LEVELS[a], rcond=None)[0]
            pred = np.argmin(np.abs((Ft @ w)[:, None] - LEVELS[None, :]), 1)
            out[name] = log10_ber(pred, at)
        return out
