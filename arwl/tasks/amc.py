"""Automatic modulation classification of short, impaired radio bursts.

Eight classes (BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, 2-FSK, 4-FSK), 128 complex samples at 2 samples
per symbol, root-raised-cosine pulses (roll-off 0.35), then a random carrier phase, a frequency
offset up to +-1% of the sample rate, a fractional timing offset, a 3-tap multipath channel and
white noise at -4 to 16 dB SNR. A 1-D CNN sees the I/Q samples (and optionally amplitude and phase
derivative). Score: accuracy in %, averaged over test SNRs of -4, 0, 4, 8, 12 and 16 dB (higher is
better). Reference: a classical cumulant classifier (fourth- and sixth-order cumulants plus
amplitude spread, nearest centroid trained on the same data).
"""
from __future__ import annotations

import functools

import numpy as np
import torch
from torch import nn

from .base import ACTS, Task, fit, init_seed

CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4", "2FSK", "4FSK"]
NS, SPS = 128, 2
TEST_SNRS = (-4, 0, 4, 8, 12, 16)


def _rrc(beta=0.35, span=8, sps=SPS):
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(abs(x) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * x * (1 - beta)) + 4 * beta * x * np.cos(np.pi * x * (1 + beta))) / (np.pi * x * (1 - (4 * beta * x) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


RRC = _rrc()


def _qam(m):
    k = int(np.sqrt(m))
    a = np.arange(k) * 2 - k + 1
    pts = (a[:, None] + 1j * a[None, :]).ravel()
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


ALPHA = {"BPSK": np.array([1, -1], complex), "QPSK": np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4))),
         "8PSK": np.exp(1j * np.pi / 4 * np.arange(8)), "16QAM": _qam(16), "64QAM": _qam(64),
         "PAM4": np.array([-3, -1, 1, 3]) / np.sqrt(5) + 0j}


def burst(rng, cls: str) -> np.ndarray:
    nsym = NS // SPS + 16
    if cls.endswith("FSK"):
        m = 2 if cls == "2FSK" else 4
        sym = rng.integers(0, m, nsym)
        f = (2 * sym - (m - 1)) / (2 * (m - 1)) * 0.5 / SPS * 1.0       # deviation within the band
        phase = 2 * np.pi * np.cumsum(np.repeat(f, SPS))
        x = np.exp(1j * phase)
    else:
        a = ALPHA[cls][rng.integers(0, len(ALPHA[cls]), nsym)]
        up = np.zeros(nsym * SPS, complex)
        up[::SPS] = a
        x = np.convolve(up, RRC, mode="same")
    # fractional timing offset by a linear-phase shift in frequency
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x))
    x = np.fft.ifft(X * np.exp(-2j * np.pi * f * rng.uniform(0, SPS)))
    start = rng.integers(8, len(x) - NS - 8)
    x = x[start:start + NS]
    taps = np.array([1, 0.3 * rng.standard_normal() + 0.3j * rng.standard_normal(), 0.15 * rng.standard_normal()])
    x = np.convolve(x, taps / np.linalg.norm(taps), mode="same")
    n = np.arange(NS)
    x = x * np.exp(1j * (2 * np.pi * rng.uniform(-0.01, 0.01) * n + rng.uniform(0, 2 * np.pi)))
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def dataset(rng, n_per_class, snr=None):
    xs, ys, ss = [], [], []
    for c, name in enumerate(CLASSES):
        for _ in range(n_per_class):
            x = burst(rng, name)
            s = rng.uniform(-4, 16) if snr is None else snr
            x = x + np.sqrt(10 ** (-s / 10) / 2) * (rng.standard_normal(NS) + 1j * rng.standard_normal(NS))
            xs.append(x); ys.append(c); ss.append(s)
    return np.array(xs), np.array(ys), np.array(ss)


def cumulant_features(x: np.ndarray) -> np.ndarray:
    x = x / np.sqrt(np.mean(np.abs(x) ** 2, 1, keepdims=True))
    m20 = np.mean(x ** 2, 1); m21 = np.mean(np.abs(x) ** 2, 1)
    m40 = np.mean(x ** 4, 1); m41 = np.mean(x ** 3 * x.conj(), 1); m42 = np.mean(np.abs(x) ** 4, 1)
    m63 = np.mean(np.abs(x) ** 6, 1)
    c40 = m40 - 3 * m20 ** 2
    c42 = m42 - np.abs(m20) ** 2 - 2 * m21 ** 2
    c63 = m63 - 9 * m42 * m21 + 12 * m21 ** 3
    amp = np.abs(x)
    return np.stack([np.abs(c40), np.abs(m41 - 3 * m20 * m21), c42.real, np.abs(c63), amp.std(1) / amp.mean(1),
                     np.abs(m20)], 1)


@functools.lru_cache(maxsize=12)
def _cached(seed, n_per_class, n_test):
    rng = np.random.default_rng(20_000 + seed)
    return dataset(rng, n_per_class), [dataset(rng, n_test, s) for s in TEST_SNRS]


class ModulationClassification(Task):
    def __init__(self, n_per_class=500, n_test_per_class=250):
        super().__init__(
            name="amc",
            title="Modulation classification (8 classes, 128 samples, CFO + multipath + noise)",
            metric="accuracy (%)", higher_is_better=True, min_effect=0.30,
            space={"channels": [8, 12, 16, 24], "layers": [1, 2, 3], "kernel": [3, 5, 7, 9],
                   "pool": ["max", "avg"], "act": ["relu", "gelu", "tanh", "silu"], "lr": [3e-4, 1e-3, 3e-3, 1e-2],
                   "epochs": [2, 4, 6, 8], "batch": [64, 128, 256], "wd": [0.0, 1e-5, 1e-4, 1e-3],
                   "dropout": [0.0, 0.1, 0.3], "features": ["iq", "iq+amp+dphase"]},
            default={"channels": 8, "layers": 1, "kernel": 3, "pool": "max", "act": "relu", "lr": 1e-3, "epochs": 2,
                     "batch": 128, "wd": 0.0, "dropout": 0.0, "features": "iq"})
        self.n_per_class, self.n_test = n_per_class, n_test_per_class

    def data(self, seed):
        return _cached(seed, self.n_per_class, self.n_test)

    @staticmethod
    def _features(x, kind):
        ch = [x.real, x.imag]
        if kind == "iq+amp+dphase":
            dphase = np.angle(x[:, 1:] * x[:, :-1].conj()) / np.pi
            ch += [np.abs(x) - 1, np.concatenate([np.zeros((len(x), 1)), dphase], 1)]
        return torch.tensor(np.stack(ch, 1), dtype=torch.float32)

    @staticmethod
    def model(cfg, n_in):
        layers, c = [], n_in
        for i in range(cfg["layers"]):
            layers += [nn.Conv1d(c, cfg["channels"], cfg["kernel"], padding=cfg["kernel"] // 2), ACTS[cfg["act"]](),
                       (nn.MaxPool1d if cfg["pool"] == "max" else nn.AvgPool1d)(2)]
            c = cfg["channels"]
        return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(cfg["dropout"]),
                             nn.Linear(c, len(CLASSES)))

    def run(self, cfg, seed, device=None):
        device = device or torch.device("cpu")
        (x, y, _), te = self.data(seed)
        init_seed(seed, cfg)
        X = self._features(x, cfg["features"])
        m = fit(self.model(cfg, X.shape[1]), X, torch.tensor(y), cfg, seed, nn.CrossEntropyLoss(), device)
        acc = []
        with torch.no_grad():
            for xt, yt, _ in te:
                pred = m(self._features(xt, cfg["features"]).to(device)).argmax(1).cpu().numpy()
                acc.append(100 * np.mean(pred == yt))
        return float(np.mean(acc))

    def baselines(self, seed):
        (x, y, _), te = self.data(seed)
        f = cumulant_features(x)
        mu, sd = f.mean(0), f.std(0) + 1e-9
        cent = np.stack([((f[y == c] - mu) / sd).mean(0) for c in range(len(CLASSES))])
        acc = []
        for xt, yt, _ in te:
            ft = (cumulant_features(xt) - mu) / sd
            acc.append(100 * np.mean(np.argmin(((ft[:, None] - cent[None]) ** 2).sum(2), 1) == yt))
        return {"Cumulant features + nearest centroid": float(np.mean(acc)), "Chance": 100 / len(CLASSES)}
