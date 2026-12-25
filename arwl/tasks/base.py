"""What a research task looks like to the loop, and the small training helpers the tasks share."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

ACTS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}


@dataclass
class Task:
    """A task is a search space plus a function that trains one configuration on one seed and
    returns one number. The seed fixes the training data, the test data and the initialisation, so
    the same (config, seed) always gives the same score on the same machine."""
    name: str
    title: str
    metric: str
    higher_is_better: bool
    min_effect: float                 # smallest improvement worth keeping, in metric units
    space: dict = field(default_factory=dict)
    default: dict = field(default_factory=dict)

    def run(self, cfg: dict, seed: int, device: torch.device | None = None) -> float:  # pragma: no cover
        raise NotImplementedError

    def baselines(self, seed: int) -> dict:  # pragma: no cover
        return {}

    def better(self, a: float, b: float) -> bool:
        return a > b if self.higher_is_better else a < b

    def gain(self, new: float, old: float) -> float:
        """Improvement of new over old, positive when new is better."""
        return (new - old) if self.higher_is_better else (old - new)


def cfg_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def mlp(n_in: int, n_out: int, width: int, depth: int, act: str) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), ACTS[act]()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def fit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cfg: dict, seed: int, loss_fn, device) -> nn.Module:
    """Plain Adam with a cosine learning-rate decay; the batch order comes from the seed."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    n = x.shape[0]
    steps = cfg["epochs"] * max(n // cfg["batch"], 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed * 7919 + 17)
    x, y = x.to(device), y.to(device)
    model.train()
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=g).to(device)
        for i in range(0, n - cfg["batch"] + 1, cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[b]), y[b])
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def init_seed(seed: int, cfg: dict) -> None:
    """Weights depend on the evaluation seed and on ``init_offset``: a knob that changes nothing but
    the random initialisation, used to build changes that are known to do nothing (the null test)."""
    torch.manual_seed(seed * 1_000_003 + int(cfg.get("init_offset", 0)))


def db(x: float) -> float:
    return float(10 * np.log10(x))
