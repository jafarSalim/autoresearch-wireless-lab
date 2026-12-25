"""Where candidate changes come from.

`LocalSearch` is the built-in researcher: it changes one knob of the current best configuration (two,
one time in five) to a neighbouring value, never repeats a configuration it has already tried (once
the neighbourhood is used up it jumps further), and writes down why it is trying it. Every result in this repository uses it, so the whole loop runs
offline and deterministically.

`NullProposer` proposes changes that are known to do nothing (only the random initialisation moves).
It exists to measure how often a keep/discard rule is fooled by noise.

`LLMProposer` lets a language model suggest the change instead, through any function that takes a
prompt and returns text. It is optional, needs your own model access, and was not used for the
results; a unit test checks it with a fake model.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from .tasks.base import Task, cfg_hash

REASONS = {
    "width": "{d} capacity per layer", "depth": "{d} depth", "act": "a different nonlinearity",
    "lr": "{d} learning rate", "epochs": "{d} training time", "batch": "{d} batch, {o} gradient noise",
    "wd": "{d} weight decay", "arch": "change the output structure", "snr_input": "tell the model the SNR or not",
    "channels": "{d} filters", "layers": "{d} convolution layers", "kernel": "{d} receptive field per layer",
    "pool": "a different pooling", "dropout": "{d} regularisation", "features": "different input features",
    "taps": "{d} equaliser memory", "loss": "a different training loss",
}


@dataclass
class Proposal:
    cfg: dict
    change: str          # human-readable diff, e.g. "width 64 -> 128"
    why: str             # the hypothesis, in words


class LocalSearch:
    """After `patience` discarded proposals in a row, the steps get bolder (up to three knobs at a
    time, anywhere in their range): a flat region is the proposer's problem to escape, not the
    keep/discard rule's. The same proposer is used with every rule."""
    def __init__(self, task: Task, seed: int = 0, two_knob_rate: float = 0.2, patience: int = 6):
        self.task, self.rng, self.two, self.patience = task, random.Random(seed), two_knob_rate, patience
        self.tried: set[str] = set()
        self.misses = 0
        self.last_champion = None

    def feedback(self, kept: bool):
        self.misses = 0 if kept else self.misses + 1

    def _step(self, cfg, knob, wide=False):
        vals = self.task.space[knob]
        cur = cfg[knob]
        i = vals.index(cur)
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
        if wide:                                   # neighbourhood used up: jump anywhere
            j = self.rng.choice([k for k in range(len(vals)) if k != i])
        elif numeric:
            j = i + self.rng.choice([-1, 1])
            if not 0 <= j < len(vals):
                j = i - (j - i)
        else:
            j = self.rng.choice([k for k in range(len(vals)) if k != i])
        new = vals[j]
        up = numeric and j > i
        why = REASONS.get(knob, "try another value").format(d="more" if up else "less", o="less" if up else "more")
        return new, f"{knob} {cur} -> {new}", why

    def propose(self, champion: dict) -> Proposal:
        self.tried.add(cfg_hash(champion))
        bold = self.misses >= self.patience
        for attempt in range(1000):
            cfg = dict(champion)
            n = (self.rng.choice([2, 3]) if bold else 2 if self.rng.random() < self.two else 1)
            knobs = self.rng.sample(list(self.task.space), min(n, len(self.task.space)))
            changes, whys = [], []
            for k in knobs:
                cfg[k], c, w = self._step(cfg, k, wide=bold or attempt >= 200)
                changes.append(c); whys.append(w)
            h = cfg_hash(cfg)
            if h not in self.tried:
                self.tried.add(h)
                return Proposal(cfg, "; ".join(changes), ("bolder step after a run of misses: " if bold else "") + "; ".join(whys))
        raise RuntimeError("search space exhausted around the current champion")


class NullProposer:
    """Changes only `init_offset`: the candidate is the champion with different random weights."""
    def __init__(self, task: Task, seed: int = 0):
        self.task, self.k = task, 0

    def propose(self, champion: dict) -> Proposal:
        self.k += 1                                   # a new offset every time, never one already tried
        cfg = dict(champion, init_offset=self.k)
        return Proposal(cfg, f"init_offset -> {cfg['init_offset']} (does nothing)", "null test: a change with no real effect")


class LLMProposer:
    """Asks a language model for the next change. `complete(prompt) -> str` is any model call you
    like; the reply must contain a JSON object of knob -> value inside the search space."""
    def __init__(self, task: Task, complete, history_len: int = 12, fallback_seed: int = 0):
        self.task, self.complete, self.n = task, complete, history_len
        self.history: list[str] = []
        self.fallback = LocalSearch(task, fallback_seed)

    def record(self, line: str):
        self.history.append(line)

    def prompt(self, champion: dict) -> str:
        t = self.task
        return (f"You are tuning a model for: {t.title}.\nMetric: {t.metric} ({'higher' if t.higher_is_better else 'lower'} is better).\n"
                f"Search space (choose only these values): {json.dumps(t.space)}\nCurrent best: {json.dumps(champion)}\n"
                f"Recent experiments:\n" + "\n".join(self.history[-self.n:]) +
                "\nPropose ONE change likely to improve the metric. Reply with a short reason, then a JSON object "
                "containing only the knobs you change.")

    def propose(self, champion: dict) -> Proposal:
        reply = self.complete(self.prompt(champion))
        m = re.search(r"\{.*\}", reply, re.S)
        try:
            change = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            change = {}
        change = {k: v for k, v in change.items() if k in self.task.space and v in self.task.space[k] and champion.get(k) != v}
        if not change:
            return self.fallback.propose(champion)
        cfg = {**champion, **change}
        why = reply[: m.start()].strip().splitlines()[0][:160] if m and reply[: m.start()].strip() else "model suggestion"
        return Proposal(cfg, "; ".join(f"{k} {champion[k]} -> {v}" for k, v in change.items()), why)
