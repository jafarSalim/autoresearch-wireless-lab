"""The research loop and the three keep/discard rules it is compared under.

    propose a change -> train it on some seeds -> compare with the current best -> keep or discard

* ``single``  (what most autonomous-research loops do): train the candidate once, on a fresh seed,
  and keep it if its score beats the score the current best got when *it* was trained once.
* ``mean3``: train on the same three seeds every time and keep the candidate if its mean beats the
  current best's mean on those seeds. More stable, no statistics, and every decision reuses the same
  three seeds, so the loop can end up tuned to them.
* ``gated`` (this repository's rule): candidate and current best are compared on the same seeds,
  so data and initialisation noise cancel in the difference; seeds rotate through a pool and the
  current best's scores are cached. Three seeds first: dropped if not ahead, kept at once if the win
  is obvious (paired p < 0.01), otherwise five more seeds and kept only if p < 0.04 *and* the mean
  gain is at least the task's minimum effect (0.01 + 0.04 = 0.05 in total).

Every training run is counted, so the rules can be compared at equal compute.
"""
from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass, field

import numpy as np

from .stats import paired_p
from .tasks.base import Task, cfg_hash

HELD_OUT = tuple(range(9000, 9020))          # never used for a decision


@dataclass
class Evaluator:
    task: Task
    device: object = None
    cache: dict = field(default_factory=dict)
    runs: int = 0
    seconds: float = 0.0
    log: object = None                        # open file for one JSON line per training run

    def score(self, cfg: dict, seed: int) -> float:
        key = (cfg_hash(cfg), seed)
        if key not in self.cache:
            t0 = time.time()
            s = self.task.run(cfg, seed, self.device)
            dt = time.time() - t0
            self.cache[key] = s
            self.runs += 1
            self.seconds += dt
            if self.log:
                self.log.write(json.dumps({"cfg": key[0], "seed": seed, "score": s, "sec": round(dt, 3)}) + "\n")
                self.log.flush()
        return self.cache[key]

    def scores(self, cfg, seeds):
        return np.array([self.score(cfg, s) for s in seeds])


@dataclass
class Decision:
    keep: bool
    seeds: list
    cand: list
    champ: list
    gain: float
    p: float | None
    note: str


class Rule:
    name = "rule"

    def __init__(self, task: Task, ev: Evaluator, alpha=0.05, offset=0):
        self.task, self.ev, self.alpha, self.off = task, ev, alpha, offset

    def claimed(self, champ_cfg) -> float:
        """What the loop itself believes the current best scores."""
        raise NotImplementedError


class Single(Rule):
    name = "single"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.next_seed = 100 + self.off
        self.best_score = None

    def start(self, cfg):
        self.best_score = self.ev.score(cfg, self.next_seed)
        self.next_seed += 1

    def decide(self, champ, cand) -> Decision:
        s = self.next_seed
        self.next_seed += 1
        c = self.ev.score(cand, s)
        prev = self.best_score
        g = float(self.task.gain(c, prev))
        keep = bool(g > 0)
        if keep:
            self.best_score = c
        return Decision(keep, [s], [c], [prev], g, None, "one run, against the best's one recorded run")

    def claimed(self, champ_cfg):
        return self.best_score


class Mean3(Rule):
    name = "mean3"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.SEEDS = tuple(100 + self.off + i for i in range(3))

    def start(self, cfg):
        self.ev.scores(cfg, self.SEEDS)

    def decide(self, champ, cand) -> Decision:
        a, b = self.ev.scores(cand, self.SEEDS), self.ev.scores(champ, self.SEEDS)
        g = float(np.mean(self.task.gain(a, b)))
        return Decision(bool(g > 0), list(self.SEEDS), a.tolist(), b.tolist(), g, None, "mean of the same 3 seeds")

    def claimed(self, champ_cfg):
        return float(self.ev.scores(champ_cfg, self.SEEDS).mean())


class Gated(Rule):
    """Paired, sequential, and cheap.

    Seeds come from a rotating pool (24 by default). The current best's score on a pool seed is
    cached, so once it has seen the pool, a decision only costs the candidate's runs. Each decision
    takes the next 3 seeds of the pool:

    * not ahead by half the minimum effect -> dropped (3 runs);
    * ahead with paired p < 0.01 and gain >= minimum effect -> kept already (an obvious win);
    * otherwise 5 more seeds, and kept if paired p < 0.04 and gain >= minimum effect.

    The two looks spend 0.01 + 0.04 = 0.05 of false-acceptance probability in total (Bonferroni),
    so the rule stays at the 5% level while deciding obvious cases fast.

    Before that, a one-seed look once the loop has learned how noisy paired differences are
    (pooled from its own earlier multi-seed decisions): a candidate more than 1 noise-sigma behind
    is dropped after one run, and one more than 4 sigma ahead (p ~ 3e-5) is kept after one run.
    Early in a search, when changes are large, this makes the gate nearly as cheap as a single run;
    late, when gains are small, the full paired test does the deciding.
    """
    name = "gated"

    def __init__(self, task, ev, alpha=0.05, offset=0, k1=3, k2=8, pool=24, alpha1=None):
        super().__init__(task, ev, alpha, offset)
        self.k1, self.k2, self.pool = k1, k2, pool
        self.alpha1 = alpha1 if alpha1 is not None else alpha / 5          # 0.01
        self.alpha2 = alpha - self.alpha1                                  # 0.04
        self.cursor = 0
        self.best_est = None
        self.resid = []                    # within-decision deviations of paired differences

    def sigma(self):
        return float(np.sqrt(np.mean(np.square(self.resid)))) if len(self.resid) >= 6 else None

    def _learn(self, g):
        if len(g) >= 3:
            self.resid += list(np.asarray(g) - np.mean(g))

    def _seeds(self, k):
        out = [1000 + self.off + (self.cursor + j) % self.pool for j in range(k)]
        return out

    def start(self, cfg):
        self.best_est = float(self.ev.scores(cfg, self._seeds(self.k1)).mean())

    def decide(self, champ, cand) -> Decision:
        sd = self.sigma()
        if sd:
            s1 = self._seeds(1)
            a, b = self.ev.scores(cand, s1), self.ev.scores(champ, s1)
            g0 = float(self.task.gain(a, b)[0])
            if g0 < -sd:
                self.cursor += 1
                self.best_est = float(b.mean())
                return Decision(False, s1, a.tolist(), b.tolist(), g0, None, f"behind by {-g0 / sd:.1f} sigma on the first seed")
            if g0 > 4 * sd and g0 >= self.task.min_effect:
                self.cursor += 1
                self.best_est = float(a.mean())
                return Decision(True, s1, a.tolist(), b.tolist(), g0, None, f"ahead by {g0 / sd:.1f} sigma on the first seed")
        seeds = self._seeds(self.k1)
        a, b = self.ev.scores(cand, seeds), self.ev.scores(champ, seeds)
        g = self.task.gain(a, b)
        self._learn(g)
        if g.mean() < 0.5 * self.task.min_effect:
            self.cursor += self.k1
            self.best_est = float(b.mean())
            return Decision(False, seeds, a.tolist(), b.tolist(), float(g.mean()), None, f"not ahead after {self.k1} seeds")
        p1 = paired_p(g)
        if p1 < self.alpha1 and g.mean() >= self.task.min_effect:
            self.cursor += self.k1
            self.best_est = float(a.mean())
            return Decision(True, seeds, a.tolist(), b.tolist(), float(g.mean()), p1, f"p={p1:.3f} after {self.k1} seeds, gain {g.mean():+.3f}")
        seeds = self._seeds(self.k2)
        self.cursor += self.k2
        a, b = self.ev.scores(cand, seeds), self.ev.scores(champ, seeds)
        g = self.task.gain(a, b)
        self.resid = self.resid[:-self.k1] if len(self.resid) >= self.k1 else self.resid
        self._learn(g)
        p = paired_p(g)
        keep = bool(p < self.alpha2 and g.mean() >= self.task.min_effect)
        self.best_est = float((a if keep else b).mean())
        why = (f"p={p:.3f}, gain {g.mean():+.3f}" + ("" if keep else
               (" (below the minimum effect)" if p < self.alpha2 else " (not significant)")))
        return Decision(keep, seeds, a.tolist(), b.tolist(), float(g.mean()), p, why)

    def claimed(self, champ_cfg):
        return self.best_est


RULES = {"single": Single, "mean3": Mean3, "gated": Gated}


def research(task: Task, rule_name: str, proposer, budget: int, out: pathlib.Path, start_cfg=None,
             device=None, alpha=0.05, checkpoints=(), held_out_seeds=HELD_OUT[:10], rep=0):
    """Runs until `budget` training runs are spent. Writes out/ledger.jsonl (one line per decision),
    out/runs.jsonl (one line per training run) and out/checkpoints.json (the current best at given
    budgets, re-trained on held-out seeds that no decision ever saw)."""
    out.mkdir(parents=True, exist_ok=True)
    runs_log = open(out / "runs.jsonl", "w")
    ev = Evaluator(task, device, log=runs_log)
    rule = RULES[rule_name](task, ev, alpha=alpha, offset=100_000 * rep)   # each repetition: its own seeds
    champ = dict(start_cfg or task.default)
    rule.start(champ)
    ledger = open(out / "ledger.jsonl", "w")
    held = Evaluator(task, device)              # separate counter: held-out checks are not research budget
    cps, ci = [], list(checkpoints)
    it, idle = 0, 0
    while ev.runs < budget:
        before = ev.runs
        prop = proposer.propose(champ)
        d = rule.decide(champ, prop.cfg)
        it += 1
        idle = idle + 1 if ev.runs == before else 0
        if idle >= 50:                                # nothing new is being trained: stop rather than spin
            break
        if d.keep:
            champ = prop.cfg
        if hasattr(proposer, "feedback"):
            proposer.feedback(d.keep)
        if hasattr(proposer, "record"):
            proposer.record(f"{prop.change}: gain {d.gain:+.3f} -> {'kept' if d.keep else 'discarded'}")
        ledger.write(json.dumps({"iter": it, "rule": rule.name, "change": prop.change, "why": prop.why, "keep": d.keep,
                                 "gain": d.gain, "p": d.p, "note": d.note, "seeds": d.seeds, "cand": d.cand,
                                 "champ": d.champ, "runs": ev.runs, "claimed": rule.claimed(champ),
                                 "champion": cfg_hash(champ)}) + "\n")
        ledger.flush()
        while ci and ev.runs >= ci[0]:
            sc = held.scores(champ, held_out_seeds)
            cps.append({"runs": ci.pop(0), "iter": it, "claimed": rule.claimed(champ), "held_out": sc.tolist(),
                        "champion": champ})
    while ci:                                     # budget ended between checkpoints
        sc = held.scores(champ, held_out_seeds)
        cps.append({"runs": ci.pop(0), "iter": it, "claimed": rule.claimed(champ), "held_out": sc.tolist(), "champion": champ})
    (out / "checkpoints.json").write_text(json.dumps(cps, indent=1))
    (out / "final.json").write_text(json.dumps({"task": task.name, "rule": rule.name, "iterations": it, "runs": ev.runs,
                                                "train_seconds": ev.seconds, "champion": champ,
                                                "claimed": rule.claimed(champ)}, indent=1))
    ledger.close(); runs_log.close()
    return champ
