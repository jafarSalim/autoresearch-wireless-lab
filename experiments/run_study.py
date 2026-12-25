"""The whole study behind the README.

    python3 experiments/run_study.py            # everything (resumable: finished jobs are skipped)
    python3 experiments/run_study.py null       # only the null test
    python3 experiments/run_study.py search     # only the three tasks x three rules

Two worker processes, one PyTorch thread each. Outputs go to results/<study>/<task>/<rule>/rep<k>/.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RES = ROOT / "results"
BUDGET = {"ofdm": 150, "pam4": 150, "amc": 120}
REPS = {"ofdm": 3, "pam4": 3, "amc": 2}
NULL_BUDGET, NULL_REPS = 120, 3
NULL_START = {"arch": "residual", "width": 128, "depth": 2, "act": "gelu", "lr": 3e-3, "epochs": 10, "batch": 256,
              "wd": 0.0, "snr_input": True}


def job(spec):
    import torch
    from arwl import loop, proposer, tasks
    from arwl.device import limit_threads
    limit_threads(1)
    study, tname, rule, rep = spec
    out = RES / study / tname / rule / f"rep{rep}"
    if (out / "final.json").exists():
        return spec, "skipped"
    task = tasks.get(tname)
    t0 = time.time()
    if study == "null":
        prop = proposer.NullProposer(task)
        loop.research(task, rule, prop, NULL_BUDGET, out, start_cfg=NULL_START, rep=rep,
                      checkpoints=(NULL_BUDGET,), held_out_seeds=loop.HELD_OUT[:5])
    else:
        b = BUDGET[tname]
        prop = proposer.LocalSearch(task, seed=rep)
        loop.research(task, rule, prop, b, out, rep=rep, checkpoints=tuple(range(b // 6, b + 1, b // 6)))
    return spec, f"{time.time() - t0:.0f}s"


def specs(which):
    s = []
    if which in ("all", "null"):
        s += [("null", "ofdm", r, k) for k in range(NULL_REPS) for r in ("single", "mean3", "gated")]
    if which in ("all", "search"):
        for t in ("amc", "pam4", "ofdm"):                       # slowest first
            s += [("search", t, r, k) for k in range(REPS[t]) for r in ("single", "mean3", "gated")]
    return s


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    with mp.get_context("spawn").Pool(2) as pool:
        for spec, msg in pool.imap_unordered(job, specs(which)):
            print(*spec, msg, flush=True)
