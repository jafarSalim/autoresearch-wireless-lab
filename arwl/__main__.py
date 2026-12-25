"""python3 -m arwl run --task ofdm|amc|pam4 --rule gated|single|mean3 --budget 150 [--device auto|cpu|gpu] [--out DIR]"""
import argparse
import json
import pathlib

from . import loop, proposer, tasks
from .device import backend_name, describe, limit_threads, pick


def main():
    ap = argparse.ArgumentParser(prog="arwl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the research loop on one task")
    r.add_argument("--task", choices=list(tasks.TASKS), required=True)
    r.add_argument("--rule", choices=list(loop.RULES), default="gated")
    r.add_argument("--budget", type=int, default=150, help="training runs to spend")
    r.add_argument("--alpha", type=float, default=0.05)
    r.add_argument("--seed", type=int, default=0, help="proposer seed")
    r.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    r.add_argument("--out", default=None)
    sub.add_parser("device", help="show what hardware would be used")
    a = ap.parse_args()
    if a.cmd == "device":
        print(json.dumps(describe(), indent=1))
        return
    limit_threads(1)
    dev = pick(a.device)
    t = tasks.get(a.task)
    out = pathlib.Path(a.out or f"runs/{a.task}-{a.rule}")
    print(f"{t.title}\nrule: {a.rule} · budget: {a.budget} runs · device: {backend_name(dev)}")
    champ = loop.research(t, a.rule, proposer.LocalSearch(t, a.seed), a.budget, out, device=dev, alpha=a.alpha,
                          checkpoints=(a.budget,))
    fin = json.loads((out / "final.json").read_text())
    held = json.loads((out / "checkpoints.json").read_text())[-1]["held_out"]
    print(f"best: {json.dumps(champ)}\nrecorded {t.metric}: {fin['claimed']:.4f} · held-out: {sum(held) / len(held):.4f}")
    print(f"ledger: {out / 'ledger.jsonl'}")


main()
