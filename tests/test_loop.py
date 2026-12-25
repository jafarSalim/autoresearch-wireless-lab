import json

import numpy as np

from arwl import loop
from arwl.proposer import LocalSearch, NullProposer


def test_evaluator_caches_and_counts(toy):
    ev = loop.Evaluator(toy)
    a = ev.score(toy.default, 1)
    assert ev.score(toy.default, 1) == a and ev.runs == 1


def test_budget_is_respected_and_files_written(toy, tmp_path):
    for rule in loop.RULES:
        loop.research(toy, rule, LocalSearch(toy, 0), 40, tmp_path / rule, checkpoints=(20, 40))
        fin = json.loads((tmp_path / rule / "final.json").read_text())
        assert 40 <= fin["runs"] <= 40 + 16           # the last decision may finish its seed block
        assert len(json.loads((tmp_path / rule / "checkpoints.json").read_text())) == 2
        assert sum(1 for _ in open(tmp_path / rule / "runs.jsonl")) == fin["runs"]


def _null_keep_rate(toy, rule, tmp_path, budget=600):
    loop.research(toy, rule, NullProposer(toy), budget, tmp_path / rule, start_cfg={"x": 28, "y": "a", "z": 0})
    keeps = [json.loads(l)["keep"] for l in open(tmp_path / rule / "ledger.jsonl")]
    return np.mean(keeps), len(keeps), sum(keeps)


def test_gated_rule_is_rarely_fooled_by_noise(toy, tmp_path):
    rate, n, _ = _null_keep_rate(toy, "gated", tmp_path)
    assert rate <= 0.1 and n >= 30


def test_single_run_rule_is_fooled_often(toy, tmp_path):
    _, _, kept = _null_keep_rate(toy, "single", tmp_path)
    assert kept >= 1                                     # every one of these "improvements" is pure noise
    last = [json.loads(l) for l in open(tmp_path / "single" / "ledger.jsonl")][-1]
    assert last["claimed"] > toy.true({"x": 28}) + 0.4    # and it believes it has improved a lot


def test_gated_rule_finds_the_optimum(toy, tmp_path):
    champ = loop.research(toy, "gated", LocalSearch(toy, 1), 1500, tmp_path / "g", start_cfg={"x": 14, "y": "a", "z": 0})
    assert abs(champ["x"] - 28) <= 4
