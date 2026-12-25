from arwl.proposer import LLMProposer, LocalSearch, NullProposer
from arwl.tasks.base import cfg_hash


def test_local_search_stays_in_space_and_never_repeats(toy):
    p = LocalSearch(toy, seed=3)
    champ, seen = dict(toy.default), {cfg_hash(toy.default)}
    for _ in range(15):
        prop = p.propose(champ)
        assert all(prop.cfg[k] in toy.space[k] for k in toy.space)
        assert cfg_hash(prop.cfg) not in seen
        seen.add(cfg_hash(prop.cfg))
        assert prop.change and prop.why


def test_null_proposer_changes_nothing_but_initialisation(toy):
    prop = NullProposer(toy).propose(toy.default)
    assert {k: v for k, v in prop.cfg.items() if k != "init_offset"} == toy.default
    assert prop.cfg["init_offset"] == 1


def test_llm_proposer_parses_and_validates(toy):
    p = LLMProposer(toy, lambda prompt: 'Move x towards the middle.\n{"x": 5}')
    prop = p.propose(toy.default)
    assert prop.cfg["x"] == 5 and prop.why.startswith("Move x")


def test_llm_proposer_falls_back_on_invalid_reply(toy):
    p = LLMProposer(toy, lambda prompt: '{"x": 99, "unknown": 1}')
    prop = p.propose(toy.default)                       # out-of-space values are ignored
    assert all(prop.cfg[k] in toy.space[k] for k in toy.space)
    assert "x" in p.prompt(toy.default)
