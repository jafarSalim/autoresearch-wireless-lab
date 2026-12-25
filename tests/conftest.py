import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arwl.tasks.base import Task  # noqa: E402


class Toy(Task):
    """A task with a known answer: quality peaks at x = 28, y and z do nothing, and every run adds seed noise."""
    def __init__(self, noise=0.5):
        super().__init__(name="toy", title="toy", metric="score", higher_is_better=True, min_effect=0.05,
                         space={"x": list(range(40)), "y": ["a", "b", "c", "d"], "z": list(range(10))},
                         default={"x": 0, "y": "a", "z": 0})
        self.noise = noise

    def true(self, cfg):
        return -0.01 * (cfg["x"] - 28) ** 2

    def run(self, cfg, seed, device=None):
        rng = np.random.default_rng(seed * 1_000_003 + int(cfg.get("init_offset", 0)) * 7 + cfg["x"] * 101 + ord(cfg["y"]) * 13 + cfg["z"] * 3)
        return self.true(cfg) + self.noise * rng.standard_normal()


@pytest.fixture
def toy():
    return Toy()
