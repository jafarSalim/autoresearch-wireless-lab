"""Score of each task's starting configuration on the same held-out seeds (the curves' x = 0)."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arwl import loop, tasks  # noqa: E402
from arwl.device import limit_threads  # noqa: E402

if __name__ == "__main__":
    limit_threads(1)
    out = {}
    for name in ("ofdm", "pam4", "amc"):
        t = tasks.get(name)
        s = [t.run(t.default, seed) for seed in loop.HELD_OUT[:10]]
        out[name] = {"mean": float(np.mean(s)), "per_seed": s, "cfg": t.default}
        print(name, round(out[name]["mean"], 3), flush=True)
    (ROOT / "results" / "start.json").write_text(json.dumps(out, indent=1))
