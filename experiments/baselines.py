"""Classical references for each task on the same ten held-out seeds the champions are judged on."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arwl import loop, tasks  # noqa: E402

if __name__ == "__main__":
    out = {}
    for name in ("ofdm", "amc", "pam4"):
        t = tasks.get(name)
        rows = [t.baselines(s) for s in loop.HELD_OUT[:10]]
        out[name] = {k: {"mean": float(np.mean([r[k] for r in rows])), "per_seed": [r[k] for r in rows]} for k in rows[0]}
        out[name]["_default"] = {"cfg": t.default}
        print(name, {k: round(v["mean"], 3) for k, v in out[name].items() if "mean" in v}, flush=True)
    (ROOT / "results" / "baselines.json").write_text(json.dumps(out, indent=1))
