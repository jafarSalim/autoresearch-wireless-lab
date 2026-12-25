"""Every chart in the README, from results/. Lab-notebook style: paper background, ink text."""
from __future__ import annotations

import glob
import json
import pathlib
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

PAPER, GRID, INK, SOFT = "#fbf8f1", "#e7e2d6", "#2c2a26", "#7a7264"
COL = {"single": "#f47230", "mean3": "#257de0", "gated": "#00b894"}
NAME = {"single": "single run (usual loop)", "mean3": "mean of 3 fixed seeds", "gated": "paired test (this repo)"}
TASK = {"ofdm": ("OFDM channel estimation", "NMSE (dB), lower is better", False),
        "pam4": ("PAM4 fibre equaliser", "log10 BER, lower is better", False),
        "amc": ("Modulation classification", "accuracy (%), higher is better", True)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK})


def paper(fig, axes):
    fig.patch.set_facecolor(PAPER)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(PAPER)
        ax.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)


def title(fig, t, sub, y=0.99):
    fig.text(0.012, y, t, fontsize=16, weight="bold", va="top")
    fig.text(0.012, y - 0.055, sub, fontsize=11, color=SOFT, va="top")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, facecolor=PAPER, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def load(study, task, rule):
    out = []
    for d in sorted(glob.glob(str(RES / study / task / rule / "rep*"))):
        d = pathlib.Path(d)
        if not (d / "final.json").exists():
            continue
        out.append({"ledger": [json.loads(l) for l in open(d / "ledger.jsonl")],
                    "cps": json.loads((d / "checkpoints.json").read_text()),
                    "final": json.loads((d / "final.json").read_text())})
    return out


def start_points():
    p = RES / "start.json"
    return json.loads(p.read_text()) if p.exists() else {}


def smooth(ax, x, y, color, lw=2.6, label=None, ls="-"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) >= 3:
        xs = np.linspace(x.min(), x.max(), 200)
        ax.plot(xs, PchipInterpolator(x, y)(xs), color=color, lw=lw, label=label, ls=ls)
    else:
        ax.plot(x, y, color=color, lw=lw, label=label, ls=ls)


# ------------------------------------------------------------------ progress on held-out seeds
def f_progress():
    base = json.loads((RES / "baselines.json").read_text())
    start = start_points()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    paper(fig, axes)
    for ax, task in zip(axes, ("ofdm", "pam4", "amc")):
        name, ylab, hib = TASK[task]
        for rule in ("single", "mean3", "gated"):
            reps = load("search", task, rule)
            if not reps:
                continue
            runs = [0] + [c["runs"] for c in reps[0]["cps"]]
            curves = []
            for r in reps:
                y0 = start.get(task, {}).get("mean")
                ys = [np.mean(c["held_out"]) for c in r["cps"]]
                curves.append(([y0] if y0 is not None else [ys[0]]) + ys)
            curves = np.array(curves)
            m = curves.mean(0)
            smooth(ax, runs, m, COL[rule], label=NAME[rule])
            ax.fill_between(runs, curves.min(0), curves.max(0), color=COL[rule], alpha=0.12, lw=0)
            ax.scatter(runs[1:], m[1:], s=16, color=COL[rule], zorder=3)
        for k, (bname, v) in enumerate((k, v) for k, v in base[task].items() if not k.startswith("_") and k != "Chance"):
            ax.axhspan(v["mean"] - 0.004 * abs(v["mean"]) - 0.01, v["mean"] + 0.004 * abs(v["mean"]) + 0.01,
                       color=["#6a4ce2", "#f2a600", "#ee7fac"][k % 3], alpha=0.35, lw=0)
            ax.text(2, v["mean"], " " + bname, fontsize=8.2, color=SOFT, va="bottom")
        ax.set_title(name, loc="left", fontsize=12.5, weight="bold")
        ax.set_xlabel("research budget spent (training runs)")
        ax.set_ylabel(ylab)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    title(fig, "What each loop really found",
          "Score of the loop's current best, re-trained on 10 held-out seeds no decision ever saw. Lines: mean over repetitions; bands: their range. Coloured strips: classical baselines.")
    fig.subplots_adjust(top=0.80, wspace=0.28)
    save(fig, "progress")


# ------------------------------------------------------------------ claimed versus true
def f_optimism():
    fig, ax = plt.subplots(figsize=(10, 4.3))
    paper(fig, ax)
    ylabels = []
    for i, task in enumerate(("ofdm", "pam4", "amc")):
        _, _, hib = TASK[task]
        for j, rule in enumerate(("single", "mean3", "gated")):
            reps = load("search", task, rule)
            if not reps:
                continue
            gaps = []
            for r in reps:
                c = r["cps"][-1]
                gap = (c["claimed"] - np.mean(c["held_out"])) * (1 if hib else -1)
                gaps.append(gap)
            y = i * 4 + j
            ax.scatter(gaps, [y] * len(gaps), s=60, color=COL[rule], zorder=3, edgecolor=PAPER, lw=1.5)
            ax.plot([0, np.mean(gaps)], [y, y], color=COL[rule], lw=3, alpha=0.5)
            ylabels.append((y, f"{TASK[task][0].split()[0]} · {rule}"))
    ax.axvspan(-0.002, 0.002, color=INK, alpha=0.25)
    ax.set_yticks([y for y, _ in ylabels], [l for _, l in ylabels], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("what the loop believes minus what is true (metric units; right = too optimistic)")
    title(fig, "How much each loop fools itself", "Final best: score the loop recorded for it versus its held-out score. Dots: repetitions.")
    fig.subplots_adjust(top=0.80, left=0.2)
    save(fig, "optimism")


# ------------------------------------------------------------------ the null test
def f_null():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    paper(fig, (a1, a2))
    rates = {}
    for k, rule in enumerate(("single", "mean3", "gated")):
        reps = load("null", "ofdm", rule)
        keeps = sum(sum(x["keep"] for x in r["ledger"]) for r in reps)
        n = sum(len(r["ledger"]) for r in reps)
        rates[rule] = (keeps, n)
        a1.bar(k, 100 * keeps / max(n, 1), color=COL[rule], width=0.62)
        a1.text(k, 100 * keeps / max(n, 1) + 0.3, f"{keeps} of {n}", ha="center", fontsize=10.5)
        for r in reps:
            cl = [x["claimed"] for x in r["ledger"]]
            truth = np.mean(r["cps"][-1]["held_out"])
            x = np.arange(1, len(cl) + 1) / len(cl)
            a2.plot(x, np.array(cl) - truth, color=COL[rule], lw=1.1 if rule == "gated" else 2.2,
                    alpha=0.7 if rule == "gated" else 0.9, drawstyle="steps-post",
                    label=NAME[rule] if r is reps[0] else None)
    a1.set_xticks(range(3), [NAME[r].split(" (")[0] for r in ("single", "mean3", "gated")], fontsize=9.5)
    a1.set_ylabel("no-op changes kept (%)")
    a1.set_title("Changes that do nothing, kept anyway", loc="left", weight="bold", fontsize=12)
    a2.axhspan(-0.01, 0.01, color=INK, alpha=0.18)
    a2.set_xlabel("fraction of the null run")
    a2.set_ylabel("recorded best minus true score (dB)")
    a2.invert_yaxis()
    a2.set_title("What the loop thinks it achieved (NMSE: lower = better)", loc="left", weight="bold", fontsize=12)
    a2.legend(frameon=False, fontsize=9.5)
    title(fig, "The null test: only init_offset changes, so nothing can really improve",
          "OFDM task, 120 training runs per loop, 3 repetitions. Any kept change is a false discovery.")
    fig.subplots_adjust(top=0.78, wspace=0.25)
    save(fig, "null-test")
    return rates


# ------------------------------------------------------------------ where the gated loop's decisions ended
def f_decisions():
    c = Counter()
    for task in ("ofdm", "pam4", "amc"):
        for r in load("search", task, "gated"):
            for x in r["ledger"]:
                n = x["note"]
                if "first seed" in n:
                    k = "kept after 1 seed" if x["keep"] else "dropped after 1 seed"
                elif "after 3" in n:
                    k = "kept after 3 seeds" if x["keep"] else "dropped after 3 seeds"
                elif x["keep"]:
                    k = "kept after 11 seeds"
                else:
                    k = "below the minimum effect" if "minimum" in n else "not significant"
                c[k] += 1
    if not c:
        return {}
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    paper(fig, ax)
    ax.grid(False)
    keys = ["dropped after 1 seed", "dropped after 3 seeds", "not significant", "below the minimum effect",
            "kept after 11 seeds", "kept after 3 seeds", "kept after 1 seed"]
    cols = ["#ff9fc4", "#ee5a96", "#f2a600", "#257de0", "#007a63", "#00b894", "#7fe3c8"]
    keys, cols = zip(*[(k, col) for k, col in zip(keys, cols) if c[k]])
    vals = [c[k] for k in keys]
    wedges, _ = ax.pie(vals, colors=cols, startangle=90, counterclock=False,
                       wedgeprops={"width": 0.42, "edgecolor": PAPER, "linewidth": 3})
    for w, k, v in zip(wedges, keys, vals):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        r = 1.22 if (w.theta2 - w.theta1) > 14 else 1.38
        ax.text(r * np.cos(ang), r * np.sin(ang), f"{k}\n{v} ({100 * v / sum(vals):.0f}%)", ha="center", va="center", fontsize=9.5)
    ax.text(0, 0, f"{sum(vals)}\ndecisions", ha="center", va="center", fontsize=15, weight="bold")
    title(fig, "Where the paired-test loop's decisions ended", "All tasks and repetitions. Candidate runs per decision: 1, 3 or 11 (the best's scores are cached).")
    save(fig, "decisions")
    return dict(c)


if __name__ == "__main__":
    f_progress()
    f_optimism()
    print(f_null())
    print(f_decisions())
