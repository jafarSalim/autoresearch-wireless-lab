"""assets/ticker.gif: the research loop at work, replayed from a real ledger.

Left: the lab notebook, newest experiment on top, each with its hypothesis and verdict. Right: the
paired seeds of the experiment being decided (current best in grey, candidate in colour, one line
per seed), the p-value, and the loop's own estimate of its best score so far.

    python3 demo/anim_ticker.py results/search/pam4/gated/rep0/ledger.jsonl pam4
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cairocffi as cairo

ROOT = Path(__file__).resolve().parents[1]
W, H = 1000, 560
PAPER, GRID, INK, SOFT = (0.984, 0.973, 0.945), (0.906, 0.886, 0.839), (0.173, 0.165, 0.149), (0.478, 0.447, 0.392)
TEAL, PINK, AMBER, BLUE, CHAMP = (0.0, 0.722, 0.580), (0.933, 0.498, 0.675), (0.949, 0.651, 0.0), (0.145, 0.490, 0.878), (0.62, 0.60, 0.56)
META = {"pam4": ("PAM4 fibre equaliser", "log10 BER", False), "ofdm": ("OFDM channel estimation", "NMSE (dB)", False),
        "amc": ("Modulation classification", "accuracy (%)", True)}


def txt(cr, x, y, s, size, color, bold=False, align="left", mono=False):
    cr.select_font_face("DejaVu Sans Mono" if mono else "DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, *_ = cr.text_extents(s)
    cr.set_source_rgb(*color)
    cr.move_to(x - (w / 2 + xb if align == "center" else (w + xb if align == "right" else 0)), y)
    cr.show_text(s)
    return w


def rrect(cr, x, y, w, h, r):
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0); cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi); cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()


def verdict(e):
    if e["keep"]:
        return "KEPT", TEAL
    n = e["note"]
    if "after 3" in n or "first seed" in n:
        return "DROPPED EARLY", PINK
    if "minimum" in n:
        return "TOO SMALL", BLUE
    return "NOT SIGNIFICANT", AMBER


def grid(cr):
    cr.set_source_rgb(*GRID); cr.set_line_width(1)
    for x in range(0, W, 24):
        cr.move_to(x + 0.5, 0); cr.line_to(x + 0.5, H)
    for y in range(0, H, 24):
        cr.move_to(0, y + 0.5); cr.line_to(W, y + 0.5)
    cr.stroke()


def main(ledger_path, task, n_show=16, per=30):
    L = [json.loads(l) for l in open(ledger_path)][:n_show]
    name, metric, hib = META[task]
    claimed = [e["claimed"] for e in L]
    lo, hi = min(claimed), max(claimed)
    pad = (hi - lo) * 0.15 + 1e-6
    lo, hi = lo - pad, hi + pad
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    tmp = Path(tempfile.mkdtemp())
    total = len(L) * per + 50
    for f in range(total):
        i = min(f // per, len(L) - 1)
        t = (f % per) / per if f < len(L) * per else 1.0
        e = L[i]
        cr = cairo.Context(surf)
        cr.set_source_rgb(*PAPER); cr.paint(); grid(cr)
        txt(cr, 30, 42, "autoresearch-wireless-lab", 22, INK, True)
        txt(cr, 30, 66, f"{name} · replayed from a real ledger · {metric}, {'higher' if hib else 'lower'} is better", 13, SOFT)
        # notebook
        cr.set_source_rgb(1, 1, 1); rrect(cr, 24, 84, 520, 452, 12); cr.fill()
        cr.set_source_rgb(0.93, 0.35, 0.45); cr.set_line_width(1.5); cr.move_to(64, 90); cr.line_to(64, 530); cr.stroke()
        slide = 1 - min(t * 4, 1)
        for j in range(i, max(-1, i - 9), -1):
            row = i - j
            y = 120 + (row - slide * (1 if j != i else 0)) * 50 if j != i else 120 - slide * 30
            if y > 520:
                continue
            ej = L[j]
            alpha_new = min(t * 4, 1) if j == i else 1
            txt(cr, 34, y + 6, f"{ej['iter']:>2}", 12, SOFT, mono=True)
            txt(cr, 76, y, ej["change"][:44], 13.5, INK, True)
            txt(cr, 76, y + 18, ej["why"][:52], 11.5, SOFT)
            if j != i or t > 0.75:
                lab, col = verdict(ej)
                cr.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); cr.set_font_size(10.5)
                w = cr.text_extents(lab)[2]
                cr.set_source_rgb(*col); rrect(cr, 530 - w - 26, y - 13, w + 16, 20, 10); cr.fill()
                txt(cr, 530 - w - 18, y + 1, lab, 10.5, (1, 1, 1), True)
            del alpha_new
        # paired seeds panel
        x0, y0, pw, ph = 570, 92, 404, 230
        cr.set_source_rgb(1, 1, 1); rrect(cr, x0, y0, pw, ph, 12); cr.fill()
        txt(cr, x0 + 16, y0 + 26, f"experiment {e['iter']}: paired seeds", 14, INK, True)
        seeds = len(e["cand"])
        vals = e["cand"] + [c for c in e["champ"] if c is not None]
        vlo, vhi = min(vals), max(vals)
        vp = (vhi - vlo) * 0.2 + 1e-9
        vlo, vhi = vlo - vp, vhi + vp
        shown = min(seeds, int(t / 0.7 * seeds) + 1) if t < 0.7 else seeds
        for k in range(shown):
            yy = y0 + 54 + k * (150 / max(seeds, 1))
            ch = e["champ"][k] if k < len(e["champ"]) and e["champ"][k] is not None else None
            ca = e["cand"][k]
            sx = lambda v: x0 + 30 + (v - vlo) / (vhi - vlo) * (pw - 60)
            if ch is not None:
                better = (ca > ch) == hib
                cr.set_source_rgb(*(TEAL if better else PINK)); cr.set_line_width(2)
                cr.move_to(sx(ch), yy); cr.line_to(sx(ca), yy); cr.stroke()
                cr.set_source_rgb(*CHAMP); cr.arc(sx(ch), yy, 5, 0, 2 * math.pi); cr.fill()
            cr.set_source_rgb(*BLUE); cr.arc(sx(ca), yy, 5.5, 0, 2 * math.pi); cr.fill()
        txt(cr, x0 + 16, y0 + ph - 18, f"seeds {e['seeds'][0]}–{e['seeds'][-1]}", 11, SOFT, mono=True)
        if t > 0.7:
            ptxt = f"p = {e['p']:.3f}" if e["p"] is not None else "stopped after 3 seeds"
            txt(cr, x0 + pw - 16, y0 + ph - 18, f"gain {e['gain']:+.3f} · {ptxt}", 12, INK, True, align="right")
        # claimed best curve
        x1, y1, cw, chh = 570, 338, 404, 198
        cr.set_source_rgb(1, 1, 1); rrect(cr, x1, y1, cw, chh, 12); cr.fill()
        txt(cr, x1 + 16, y1 + 26, "the loop's best so far", 14, INK, True)
        pts = []
        for j in range(i + 1):
            xx = x1 + 30 + j / max(len(L) - 1, 1) * (cw - 60)
            yv = claimed[j]
            frac = (yv - lo) / (hi - lo)
            yy = y1 + chh - 24 - (frac if hib else 1 - frac) * (chh - 70)
            pts.append((xx, yy))
        if len(pts) > 1:
            cr.set_source_rgb(*TEAL); cr.set_line_width(2.6)
            cr.move_to(*pts[0])
            for a, b in zip(pts, pts[1:]):
                mx = (a[0] + b[0]) / 2
                cr.curve_to(mx, a[1], mx, b[1], b[0], b[1])
            cr.stroke()
        for p_, ej in zip(pts, L):
            cr.set_source_rgb(*(TEAL if ej["keep"] else CHAMP)); cr.arc(p_[0], p_[1], 4 if ej["keep"] else 2.5, 0, 2 * math.pi); cr.fill()
        txt(cr, x1 + cw - 16, y1 + 26, f"{claimed[i]:.3f}", 14, INK, True, align="right")
        txt(cr, x1 + 16, y1 + chh - 8, f"{e['runs']} training runs spent", 11, SOFT)
        surf.write_to_png(str(tmp / f"{f:04d}.png"))
    pal = tmp / "pal.png"
    out = ROOT / "assets" / "ticker.gif"
    out.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=128", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi",
                    "paletteuse=dither=none", str(out)], check=True)
    print(out.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
