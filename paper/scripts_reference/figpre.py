# Preamble for every figure cell: loads the figure-style helpers, palette, helpers. Run with exec(open(...).read()) at cell top level.
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

import json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from PIL import Image

ROOT = "<WORKING_FOLDER>"
DATA = ROOT + "/data"; FIG = ROOT + "/figs"; SNAP = "<REPO>/results/frozen_v9/results"
os.makedirs(FIG, exist_ok=True)
scratch = pathlib.Path(os.environ.get("CS_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)

# one colour per entity across the whole paper (Okabe-Ito, colour-vision safe)
COL = {"S1": "#6B6B6B", "S2": "#56B4E9", "S3": "#E69F00", "S4": "#0072B2", "S4b": "#7FB3D9", "S5": "#009E73", "S6": "#CC79A7", "S7": "#7A5C00"}
MK = {"S1": "o", "S2": "s", "S3": "^", "S4": "o", "S4b": "o", "S5": "D", "S6": "v", "S7": "P"}
LS = {"S1": "-", "S2": "-", "S3": "-", "S4": "-", "S4b": "--", "S5": "-", "S6": ":", "S7": "--"}
NAME = {"S1": "S1 Round-Robin", "S2": "S2 detector only", "S3": "S3 PPO only", "S4": "S4 detector+PPO", "S4b": "S4b threat-blind PPO",
        "S5": "S5 LSTM+detector+PPO", "S6": "S6 closed form", "S7": "S7 MA(10)+detector+PPO"}
SCN = ["normal", "critical_health", "ddos"]
SCN_LAB = {"normal": "normal", "critical_health": "critical health", "ddos": "DDoS"}
GREY = "#6B6B6B"; LIGHT = "#E8E8E8"; INK = "#222222"
BLUE_DARK = "#0072B2"; ORANGE = "#E69F00"; GREEN = "#009E73"; SKY = "#56B4E9"; PINK = "#CC79A7"; ALARM = "#D55E00"


def save_check(fig, name, final_w, min_pt=7, dpi=400):
    """Save figs/<name>.png, run rule 8.1, write a whole-figure scratch image for the eye check (rule 8.2)."""
    path = f"{FIG}/{name}.png"
    fig.savefig(path, dpi=dpi)
    found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
    findings = {k: v for k, v in found.items() if v}
    w = round(Image.open(path).size[0] / dpi, 2)
    status = f"found {findings}" if findings else ("not checked" if () in found.values() else "nothing found")
    print(f"[{name}] saved width {w} in (target {final_w}); layout check: {status}")
    im = Image.open(path); px = int(final_w * 140)
    (scratch / f"{name}.png").unlink(missing_ok=True)
    im.resize((px, round(im.height * px / im.width))).save(scratch / f"{name}.png")
    plt.close(fig)
    return path


def box(ax, x, y, w, h, text="", fc="#FFFFFF", ec=GREY, lw=0.8, fs=7, tc=INK, r=0.02, weight="normal", ha="center", va="center", ls="-", z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.012
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, color=tc, weight=weight, zorder=z + 1, linespacing=1.15)
    return p


def arrow(ax, p0, p1, color=GREY, lw=0.9, style="-|>", ms=7, ls="-", rad=0.0, z=4):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


N = json.load(open(DATA + "/nums.json"))
apply_figure_style()
