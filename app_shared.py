"""
Helpers for the Streamlit app: cached artifact loading, theme/CSS, input widgets, polished charts
and HTML result cards. Inference only: the saved model is loaded and queried, never refitted.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, FancyBboxPatch
import numpy as np
import pandas as pd
import streamlit as st

import xai_utils as xu

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

# ----------------------------------------------------------------------------- palette (dark theme, colour-blind safe)
UP = "#F5853F"        # raises the estimate (orange)
DOWN = "#4EA1E8"      # lowers the estimate (blue)
UP_DARK = "#B4530C"
DOWN_DARK = "#1D5F96"
TEAL = "#2DD4BF"
GREY = "#9AA4AF"
MUTED = "#6B7380"
INK = "#E6EDF3"
PANEL = "#1C2027"
GRID = "#2C323C"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "text.color": INK, "axes.labelcolor": "#C9D1D9", "xtick.color": "#C9D1D9",
                     "ytick.color": INK})

CSS = """
<style>
.block-container {padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0F766E 0%, #0E7490 45%, #4338CA 100%); border-radius: 18px;
       padding: 22px 28px; margin-bottom: 18px; color: #fff;}
.hero .ttl {color: #fff; font-size: 2.1rem; font-weight: 800; line-height: 1.2; margin: 0 0 6px 0;}
.hero p {color: #E6FFFA; font-size: 1.05rem; margin: 0;}
.hero .tag {display: inline-block; background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
            border-radius: 999px; padding: 2px 12px; font-size: 0.8rem; margin-top: 10px; color: #fff;}
.sec {display: flex; align-items: center; gap: 10px; font-size: 1.4rem; font-weight: 700; margin: 18px 0 10px;}
.sec .num {background: #0D9488; color: #fff; width: 32px; height: 32px; border-radius: 50%; display: inline-flex;
           align-items: center; justify-content: center; font-size: 1rem; font-weight: 700;}
.sec .sub {font-size: 0.9rem; font-weight: 400; color: #9AA4AF; margin-left: 4px;}
.grp {font-weight: 700; color: #5EEAD4; font-size: 1rem; margin-bottom: 2px;}
.risk-card {border-radius: 16px; padding: 18px 22px; color: #fff; margin-bottom: 10px;}
.risk-card .label {font-size: 1.02rem; font-weight: 600;}
.risk-card .big {font-size: 3rem; font-weight: 800; line-height: 1.05; margin: 4px 0;}
.risk-card .sub {font-size: 0.92rem;}
.split {display: flex; height: 34px; border-radius: 10px; overflow: hidden; margin: 8px 0 4px; font-weight: 700;
        font-size: 0.9rem;}
.split div {display: flex; align-items: center; padding: 0 10px; color: #fff; white-space: nowrap;}
.splitlab {display: flex; justify-content: space-between; font-size: 0.82rem; color: #9AA4AF;}
.pair {display: grid; grid-template-columns: 1fr 1.25fr; gap: 1.2rem; align-items: stretch; margin: 0.2rem 0 0.6rem;}
.pair .box {margin: 0; height: 100%; display: flex; flex-direction: column;}
.verdict {margin-top: auto; padding: 10px 12px; border-radius: 10px; background: rgba(20,184,166,0.12);
          border-left: 4px solid #14B8A6; font-size: 0.95rem;}
.tiles {display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 8px 0 10px;}
.tile {background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px;
       padding: 8px 10px; text-align: center;}
.tile .k {font-size: 0.75rem; color: #9AA4AF;}
.tile .v {font-size: 1.35rem; font-weight: 700; line-height: 1.3;}
.tile .h {font-size: 0.75rem; color: #9AA4AF;}
@media (max-width: 800px) {.pair {grid-template-columns: 1fr;}}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 8px; margin: 8px 0;}
.card {background: rgba(20,184,166,0.07); border: 1px solid rgba(20,184,166,0.25); border-radius: 12px;
       padding: 10px 12px;}
.card .k {font-size: 0.78rem; color: #9AA4AF; text-transform: uppercase; letter-spacing: 0.03em;}
.card .v {font-size: 1.2rem; font-weight: 700; color: #E6EDF3; margin: 2px 0;}
.card .h {font-size: 0.8rem; color: #9AA4AF; line-height: 1.3;}
.chip {display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.82rem; font-weight: 700;
       margin: 3px 6px 3px 0; color: #fff;}
.box {border-radius: 14px; padding: 14px 16px; border: 1px solid rgba(255,255,255,0.10);
      background: rgba(255,255,255,0.03); margin-bottom: 10px; height: 100%;}
.box h4 {margin: 0 0 6px 0; font-size: 1.02rem;}
.box ul {margin: 4px 0 0 0; padding-left: 18px;}
.up {color: #F5853F; font-weight: 700;} .down {color: #4EA1E8; font-weight: 700;}
.stat {display: flex; justify-content: space-between; border-bottom: 1px dashed rgba(255,255,255,0.10);
       padding: 5px 0; font-size: 0.92rem;}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {font-size: 1.05rem; font-weight: 700;
       padding: 0.6rem 1.4rem; border-radius: 10px; background: linear-gradient(120deg, #0F766E 0%, #0E7490 100%);
       border: none;}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {border-radius: 10px;}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {color: #5EEAD4;}
</style>
"""


def hero(title, subtitle, tag=None):
    t = f'<div class="tag">{tag}</div>' if tag else ""
    st.markdown(f'<div class="hero"><div class="ttl">{title}</div><p>{subtitle}</p>{t}</div>', unsafe_allow_html=True)


def section(num, title, sub=""):
    s = f'<span class="sub">{sub}</span>' if sub else ""
    st.markdown(f'<div class="sec"><span class="num">{num}</span>{title}{s}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model and explainers…")
def load_artifacts():
    meta = json.loads((ART / "model_meta.json").read_text())
    model = joblib.load(ART / "model.joblib")
    background = pd.read_csv(ART / "shap_background.csv")
    lime_train = pd.read_csv(ART / "lime_train_sample.csv")
    examples = pd.read_csv(ART / "example_rows.csv")
    shap_explainer = None
    if (ART / "shap_explainer.joblib").exists():
        try:
            shap_explainer = joblib.load(ART / "shap_explainer.joblib")
        except Exception:
            shap_explainer = None
    if shap_explainer is None:   # rebuilding the explainer is not training: it reads model + background
        shap_explainer = xu.build_shap_explainer(model, background)
    examples["_p"] = xu.positive_proba(model, examples[xu.FEATURES])
    return meta, model, shap_explainer, lime_train, examples


# ----------------------------------------------------------------------------- inputs
DEFAULTS = {f: 0 for f in xu.BINARY}
DEFAULTS.update({"CholCheck": 1, "AnyHealthcare": 1, "Fruits": 1, "Veggies": 1, "PhysActivity": 1,
                 "BMI": 27, "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0, "Age": 8, "Education": 5, "Income": 6})
SELECT_FEATURES = ["GenHlth", "Age", "Education", "Income"]
NUMBER_FEATURES = ["BMI", "MentHlth", "PhysHlth"]
GROUPS = [
    ("🩺 Health conditions", ["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk"]),
    ("⚖️ Body and general health", ["BMI", "GenHlth", "MentHlth", "PhysHlth"]),
    ("🏃 Lifestyle", ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"]),
    ("👤 Background and care", ["Sex", "Age", "Education", "Income", "AnyHealthcare", "NoDocbcCost"]),
]


def to_widget(f, code):
    return int(code) if f in NUMBER_FEATURES else xu.CODE_LABELS[f][int(code)]


def from_widget(f, val):
    if f in NUMBER_FEATURES:
        return int(val)
    inv = {v: k for k, v in xu.CODE_LABELS[f].items()}
    return inv.get(val, val)


def answer_widget(f, key):
    if f in NUMBER_FEATURES:
        lo, hi = xu.FEATURE_RANGES[f]
        return st.number_input(xu.SHORT[f], min_value=lo, max_value=hi, step=1, key=key, help=xu.QUESTION[f])
    if f in SELECT_FEATURES:
        return st.selectbox(xu.SHORT[f], list(xu.CODE_LABELS[f].values()), key=key, help=xu.QUESTION[f])
    return st.radio(xu.SHORT[f], list(xu.CODE_LABELS[f].values()), key=key, horizontal=True, help=xu.QUESTION[f])


# ----------------------------------------------------------------------------- helpers
def answer_label(f, x):
    return f"{xu.SHORT[f]}: {xu.value_text(f, x[f])}"


def fidelity_band(r2):
    """LIME fidelity bands from Ch. 19 (Sec. 2.6) of the course notes."""
    if r2 > 0.9:
        return "excellent", "#0D9488"
    if r2 > 0.7:
        return "good", "#1D5F96"
    if r2 > 0.5:
        return "moderate", "#8C6D1F"
    return "poor", "#B4530C"


def _fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=PANEL)
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig, ax


# ----------------------------------------------------------------------------- charts
def gauge_figure(p, base, thr):
    """Half-ring gauge: blue zone below the decision threshold, orange above; needle at this person."""
    fig, ax = plt.subplots(figsize=(5.2, 3.0), facecolor=PANEL)
    ax.set_facecolor(PANEL)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.38, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ang = lambda v: 180 - 180 * v   # 0% at the left, 100% at the right
    r, w = 1.0, 0.24
    ax.add_patch(Wedge((0, 0), r, ang(thr), 180, width=w, color=DOWN, alpha=0.28, lw=0))
    ax.add_patch(Wedge((0, 0), r, 0, ang(thr), width=w, color=UP, alpha=0.28, lw=0))
    col = UP if p >= thr else DOWN
    ax.add_patch(Wedge((0, 0), r, ang(p), 180, width=w, color=col, lw=0))
    for v, lab in ((0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")):
        a = np.deg2rad(ang(v))
        ax.text(1.14 * np.cos(a), 1.14 * np.sin(a), lab, ha="center", va="center", fontsize=8, color=GREY)
    for v, lab, ls in ((thr, f"threshold {thr:.0%}", "--"), (base, f"average {base:.0%}", ":")):
        a = np.deg2rad(ang(v))
        ax.plot([0.72 * np.cos(a), 1.02 * np.cos(a)], [0.72 * np.sin(a), 1.02 * np.sin(a)], color=INK, lw=1.4, ls=ls)
    a = np.deg2rad(ang(p))
    ax.plot([0, 0.68 * np.cos(a)], [0, 0.68 * np.sin(a)], color=INK, lw=3, solid_capstyle="round")
    ax.add_patch(plt.Circle((0, 0), 0.06, color=INK))
    ax.text(0, -0.17, f"{p:.1%}", ha="center", va="center", fontsize=24, fontweight="bold", color=col)
    ax.text(-1.0, -0.33, f"┄ average {base:.1%}", ha="left", va="center", fontsize=8, color=GREY)
    ax.text(1.0, -0.33, f"– – threshold {thr:.1%}", ha="right", va="center", fontsize=8, color=GREY)
    fig.tight_layout(pad=0.2)
    return fig


def shap_waterfall(res, max_display=8):
    """Polished waterfall read top-down: average person -> each answer's push -> this person."""
    phi = np.asarray(res["shap"]["phi"])
    base, final = res["shap"]["base"], res["shap"]["recon"]
    x = res["x"]
    order = list(np.argsort(-np.abs(phi)))
    keep, rest = order[:max_display], order[max_display:]
    items = [(answer_label(xu.FEATURES[i], x), float(phi[i])) for i in keep]
    if rest:
        items.append((f"{len(rest)} other answers combined", float(phi[rest].sum())))
    n = len(items)
    fig, ax = _fig(7.6, 0.52 * (n + 2) + 0.9)
    ys = list(range(n + 1, -1, -1))           # top row = average person, bottom row = this person
    run = base
    lefts = []
    for _, v in items:
        lefts.append(run)
        run += v
    lo = min([base, final] + [min(l, l + v) for l, (_, v) in zip(lefts, items)])
    hi = max([base, final] + [max(l, l + v) for l, (_, v) in zip(lefts, items)])
    span = max(hi - lo, 0.02)
    pad = span * 0.16
    ax.set_xlim(max(0, lo - pad), min(1.0, hi + pad * 1.6))
    # start and end rows
    ax.scatter([base], [ys[0]], s=90, color=GREY, zorder=3)
    ax.text(base, ys[0] + 0.38, f"{base:.1%}", ha="center", fontsize=9, color=GREY)
    ax.scatter([final], [ys[-1]], s=140, color=UP if final >= base else DOWN, zorder=3, edgecolor=INK, lw=1)
    ax.text(final, ys[-1] - 0.55, f"{final:.1%}", ha="center", fontsize=10.5, fontweight="bold",
            color=UP if final >= base else DOWN)
    for k, ((label, v), left) in enumerate(zip(items, lefts)):
        y = ys[k + 1]
        c = UP if v >= 0 else DOWN
        ax.barh(y, v, left=left, height=0.62, color=c, lw=0, zorder=2)
        ax.plot([left + v, left + v], [y - 0.31, ys[k + 2] + 0.31], color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.text(max(left, left + v) + span * 0.015, y, f"{v * 100:+.1f} pts", va="center", fontsize=9,
                color=c, fontweight="bold")
    ax.plot([base, base], [ys[0] - 0.2, ys[1] + 0.3], color=MUTED, lw=0.8, ls=":")
    labels = ["Average person"] + [lab for lab, _ in items] + ["This person"]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.5)
    for t in (ax.get_yticklabels()[0], ax.get_yticklabels()[-1]):
        t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=0, labelsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.9, n + 1.8)
    ax.set_xlabel("Estimated probability of prediabetes or diabetes", fontsize=9)
    fig.tight_layout()
    return fig


def lime_bars(res, max_display=8):
    """Diverging bars of LIME weights, labelled with the person's answers."""
    w = np.asarray(res["lime"]["weights"])
    x = res["x"]
    order = list(np.argsort(-np.abs(w)))[:max_display][::-1]
    vals = [w[i] for i in order]
    labels = [answer_label(xu.FEATURES[i], x) for i in order]
    n = len(order)
    fig, ax = _fig(7.6, 0.5 * n + 1.1)
    m = max(abs(v) for v in vals) if vals else 0.01
    ax.set_xlim(-m * 1.35, m * 1.35)
    ax.axvspan(-m * 1.35, 0, color=DOWN, alpha=0.05, lw=0)
    ax.axvspan(0, m * 1.35, color=UP, alpha=0.05, lw=0)
    for y, v in enumerate(vals):
        c = UP if v >= 0 else DOWN
        ax.barh(y, v, height=0.62, color=c, lw=0, zorder=2)
        ax.text(v + (m * 0.03 if v >= 0 else -m * 0.03), y, f"{v * 100:+.1f} pts", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=c, fontweight="bold")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=0, labelsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+g}"))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Effect on the estimate in LIME's local model (percentage points)", fontsize=9)
    ax.text(-m * 1.3, n - 0.45, "◀ lowers the estimate", fontsize=8.5, color=DOWN, va="top")
    ax.text(m * 1.3, n - 0.45, "raises the estimate ▶", fontsize=8.5, color=UP, va="top", ha="right")
    fig.tight_layout()
    return fig


def agreement_figure(res, k_show=5):
    """Two ranked lists side by side; lines join the same answer, shaded rows are the top 3."""
    w = np.asarray(res["lime"]["weights"])
    phi = np.asarray(res["shap"]["phi"])
    tl = xu.top_k(w, k_show)
    ts = xu.top_k(phi, k_show)
    shared3 = set(res["agreement"]["shared"])
    fig, ax = _fig(7.6, 0.55 * k_show + 1.25)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, k_show + 0.9)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, k_show - 3 - 0.45), 9.9, 3.0, boxstyle="round,pad=0,rounding_size=0.15",
                                color="#14B8A6", alpha=0.08, lw=0))
    ax.text(2.2, k_show + 0.45, "LIME ranking", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(7.8, k_show + 0.45, "SHAP ranking", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    yl = {f: k_show - 1 - i for i, f in enumerate(tl)}
    ys = {f: k_show - 1 - i for i, f in enumerate(ts)}
    for f in set(tl) & set(ts):
        hl = f in shared3
        ax.plot([4.35, 5.65], [yl[f], ys[f]], color="#2DD4BF" if hl else MUTED, lw=2.2 if hl else 1,
                alpha=1 if hl else 0.7)
    for f, y in yl.items():
        v = w[xu.FEATURES.index(f)]
        hl = f in shared3
        ax.text(0.3, y, f"{k_show - y}", fontsize=9, color=GREY, va="center")
        ax.text(0.75, y, xu.SHORT[f], fontsize=9.5, va="center", color=INK, fontweight="bold" if hl else "normal")
        ax.text(4.25, y, f"{v * 100:+.1f}", fontsize=9, va="center", ha="right", color=UP if v >= 0 else DOWN,
                fontweight="bold")
    for f, y in ys.items():
        v = phi[xu.FEATURES.index(f)]
        hl = f in shared3
        ax.text(5.75, y, f"{v * 100:+.1f}", fontsize=9, va="center", color=UP if v >= 0 else DOWN, fontweight="bold")
        ax.text(6.55, y, xu.SHORT[f], fontsize=9.5, va="center", color=INK, fontweight="bold" if hl else "normal")
        ax.text(9.75, y, f"{k_show - y}", fontsize=9, color=GREY, va="center", ha="right")
    ax.text(5, -0.5, "Shaded rows = top 3 · lines join the same answer · bold = in both top-3 lists · values in percentage points",
            ha="center", fontsize=8, color=GREY)
    fig.tight_layout(pad=0.3)
    return fig


# ----------------------------------------------------------------------------- HTML pieces
def cards_html(items):
    """items: list of (label, value, hint) -> responsive grid of small cards."""
    cells = "".join(f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="h">{h}</div></div>'
                    for k, v, h in items)
    return f'<div class="cards">{cells}</div>'


def chip(text, colour):
    return f'<span class="chip" style="background:{colour}">{text}</span>'


def split_bar_html(p):
    q = 1 - p
    a = max(q * 100, 0.5)
    b = max(p * 100, 0.5)
    lab_a = f"{q:.1%}" if q > 0.12 else ""
    lab_b = f"{p:.1%}" if p > 0.12 else ""
    return (f'<div class="split"><div style="width:{a}%;background:{DOWN_DARK}">{lab_a}</div>'
            f'<div style="width:{b}%;background:{UP_DARK}">{lab_b}</div></div>'
            f'<div class="splitlab"><span>No diabetes {q:.1%}</span><span>Prediabetes or diabetes {p:.1%}</span></div>')
