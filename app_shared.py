"""
Shared helpers for the Streamlit app pages: artifact loading, colours, Vega-Lite chart specs,
what-if / counterfactual search, live LIME stability check and CSV export.

Everything here is inference only: the saved model is loaded and queried, never refitted.
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import xai_utils as xu

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
EXP = ROOT / "experiments"

# Colour-blind-safe palette (orange vs blue instead of red vs green)
UP = "#F5853F"       # raises the estimate (orange, tuned for a dark page)
DOWN = "#4EA1E8"     # lowers the estimate (blue, tuned for a dark page)
UP_DARK = "#B4530C"
DOWN_DARK = "#1D5F96"
GREY = "#9AA4AF"
INK = "#E6EDF3"
PANEL = "#1C2027"     # chart background

CSS = """
<style>
:root {--brand: #14B8A6; --brand-text: #5EEAD4; --brand-soft: rgba(20,184,166,0.10); --brand-line: rgba(20,184,166,0.30);}
.block-container {padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #0F766E 0%, #0E7490 45%, #4338CA 100%); border-radius: 18px;
       padding: 22px 28px; margin-bottom: 14px; color: #fff;}
.hero .ttl {color: #fff; font-size: 2.1rem; font-weight: 800; line-height: 1.2; margin: 0 0 6px 0;}
.hero p {color: #E6FFFA; font-size: 1.05rem; margin: 0;}
.hero .tag {display: inline-block; background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
            border-radius: 999px; padding: 2px 12px; font-size: 0.8rem; margin-top: 10px; color: #fff;}
.sec {display: flex; align-items: center; gap: 10px; font-size: 1.45rem; font-weight: 700; margin: 6px 0 10px;}
.sec .num {background: #0D9488; color: #fff; width: 32px; height: 32px; border-radius: 50%; display: inline-flex;
           align-items: center; justify-content: center; font-size: 1rem; font-weight: 700;}
.hint {border-radius: 12px; padding: 12px 14px; font-size: 0.95rem; min-height: 120px; color: inherit;
       border: 1px solid rgba(128,128,128,0.22); border-top: 5px solid var(--c); background: var(--bg);}
.hint b.t {color: var(--c); font-size: 1rem;}
div[data-testid="stMetric"] {background: var(--brand-soft); border: 1px solid var(--brand-line);
       border-radius: 12px; padding: 10px 14px;}
div[data-testid="stMetricValue"] {font-size: 1.5rem; color: var(--brand-text);}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {font-size: 1.05rem; font-weight: 700;
       padding: 0.6rem 1.4rem; border-radius: 10px;
       background: linear-gradient(120deg, #0F766E 0%, #0E7490 100%); border: none;}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {border-radius: 10px; border-color: var(--brand-line);}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {color: var(--brand-text);}
.stTabs [data-baseweb="tab"] {font-weight: 600;}
.risk-card {border-radius: 16px; padding: 18px 22px; margin-bottom: 10px; color: #fff;}
.risk-card .big {font-size: 2.8rem; font-weight: 800; line-height: 1.1;}
.risk-card .label {font-size: 1.05rem; font-weight: 600;}
.risk-card .sub {font-size: 0.92rem; margin-top: 4px;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
       font-weight: 600; margin-left: 6px; color: #fff;}
.legend-up {color: #F5853F; font-weight: 700;} .legend-down {color: #4EA1E8; font-weight: 700;}
</style>
"""

HINT_COLOURS = [("#2DD4BF", "rgba(45,212,191,0.07)"), ("#818CF8", "rgba(129,140,248,0.08)"),
                ("#FB923C", "rgba(251,146,60,0.08)"), ("#C084FC", "rgba(192,132,252,0.08)")]


def hero(title, subtitle, tag=None):
    t = f'<div class="tag">{tag}</div>' if tag else ""
    st.markdown(f'<div class="hero"><div class="ttl">{title}</div><p>{subtitle}</p>{t}</div>', unsafe_allow_html=True)


def section(num, title):
    st.markdown(f'<div class="sec"><span class="num">{num}</span>{title}</div>', unsafe_allow_html=True)


def hint(i, title, body):
    c, bg = HINT_COLOURS[i % len(HINT_COLOURS)]
    return (f'<div class="hint" style="--c:{c};--bg:{bg}"><b class="t">{title}</b><br>{body}</div>')


VL_CONFIG = {"font": "sans-serif", "view": {"stroke": None}, "background": "#1C2027", "padding": 12,
             "axis": {"labelFontSize": 12, "titleFontSize": 12, "grid": False, "labelColor": "#C9D1D9",
                      "titleColor": "#C9D1D9", "domainColor": "#4B5563", "tickColor": "#4B5563"},
             "legend": {"labelFontSize": 12, "labelColor": "#C9D1D9", "titleColor": "#C9D1D9"},
             "text": {"color": "#E6EDF3"}}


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


@st.cache_data(show_spinner=False)
def load_experiments():
    """Saved experiment records from the Colab run (read-only), for the insights page."""
    out = {}
    def csv(name, **kw):
        p = EXP / name
        return pd.read_csv(p, **kw) if p.exists() else None
    def js(name):
        p = EXP / name
        return json.loads(p.read_text()) if p.exists() else None
    out["test_metrics"] = csv("test_metrics.csv", index_col=0)
    out["cv_summary"] = csv("cv_summary.csv")
    out["global_shap"] = csv("global_mean_abs_shap.csv")
    xe = csv("xai_eval_30.csv")
    if xe is None:
        full = csv("xai_eval.csv")
        xe = full[full.order < 30] if full is not None else None
    out["xai30"] = xe
    out["tradeoff"] = js("tradeoff.json")
    out["cases"] = js("cases.json")
    out["stability"] = js("seed_stability_summary.json")
    out["run_info"] = js("run_info.json")
    return out


# ----------------------------------------------------------------------------- answers
DEFAULTS = {f: 0 for f in xu.BINARY}
DEFAULTS.update({"CholCheck": 1, "AnyHealthcare": 1, "Fruits": 1, "Veggies": 1, "PhysActivity": 1,
                 "BMI": 27, "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0, "Age": 8, "Education": 5, "Income": 6})
SELECT_FEATURES = ["GenHlth", "Age", "Education", "Income"]
NUMBER_FEATURES = ["BMI", "MentHlth", "PhysHlth"]
STEPS = [
    ("Health conditions", "🩺", ["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk"]),
    ("Body and general health", "⚖️", ["BMI", "GenHlth", "MentHlth", "PhysHlth"]),
    ("Lifestyle", "🏃", ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"]),
    ("Background and care", "👤", ["Sex", "Age", "Education", "Income", "AnyHealthcare", "NoDocbcCost"]),
]


def to_widget(f, code):
    return int(code) if f in NUMBER_FEATURES else xu.CODE_LABELS[f][int(code)]


def from_widget(f, val):
    if f in NUMBER_FEATURES:
        return int(val)
    inv = {v: k for k, v in xu.CODE_LABELS[f].items()}
    return inv.get(val, val)


def answer_widget(f, key, on_change=None, args=None, label=None):
    """One input widget for feature f. The caller sets st.session_state[key] before calling."""
    label = label or xu.SHORT[f]
    if f in NUMBER_FEATURES:
        lo, hi = xu.FEATURE_RANGES[f]
        return st.number_input(label, min_value=lo, max_value=hi, step=1, key=key, help=xu.QUESTION[f],
                               on_change=on_change, args=args)
    if f in SELECT_FEATURES:
        return st.selectbox(label, list(xu.CODE_LABELS[f].values()), key=key, help=xu.QUESTION[f],
                            on_change=on_change, args=args)
    return st.radio(label, list(xu.CODE_LABELS[f].values()), key=key, horizontal=True, help=xu.QUESTION[f],
                    on_change=on_change, args=args)


# ----------------------------------------------------------------------------- charts (Vega-Lite)
def _fmt_pts(v):
    return f"{v * 100:+.1f}"


def shap_spec(res, max_display=10):
    """Waterfall of SHAP values read top-down: starts at the average estimate, ends at this person's."""
    phi = np.asarray(res["shap"]["phi"])
    base = res["shap"]["base"]
    order = list(np.argsort(-np.abs(phi)))
    keep, rest = order[:max_display], order[max_display:]
    items = [(f"{xu.SHORT[xu.FEATURES[i]]} = {xu.value_text(xu.FEATURES[i], res['x'][xu.FEATURES[i]])}",
              float(phi[i])) for i in keep]
    if rest:
        items.append((f"{len(rest)} other answers combined", float(phi[rest].sum())))
    rows, start = [], base
    for k, (label, v) in enumerate(items):
        end = start + v
        rows.append({"label": label, "start": start, "end": end, "points": round(v * 100, 2),
                     "pts_txt": _fmt_pts(v), "direction": "raises" if v >= 0 else "lowers",
                     "textpos": max(start, end), "from_pct": f"{start:.1%}", "to_pct": f"{end:.1%}", "k": k})
        start = end
    lo = min([base] + [min(r["start"], r["end"]) for r in rows])
    hi = max([base] + [max(r["start"], r["end"]) for r in rows])
    pad = max(hi - lo, 0.02) * 0.18
    df = pd.DataFrame(rows)
    spec = {
        "height": 30 * len(rows) + 30, "width": "container",
        "layer": [
            {"mark": {"type": "bar", "cornerRadius": 2, "height": {"band": 0.68}},
             "encoding": {
                 "y": {"field": "label", "type": "nominal", "sort": None,
                       "axis": {"title": None, "labelLimit": 300}},
                 "x": {"field": "start", "type": "quantitative", "title": "Predicted probability",
                       "scale": {"domain": [max(0, lo - pad), min(1, hi + pad)], "zero": False},
                       "axis": {"format": ".0%"}},
                 "x2": {"field": "end"},
                 "color": {"field": "direction", "type": "nominal",
                           "scale": {"domain": ["raises", "lowers"], "range": [UP, DOWN]},
                           "legend": {"orient": "bottom", "title": None}},
                 "tooltip": [{"field": "label", "title": "Answer"},
                             {"field": "pts_txt", "title": "Effect (percentage points)"},
                             {"field": "from_pct", "title": "Running total before"},
                             {"field": "to_pct", "title": "Running total after"}]}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "fontSize": 11, "color": INK},
             "encoding": {"y": {"field": "label", "type": "nominal", "sort": None},
                          "x": {"field": "textpos", "type": "quantitative"},
                          "text": {"field": "pts_txt"}}},
            {"data": {"values": [{"x": float(base), "t": f"average {base:.1%}"},
                                 {"x": float(res['shap']['recon']), "t": f"this person {res['shap']['recon']:.1%}"}]},
             "mark": {"type": "rule", "strokeDash": [4, 3], "color": GREY},
             "encoding": {"x": {"field": "x", "type": "quantitative"},
                          "tooltip": [{"field": "t", "title": "Line"}]}},
        ],
        "config": VL_CONFIG,
    }
    return df, spec


def lime_spec(res, max_display=10):
    w = np.asarray(res["lime"]["weights"])
    order = list(np.argsort(-np.abs(w)))[:max_display]
    rows = [{"rule": res["lime"]["rules"].get(xu.FEATURES[i], xu.FEATURES[i]),
             "answer": f"{xu.SHORT[xu.FEATURES[i]]} = {xu.value_text(xu.FEATURES[i], res['x'][xu.FEATURES[i]])}",
             "weight": float(w[i]), "pts_txt": _fmt_pts(w[i]),
             "direction": "raises" if w[i] >= 0 else "lowers"} for i in order]
    df = pd.DataFrame(rows)
    spec = {
        "height": 30 * len(rows) + 20, "width": "container",
        "layer": [
            {"mark": {"type": "bar", "cornerRadius": 2, "height": {"band": 0.68}},
             "encoding": {
                 "y": {"field": "rule", "type": "nominal", "sort": None, "axis": {"title": None, "labelLimit": 300}},
                 "x": {"field": "weight", "type": "quantitative", "title": "LIME weight (change in probability)",
                       "axis": {"format": "+.0%"}},
                 "color": {"field": "direction", "type": "nominal",
                           "scale": {"domain": ["raises", "lowers"], "range": [UP, DOWN]},
                           "legend": {"orient": "bottom", "title": None}},
                 "tooltip": [{"field": "answer", "title": "Answer"}, {"field": "rule", "title": "LIME rule"},
                             {"field": "pts_txt", "title": "Weight (percentage points)"}]}},
            {"data": {"values": [{"x": 0}]}, "mark": {"type": "rule", "color": INK},
             "encoding": {"x": {"field": "x", "type": "quantitative"}}},
        ],
        "config": VL_CONFIG,
    }
    return df, spec


def compare_spec(p_before, p_after, threshold):
    df = pd.DataFrame([{"which": "Original answers", "p": float(p_before), "txt": f"{p_before:.1%}"},
                       {"which": "With your changes", "p": float(p_after), "txt": f"{p_after:.1%}"}])
    spec = {
        "height": 110, "width": "container",
        "layer": [
            {"mark": {"type": "bar", "cornerRadius": 3, "height": {"band": 0.6}},
             "encoding": {"y": {"field": "which", "type": "nominal", "sort": None, "axis": {"title": None}},
                          "x": {"field": "p", "type": "quantitative", "title": "Predicted probability",
                                "scale": {"domain": [0, max(0.5, float(p_before), float(p_after)) * 1.1]},
                                "axis": {"format": ".0%"}},
                          "color": {"field": "which", "type": "nominal", "legend": None,
                                    "scale": {"range": [GREY, DOWN if p_after <= p_before else UP]}},
                          "tooltip": [{"field": "which", "title": "Version"}, {"field": "txt", "title": "Probability"}]}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "fontSize": 12, "color": INK},
             "encoding": {"y": {"field": "which", "type": "nominal", "sort": None},
                          "x": {"field": "p", "type": "quantitative"}, "text": {"field": "txt"}}},
            {"data": {"values": [{"x": float(threshold), "t": f"decision threshold {threshold:.0%}"}]},
             "mark": {"type": "rule", "strokeDash": [4, 3], "color": GREY},
             "encoding": {"x": {"field": "x", "type": "quantitative"},
                          "tooltip": [{"field": "t", "title": "Line"}]}},
        ],
        "config": VL_CONFIG,
    }
    return df, spec


def stability_spec(long_df, order):
    spec = {
        "height": 30 * len(order) + 20, "width": "container",
        "layer": [
            {"mark": {"type": "bar", "color": GREY, "opacity": 0.55, "height": {"band": 0.6}},
             "encoding": {"y": {"field": "feature", "type": "nominal", "sort": order, "axis": {"title": None}},
                          "x": {"aggregate": "mean", "field": "weight", "type": "quantitative",
                                "title": "LIME weight: mean and spread over 5 seeds", "axis": {"format": "+.0%"}},
                          "tooltip": [{"field": "feature", "title": "Answer"},
                                      {"aggregate": "mean", "field": "weight", "title": "Mean weight", "format": "+.3f"},
                                      {"aggregate": "stdev", "field": "weight", "title": "SD", "format": ".3f"}]}},
            {"mark": {"type": "errorbar", "extent": "stdev", "color": INK},
             "encoding": {"y": {"field": "feature", "type": "nominal", "sort": order},
                          "x": {"field": "weight", "type": "quantitative"}}},
            {"mark": {"type": "point", "filled": True, "color": INK, "size": 28},
             "encoding": {"y": {"field": "feature", "type": "nominal", "sort": order},
                          "x": {"field": "weight", "type": "quantitative"},
                          "tooltip": [{"field": "seed", "title": "Seed"}, {"field": "weight", "format": "+.3f"}]}},
        ],
        "config": VL_CONFIG,
    }
    return spec


def gauge_figure(p, base, thr):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 1.35), facecolor=PANEL)
    ax.set_facecolor(PANEL)
    ax.axvspan(0, thr, color=DOWN, alpha=0.22, lw=0)
    ax.axvspan(thr, 1, color=UP, alpha=0.22, lw=0)
    ax.axvline(thr, color=GREY, ls="--", lw=1)
    ax.axvline(base, color=GREY, lw=1)
    ax.plot([p], [0.62], marker="v", ms=15, color=INK, clip_on=False)
    ha = "left" if p < 0.1 else ("right" if p > 0.9 else "center")
    ax.text(p, 1.04, f"This person {p:.1%}" if p < 0.1 else f"This person {p:.0%}", ha=ha, va="bottom",
            fontsize=9.5, fontweight="bold", color=INK, transform=ax.get_xaxis_transform())
    ax.text(base - 0.008, 0.14, f"average {base:.0%}", ha="right", va="center", fontsize=7.5, color=GREY)
    ax.text(thr + 0.008, 0.14, f"threshold {thr:.0%}", ha="left", va="center", fontsize=7.5, color=GREY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color="#C9D1D9")
    ax.tick_params(axis="x", length=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#4B5563")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- what-if / counterfactuals
ACTIONABLE_NOTE = ("Only answers a person could realistically change are tried: BMI, general health, "
                   "poor physical- and mental-health days, physical activity, fruit and vegetables. "
                   "Age, sex, income, education and past diagnoses are left as they are.")


def _candidates(x: dict):
    """Healthier values to try for each changeable answer: (feature, new value, description)."""
    out = []
    bmi = int(x["BMI"])
    for nb in sorted({bmi - 2, bmi - 5, 24}):
        if 18 <= nb < bmi:
            out.append(("BMI", nb, f"BMI {bmi} → {nb}"))
    if int(x["GenHlth"]) > 1:
        g = int(x["GenHlth"]) - 1
        out.append(("GenHlth", g, f"General health {xu.value_text('GenHlth', x['GenHlth'])} → "
                                  f"{xu.value_text('GenHlth', g)}"))
    for f, word in (("PhysHlth", "Poor physical-health days"), ("MentHlth", "Poor mental-health days")):
        if int(x[f]) > 0:
            out.append((f, 0, f"{word} {int(x[f])} → 0"))
    for f, text in (("PhysActivity", "Start physical activity"), ("Fruits", "Eat fruit daily"),
                    ("Veggies", "Eat vegetables daily")):
        if int(x[f]) == 0:
            out.append((f, 1, text))
    return out


def counterfactuals(model, x: dict, threshold: float, max_steps: int = 3):
    """Single changes ranked by how much they lower the estimate, plus a greedy path of up to
    `max_steps` changes that tries to get below the decision threshold. Inference only."""
    p0 = float(xu.positive_proba(model, pd.DataFrame([x], columns=xu.FEATURES))[0])
    cands = _candidates(x)
    singles = pd.DataFrame(columns=["change", "feature", "new_p", "delta_pts"])
    if cands:
        rows = []
        for f, v, _ in cands:
            r = dict(x)
            r[f] = v
            rows.append(r)
        ps = xu.positive_proba(model, pd.DataFrame(rows, columns=xu.FEATURES))
        singles = pd.DataFrame({"change": [c[2] for c in cands], "feature": [c[0] for c in cands],
                                "new_p": ps, "delta_pts": (ps - p0) * 100})
        singles = (singles.sort_values("new_p").groupby("feature", as_index=False).first()
                   .sort_values("new_p").reset_index(drop=True))
        singles = singles[singles.delta_pts < -0.05]
    path, cur, p_cur, used = [], dict(x), p0, set()
    for _ in range(max_steps):
        if p_cur < threshold:
            break
        cs = [c for c in _candidates(cur) if c[0] not in used]
        if not cs:
            break
        rows = []
        for f, v, _ in cs:
            r = dict(cur)
            r[f] = v
            rows.append(r)
        ps = xu.positive_proba(model, pd.DataFrame(rows, columns=xu.FEATURES))
        j = int(np.argmin(ps))
        if ps[j] >= p_cur - 0.0005:
            break
        f, v, desc = cs[j]
        cur[f] = v
        used.add(f)
        path.append({"step": len(path) + 1, "change": desc, "new_p": float(ps[j]),
                     "delta_pts": float((ps[j] - p_cur) * 100)})
        p_cur = float(ps[j])
    return p0, singles, pd.DataFrame(path), p_cur


# ----------------------------------------------------------------------------- live LIME stability
def lime_stability(model, lime_train, x: pd.DataFrame, seeds=range(5), num_samples=5000, top=5):
    rows, sets, fids = [], {}, {}
    for s in seeds:
        le = xu.build_lime_explainer(lime_train, seed=s)
        l = xu.lime_explain(le, model, x, num_samples=num_samples)
        sets[s] = xu.top_k(l["weights"], top)
        fids[s] = l["score"]
        for j, f in enumerate(xu.FEATURES):
            rows.append({"seed": s, "feature": xu.SHORT[f], "code": f, "weight": float(l["weights"][j])})
    long_df = pd.DataFrame(rows)
    seeds = list(seeds)
    jac = [len(set(sets[a]) & set(sets[b])) / len(set(sets[a]) | set(sets[b]))
           for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    top3_same = len({tuple(sets[s][:3]) for s in seeds}) == 1
    in_all = [f for f in sets[seeds[0]] if all(f in sets[s] for s in seeds)]
    table = pd.DataFrame({"Seed": seeds, "Fidelity R²": [round(fids[s], 3) for s in seeds],
                          "Top-5 answers": [", ".join(xu.SHORT[f] for f in sets[s]) for s in seeds]})
    summary = {"mean_jaccard": float(np.mean(jac)), "min_jaccard": float(np.min(jac)),
               "top3_same": top3_same, "in_all": in_all,
               "fid_min": float(min(fids.values())), "fid_max": float(max(fids.values()))}
    return long_df, table, summary


# ----------------------------------------------------------------------------- export
def result_csv(res, threshold, meta) -> bytes:
    s, l, a = res["shap"], res["lime"], res["agreement"]
    per = pd.DataFrame({
        "feature": xu.FEATURES,
        "question": [xu.QUESTION[f] for f in xu.FEATURES],
        "answer": [xu.value_text(f, res["x"][f]) for f in xu.FEATURES],
        "code": [res["x"][f] for f in xu.FEATURES],
        "shap_value": np.round(s["phi"], 6),
        "lime_weight": np.round(l["weights"], 6),
        "lime_rule": [l["rules"].get(f, "") for f in xu.FEATURES],
    })
    summary = pd.DataFrame([
        ("model", meta.get("model_name", "")),
        ("predicted_probability", round(res["proba"], 6)),
        ("decision_threshold", round(threshold, 6)),
        ("predicted_class", int(res["proba"] >= threshold)),
        ("shap_baseline", round(s["base"], 6)), ("shap_reconstruction", round(s["recon"], 6)),
        ("shap_abs_error", s["abs_error"]), ("output_scale", "probability"),
        ("lime_weighted_r2", round(l["score"], 6)), ("lime_surrogate_prediction", round(l["local_pred"], 6)),
        ("lime_blackbox_prediction", round(l["blackbox"], 6)),
        ("top3_lime", "|".join(a["top_lime"])), ("top3_shap", "|".join(a["top_shap"])),
        ("top3_agreement", round(a["topk_agreement"], 4)),
        ("directional_agreement", "" if a["directional_agreement"] is None else a["directional_agreement"]),
    ], columns=["item", "value"])
    buf = io.StringIO()
    buf.write("# Summary\n")
    summary.to_csv(buf, index=False)
    buf.write("\n# Per-answer explanation\n")
    per.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
