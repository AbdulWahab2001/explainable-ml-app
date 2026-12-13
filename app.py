"""
Streamlit app: explainable diabetes-risk prediction (Project 2, Machine Learning, IBA Karachi).

Inference only. The app loads the saved model and explainer artifacts produced by the Colab
notebook (artifacts/). It never calls fit() on the model.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import xai_utils as xu

ART = Path(__file__).resolve().parent / "artifacts"
st.set_page_config(page_title="Diabetes Risk Explainer", page_icon="🩺", layout="wide")

GREEN, RED, BLUE, GREY = "#1E8449", "#C0392B", "#2471A3", "#7F8C8D"

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.risk-card {border-radius: 14px; padding: 18px 22px; margin-bottom: 10px; color: #fff;}
.risk-card .big {font-size: 2.6rem; font-weight: 700; line-height: 1.1;}
.risk-card .label {font-size: 1.05rem; font-weight: 600; opacity: 0.95;}
.risk-card .sub {font-size: 0.9rem; opacity: 0.9; margin-top: 4px;}
.step {background: #F3F6F9; border-radius: 10px; padding: 10px 14px; font-size: 0.92rem;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
       font-weight: 600; margin-left: 6px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- artifacts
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
    if shap_explainer is None:   # rebuilding the explainer is not training: it only reads model + background
        shap_explainer = xu.build_shap_explainer(model, background)
    # predicted probabilities of the saved test examples (inference only), used by the example buttons
    examples["_p"] = xu.positive_proba(model, examples[xu.FEATURES])
    return meta, model, shap_explainer, lime_train, examples


try:
    META, MODEL, SHAP_EXPLAINER, LIME_TRAIN, EXAMPLES = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Artifact missing: {e}. Run the Colab notebook and copy its artifacts/ folder next to app.py.")
    st.stop()

THRESHOLD = float(META["threshold"])
LIME_CFG = META.get("lime", {})
SEED = int(LIME_CFG.get("seed", 42))
N_SAMPLES = int(LIME_CFG.get("num_samples", 5000))
BASE_RATE = float(META.get("positive_rate_train", 0.139))

# ----------------------------------------------------------------------------- input helpers
DEFAULTS = {f: 0 for f in xu.BINARY}
DEFAULTS.update({"CholCheck": 1, "AnyHealthcare": 1, "Fruits": 1, "Veggies": 1, "PhysActivity": 1,
                 "BMI": 27, "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0, "Age": 8, "Education": 5, "Income": 6})
SELECT_FEATURES = ["GenHlth", "Age", "Education", "Income"]
NUMBER_FEATURES = ["BMI", "MentHlth", "PhysHlth"]
GROUPS = {
    "🩺 Health conditions": ["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk"],
    "⚖️ Body and general health": ["BMI", "GenHlth", "MentHlth", "PhysHlth"],
    "🏃 Lifestyle": ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"],
    "👤 Background and care": ["Sex", "Age", "Education", "Income", "AnyHealthcare", "NoDocbcCost"],
}


def to_widget(f, code):
    return int(code) if f in NUMBER_FEATURES else xu.CODE_LABELS[f][int(code)]


def from_widget(f, val):
    if f in NUMBER_FEATURES:
        return val
    inv = {v: k for k, v in xu.CODE_LABELS[f].items()}
    return inv.get(val, val)


def set_inputs(row: dict, truth=None):
    for f in xu.FEATURES:
        st.session_state[f"in_{f}"] = to_widget(f, row[f])
    if truth is None:
        st.session_state.pop("example_truth", None)
    else:
        st.session_state["example_truth"] = int(truth)
    st.session_state.pop("result", None)


def load_example(row):
    set_inputs({f: int(row[f]) for f in xu.FEATURES}, truth=row[xu.TARGET])


if "in_HighBP" not in st.session_state:
    set_inputs(DEFAULTS)

# ----------------------------------------------------------------------------- charts
def risk_gauge(p, base, thr):
    fig, ax = plt.subplots(figsize=(6.4, 1.35))
    ax.axvspan(0, thr, color=GREEN, alpha=0.16, lw=0)
    ax.axvspan(thr, 1, color=RED, alpha=0.14, lw=0)
    ax.axvline(thr, color=GREY, ls="--", lw=1)
    ax.axvline(base, color=GREY, lw=1)
    ax.plot([p], [0.62], marker="v", ms=15, color="#1B2631", clip_on=False)
    ha = "left" if p < 0.1 else ("right" if p > 0.9 else "center")
    ax.text(p, 1.04, f"This person {p:.1%}" if p < 0.1 else f"This person {p:.0%}", ha=ha, va="bottom",
            fontsize=9.5, fontweight="bold", transform=ax.get_xaxis_transform())
    ax.text(base - 0.008, 0.14, f"average {base:.0%}", ha="right", va="center", fontsize=7.5, color=GREY)
    ax.text(thr + 0.008, 0.14, f"threshold {thr:.0%}", ha="left", va="center", fontsize=7.5, color=GREY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8)
    ax.tick_params(axis="x", length=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def fidelity_label(r2):
    if r2 >= 0.7:
        return "good", GREEN
    if r2 >= 0.4:
        return "moderate", "#B9770E"
    return "weak", RED


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Quick start")
    st.caption("Fill the form with a real respondent from the held-out test set.")
    if st.button("🎲 Random test person"):
        load_example(EXAMPLES.sample(1).iloc[0])
    c1, c2 = st.columns(2)
    if c1.button("🟢 Low risk"):
        load_example(EXAMPLES.loc[EXAMPLES["_p"].idxmin()])
    if c2.button("🔴 High risk"):
        load_example(EXAMPLES.loc[EXAMPLES["_p"].idxmax()])
    if st.button("↺ Reset to defaults"):
        set_inputs(DEFAULTS)
    if "example_truth" in st.session_state:
        st.info(f"True label of the loaded person: **{xu.CLASS_NAMES[st.session_state['example_truth']]}**")
    st.divider()
    st.subheader("About the model")
    tm = META["test_metrics"]
    st.markdown(
        f"**{META['model_name']}**, tuned with 5-fold cross-validation  \n"
        f"Test ROC-AUC **{tm['roc_auc']:.3f}** · PR-AUC **{tm['pr_auc']:.3f}**  \n"
        f"At threshold {THRESHOLD:.2f}: recall {tm['recall']:.2f}, precision {tm['precision']:.2f}  \n"
        f"Data: CDC BRFSS 2015 survey (UCI id 891), 253,680 respondents")
    st.caption("The decision threshold maximises F1 on cross-validation. The condition is rare "
               f"({BASE_RATE:.0%} of respondents), so the threshold sits well below 50%.")

# ----------------------------------------------------------------------------- header
st.title("🩺 Diabetes Risk Explainer")
st.markdown("Estimates the probability that a person has **prediabetes or diabetes** from 21 survey answers, "
            "and shows **why**, using two explanation methods (SHAP and LIME).")
s1, s2, s3 = st.columns(3)
s1.markdown('<div class="step"><b>1.</b> Enter one person\'s answers, or pick an example in the sidebar.</div>',
            unsafe_allow_html=True)
s2.markdown('<div class="step"><b>2.</b> Press <b>Predict and explain</b>.</div>', unsafe_allow_html=True)
s3.markdown('<div class="step"><b>3.</b> Read the estimate, then the explanation tabs below it.</div>',
            unsafe_allow_html=True)
st.write("")

left, right = st.columns([1.15, 1], gap="large")

# ----------------------------------------------------------------------------- form
with left:
    st.subheader("Answers")
    with st.form("input_form", border=True):
        tabs = st.tabs(list(GROUPS))
        for tab, feats in zip(tabs, GROUPS.values()):
            with tab:
                cols = st.columns(2)
                for i, f in enumerate(feats):
                    with cols[i % 2]:
                        key = f"in_{f}"
                        if f in NUMBER_FEATURES:
                            lo, hi = xu.FEATURE_RANGES[f]
                            st.number_input(xu.SHORT[f], min_value=lo, max_value=hi, step=1, key=key,
                                            help=xu.QUESTION[f])
                        elif f in SELECT_FEATURES:
                            st.selectbox(xu.SHORT[f], list(xu.CODE_LABELS[f].values()), key=key,
                                         help=xu.QUESTION[f])
                        else:
                            st.radio(xu.SHORT[f], list(xu.CODE_LABELS[f].values()), key=key,
                                     horizontal=True, help=xu.QUESTION[f])
        st.caption("All four tabs are submitted together. Hover over ⓘ to see the exact survey question.")
        submitted = st.form_submit_button("Predict and explain", type="primary")

if submitted:
    raw = {f: from_widget(f, st.session_state[f"in_{f}"]) for f in xu.FEATURES}
    x, errors = xu.validate_input(raw)
    if errors:
        with left:
            st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.session_state.pop("result", None)
    else:
        lo99, hi99 = META.get("bmi_p01_p99", [None, None])
        if lo99 is not None and not (lo99 <= x.BMI.iloc[0] <= hi99):
            st.session_state["bmi_warning"] = (f"BMI {x.BMI.iloc[0]} is outside the range of 98% of training "
                                               f"respondents ({lo99:.0f}-{hi99:.0f}); results are less reliable.")
        else:
            st.session_state.pop("bmi_warning", None)
        with st.spinner("Computing prediction, SHAP and LIME…"):
            st.session_state["result"] = xu.explain_one(MODEL, SHAP_EXPLAINER, LIME_TRAIN, x,
                                                        seed=SEED, num_samples=N_SAMPLES)

res = st.session_state.get("result")

# ----------------------------------------------------------------------------- result card
with right:
    st.subheader("Estimate")
    if res is None:
        with st.container(border=True):
            st.markdown("No estimate yet.  \nFill in the answers on the left (or load an example from the "
                        "sidebar) and press **Predict and explain**.")
            st.caption("Not a diagnosis. Only a blood test and a clinician can tell whether someone has diabetes.")
    else:
        p1 = res["proba"]
        above = p1 >= THRESHOLD
        colour = RED if above else GREEN
        verdict = "Prediabetes or diabetes likely" if above else "Prediabetes or diabetes unlikely"
        times = p1 / BASE_RATE if BASE_RATE else 0
        st.markdown(
            f'<div class="risk-card" style="background:{colour}">'
            f'<div class="label">{verdict}</div>'
            f'<div class="big">{p1:.1%}</div>'
            f'<div class="sub">estimated probability of prediabetes or diabetes · '
            f'{times:.1f}× the average respondent ({BASE_RATE:.0%}) · threshold {THRESHOLD:.0%}</div></div>',
            unsafe_allow_html=True)
        fig = risk_gauge(p1, res["shap"]["base"], THRESHOLD)
        st.pyplot(fig)
        plt.close(fig)
        m1, m2, m3 = st.columns(3)
        m1.metric("P(no diabetes)", f"{1 - p1:.1%}")
        m2.metric("P(pre/diabetes)", f"{p1:.1%}")
        m3.metric("Predicted class", "1" if above else "0", help=xu.CLASS_NAMES[int(above)])
        if "bmi_warning" in st.session_state:
            st.warning(st.session_state["bmi_warning"])
        if "example_truth" in st.session_state:
            truth = st.session_state["example_truth"]
            ok = truth == int(above)
            st.caption(f"{'✅' if ok else '⚠️'} This test respondent's true label is "
                       f"**{xu.CLASS_NAMES[truth].lower()}**; the model is {'right' if ok else 'wrong'} here.")

if res is None:
    st.stop()

# ----------------------------------------------------------------------------- explanations
st.divider()
st.subheader("Why this estimate?")
st.caption("Both methods explain the same number, the predicted probability, using the 21 original answers. "
           "Red bars push the estimate up, blue bars push it down. Values are percentage points.")
s, l, a = res["shap"], res["lime"], res["agreement"]
t_sum, t_shap, t_lime, t_agree, t_all = st.tabs(
    ["💬 In plain words", "📊 SHAP", "🔍 LIME", "🤝 Do they agree?", "📋 All answers"])

with t_sum:
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        st.markdown(xu.plain_language(res, THRESHOLD))
    with c2:
        with st.container(border=True):
            st.markdown("**Biggest drivers (SHAP)**")
            order = np.argsort(-np.abs(s["phi"]))[:5]
            for i in order:
                f = xu.FEATURES[i]
                v = s["phi"][i]
                arrow = "🔺" if v > 0 else "🔻"
                st.markdown(f"{arrow} {xu.SHORT[f]}: **{xu.value_text(f, res['x'][f])}** "
                            f"<span style='color:{RED if v > 0 else BLUE}'>({v * 100:+.1f})</span>",
                            unsafe_allow_html=True)
    with st.expander("⚠️ Limitations of these explanations", expanded=True):
        for t in xu.LIMITATIONS:
            st.markdown(f"- {t}")

with t_shap:
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        fig = xu.shap_waterfall_figure(res, max_display=10)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        with st.container(border=True):
            st.markdown("**SHAP diagnostics**  \nOutput scale: **probability**")
            st.metric("Baseline E[f(X)]", f"{s['base']:.4f}", help="Average prediction over the background sample")
            st.metric("Reconstructed output", f"{s['recon']:.4f}", help="Baseline + sum of all SHAP values")
            st.metric("Model output P(y=1)", f"{p1:.4f}")
            st.metric("Absolute reconstruction error", f"{s['abs_error']:.1e}")
        st.caption("SHAP splits the gap between the average estimate and this person's estimate across the "
                   "answers, so the bars always add up exactly.")

with t_lime:
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        fig = xu.lime_bar_figure(res, max_display=10)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        word, col = fidelity_label(l["score"])
        with st.container(border=True):
            st.markdown(f"**LIME diagnostics**<span class='pill' style='background:{col};color:#fff'>"
                        f"fit: {word}</span>", unsafe_allow_html=True)
            st.metric("Local weighted fidelity R²", f"{l['score']:.3f}")
            st.metric("Black-box prediction", f"{l['blackbox']:.4f}")
            st.metric("Surrogate prediction at x", f"{l['local_pred']:.4f}",
                      delta=f"{l['local_pred'] - l['blackbox']:+.4f} vs black box", delta_color="off")
            st.caption(f"{N_SAMPLES:,} perturbation samples · seed {SEED} · quartile discretiser")
        st.caption("LIME fits a simple linear model to random variations of this person's answers. "
                   "A low R² means that simple model does not describe the black box well here.")

with t_agree:
    c1, c2, c3 = st.columns(3)
    c1.metric("Top-3 agreement", f"{a['topk_agreement']:.2f}",
              help="Features in both top-3 lists ÷ 3 (ranked by absolute value)")
    c2.metric("Directional agreement",
              "n/a" if a["directional_agreement"] is None else f"{a['directional_agreement']:.2f}",
              help="Share of shared features where LIME and SHAP push in the same direction")
    c3.metric("Shared features", str(len(a["shared"])))
    rows = []
    for rank in range(3):
        fl, fs = a["top_lime"][rank], a["top_shap"][rank]
        rows.append({"Rank": rank + 1,
                     "LIME top-3": f"{'✅ ' if fl in a['shared'] else ''}{xu.SHORT[fl]} "
                                   f"({l['weights'][xu.FEATURES.index(fl)] * 100:+.1f})",
                     "SHAP top-3": f"{'✅ ' if fs in a['shared'] else ''}{xu.SHORT[fs]} "
                                   f"({s['phi'][xu.FEATURES.index(fs)] * 100:+.1f})"})
    st.dataframe(pd.DataFrame(rows).set_index("Rank"))
    st.caption("✅ = in both lists. A common answer (e.g. having had a cholesterol check, true for 96% of "
               "respondents) can rank high in LIME but near zero in SHAP, because SHAP measures each answer "
               "against the average person while LIME measures the effect of the answer itself.")

with t_all:
    st.dataframe(pd.DataFrame({
        "Answer": [xu.value_text(f, res["x"][f]) for f in xu.FEATURES],
        "LIME rule": [l["rules"].get(f, "") for f in xu.FEATURES],
        "LIME weight": np.round(l["weights"], 4),
        "SHAP value": np.round(s["phi"], 4),
    }, index=[xu.SHORT[f] for f in xu.FEATURES]))

st.divider()
st.caption("Course project for Machine Learning, IBA Karachi. Not a medical tool. "
           "Model and explainers are loaded from saved artifacts; nothing is retrained when you press the button.")
