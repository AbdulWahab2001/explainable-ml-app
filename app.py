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
st.set_page_config(page_title="Diabetes risk: prediction + explanation", page_icon="🩺", layout="wide")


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

# ----------------------------------------------------------------------------- input widgets
DEFAULTS = {f: 0 for f in xu.BINARY}
DEFAULTS.update({"CholCheck": 1, "AnyHealthcare": 1, "Fruits": 1, "Veggies": 1, "PhysActivity": 1,
                 "BMI": 27, "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0, "Age": 8, "Education": 5, "Income": 6})
SELECT_FEATURES = ["GenHlth", "Age", "Education", "Income"]
NUMBER_FEATURES = ["BMI", "MentHlth", "PhysHlth"]


def to_widget(f, code):
    """Model code -> value stored in the widget."""
    if f in NUMBER_FEATURES:
        return int(code)
    return xu.CODE_LABELS[f][int(code)]


def from_widget(f, val):
    """Widget value -> model code."""
    if f in NUMBER_FEATURES:
        return val
    inv = {v: k for k, v in xu.CODE_LABELS[f].items()}
    return inv.get(val, val)


def set_inputs(row: dict):
    for f in xu.FEATURES:
        st.session_state[f"in_{f}"] = to_widget(f, row[f])


if "in_HighBP" not in st.session_state:
    set_inputs(DEFAULTS)

# ----------------------------------------------------------------------------- header
st.title("🩺 Diabetes risk: prediction with LIME and SHAP explanations")
st.caption(f"Model: **{META['model_name']}**, trained on the CDC Diabetes Health Indicators survey "
           f"(BRFSS 2015, UCI id 891). Test ROC-AUC {META['test_metrics']['roc_auc']:.3f}. "
           "Course project, not a medical tool.")

with st.sidebar:
    st.header("Try an example")
    if st.button("Load a random person from the test set"):
        ex = EXAMPLES.sample(1).iloc[0]
        set_inputs({f: int(ex[f]) for f in xu.FEATURES})
        st.session_state["example_truth"] = int(ex[xu.TARGET])
        st.session_state.pop("result", None)
    if st.button("Reset to defaults"):
        set_inputs(DEFAULTS)
        st.session_state.pop("example_truth", None)
        st.session_state.pop("result", None)
    if "example_truth" in st.session_state:
        st.info(f"True label of the loaded example: **{xu.CLASS_NAMES[st.session_state['example_truth']]}**")
    st.divider()
    st.markdown(f"**Decision threshold:** {THRESHOLD:.2f}  \n"
                "(chosen on cross-validation to maximise F1; the disease is rare, so it is below 0.5)")
    with st.expander("About the model"):
        tm = META["test_metrics"]
        st.markdown(f"- CV ROC-AUC: {META['cv_roc_auc']:.3f}\n- Test ROC-AUC: {tm['roc_auc']:.3f}, "
                    f"PR-AUC: {tm['pr_auc']:.3f}\n- Test recall {tm['recall']:.2f}, precision {tm['precision']:.2f}"
                    f" at threshold {THRESHOLD:.2f}\n- Trained: {META.get('trained_utc', '')}")

# ----------------------------------------------------------------------------- form
with st.form("input_form"):
    st.subheader("1. Enter one person's answers")
    groups = {
        "Health conditions": ["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk"],
        "Body and general health": ["BMI", "GenHlth", "MentHlth", "PhysHlth"],
        "Lifestyle": ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"],
        "Background and access to care": ["Sex", "Age", "Education", "Income", "AnyHealthcare", "NoDocbcCost"],
    }
    cols = st.columns(4)
    for col, (title, feats) in zip(cols, groups.items()):
        with col:
            st.markdown(f"**{title}**")
            for f in feats:
                key = f"in_{f}"
                if f in NUMBER_FEATURES:
                    lo, hi = xu.FEATURE_RANGES[f]
                    st.number_input(xu.QUESTION[f], min_value=lo, max_value=hi, step=1, key=key)
                elif f in SELECT_FEATURES:
                    st.selectbox(xu.QUESTION[f], list(xu.CODE_LABELS[f].values()), key=key)
                else:
                    st.radio(xu.QUESTION[f], list(xu.CODE_LABELS[f].values()), key=key, horizontal=True)
    submitted = st.form_submit_button("Predict and explain", type="primary")

if submitted:
    raw = {f: from_widget(f, st.session_state[f"in_{f}"]) for f in xu.FEATURES}
    x, errors = xu.validate_input(raw)
    if errors:
        st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.session_state.pop("result", None)
    else:
        lo99, hi99 = META.get("bmi_p01_p99", [None, None])
        if lo99 is not None and not (lo99 <= x.BMI.iloc[0] <= hi99):
            st.warning(f"BMI {x.BMI.iloc[0]} is outside the range of 98% of training respondents "
                       f"({lo99:.0f}-{hi99:.0f}); the prediction and explanations are less reliable.")
        with st.spinner("Computing prediction, SHAP and LIME…"):
            st.session_state["result"] = xu.explain_one(MODEL, SHAP_EXPLAINER, LIME_TRAIN, x,
                                                        seed=SEED, num_samples=N_SAMPLES)

# ----------------------------------------------------------------------------- results
res = st.session_state.get("result")
if res is None:
    st.info("Fill in the form (or load an example from the sidebar) and press **Predict and explain**.")
    st.stop()

p1 = res["proba"]
pred = int(p1 >= THRESHOLD)
st.subheader("2. Prediction")
c1, c2, c3 = st.columns(3)
c1.metric("P(no diabetes)", f"{1 - p1:.1%}")
c2.metric("P(prediabetes or diabetes)", f"{p1:.1%}")
c3.metric("Predicted class", xu.CLASS_NAMES[pred], help=f"Class 1 if P ≥ {THRESHOLD:.2f}")
st.progress(min(max(p1, 0.0), 1.0))

st.subheader("3. Why? Local explanations of this one prediction")
st.caption("Both methods explain the **same model output**: the predicted probability of prediabetes/diabetes "
           "(probability scale), using the 21 original answers. Red pushes the probability up, blue pushes it down; "
           "numbers are percentage points.")
left, right = st.columns(2)
with left:
    st.markdown("#### SHAP (TreeSHAP)")
    fig = xu.shap_waterfall_figure(res, max_display=10)
    st.pyplot(fig)
    plt.close(fig)
    s = res["shap"]
    st.table(pd.DataFrame({
        "Value": [f"{s['base']:.4f}", f"{s['recon']:.4f}", f"{p1:.4f}", f"{s['abs_error']:.2e}", "probability"],
    }, index=["Baseline E[f(X)] (expected value)", "Reconstructed output = baseline + Σ SHAP",
              "Model output P(y=1)", "Absolute reconstruction error", "Output scale"]))
with right:
    st.markdown("#### LIME (local linear surrogate)")
    fig = xu.lime_bar_figure(res, max_display=10)
    st.pyplot(fig)
    plt.close(fig)
    l = res["lime"]
    st.table(pd.DataFrame({
        "Value": [f"{l['score']:.4f}", f"{l['blackbox']:.4f}", f"{l['local_pred']:.4f}",
                  f"{abs(l['local_pred'] - l['blackbox']):.4f}", f"{N_SAMPLES} (seed {SEED})"],
    }, index=["Local weighted fidelity R²", "Black-box prediction P(y=1)", "Surrogate prediction at x",
              "|surrogate − black box|", "Perturbation samples"]))

st.subheader("4. Do LIME and SHAP agree?")
a = res["agreement"]
c1, c2, c3 = st.columns([1.3, 1.3, 1])
with c1:
    st.markdown("**Top-3 by |LIME weight|**")
    for i, f in enumerate(a["top_lime"], 1):
        w = l["weights"][xu.FEATURES.index(f)]
        st.markdown(f"{i}. {xu.SHORT[f]} ({w * 100:+.1f})")
with c2:
    st.markdown("**Top-3 by |SHAP value|**")
    for i, f in enumerate(a["top_shap"], 1):
        v = s["phi"][xu.FEATURES.index(f)]
        st.markdown(f"{i}. {xu.SHORT[f]} ({v * 100:+.1f})")
with c3:
    st.metric("Top-3 agreement", f"{a['topk_agreement']:.2f}", help="Shared features in both top-3 lists ÷ 3")
    if a["directional_agreement"] is None:
        st.metric("Directional agreement", "n/a", help="No feature is shared, so direction cannot be compared")
    else:
        st.metric("Directional agreement", f"{a['directional_agreement']:.2f}",
                  help="Share of the shared features where LIME and SHAP push in the same direction")
    st.caption("Shared: " + (", ".join(xu.SHORT[f] for f in a["shared"]) if a["shared"] else "none"))

st.subheader("5. In plain words")
st.markdown(xu.plain_language(res, THRESHOLD))
with st.expander("Limitations of these explanations", expanded=True):
    for t in xu.LIMITATIONS:
        st.markdown(f"- {t}")

with st.expander("All 21 features: values, LIME weights and SHAP values"):
    st.dataframe(pd.DataFrame({
        "answer": [xu.value_text(f, res["x"][f]) for f in xu.FEATURES],
        "LIME rule": [l["rules"].get(f, "") for f in xu.FEATURES],
        "LIME weight": np.round(l["weights"], 4),
        "SHAP value": np.round(s["phi"], 4),
    }, index=[xu.SHORT[f] for f in xu.FEATURES]))
