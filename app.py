"""
Streamlit app: explainable diabetes-risk prediction (Project 2, Machine Learning, IBA Karachi).

One page, covering Section 2 of the brief: one observation in (validated), prediction with class
probabilities, SHAP and LIME local explanations with diagnostics, LIME-SHAP agreement, and a
plain-language interpretation with limitations.

Inference only: the saved model and explainer artifacts (artifacts/) are loaded once; nothing calls fit().
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import app_shared as sh
import xai_utils as xu

st.set_page_config(page_title="Diabetes Risk Explainer", page_icon="🩺", layout="wide")
st.markdown(sh.CSS, unsafe_allow_html=True)

try:
    META, MODEL, SHAP_EXPLAINER, LIME_TRAIN, EXAMPLES = sh.load_artifacts()
except FileNotFoundError as e:
    st.error(f"Artifact missing: {e}. Run the Colab notebook and copy its artifacts/ folder next to app.py.")
    st.stop()

THRESHOLD = float(META["threshold"])
SEED = int(META.get("lime", {}).get("seed", 42))
N_SAMPLES = int(META.get("lime", {}).get("num_samples", 5000))
BASE_RATE = float(META.get("positive_rate_train", 0.139))
ss = st.session_state

# ----------------------------------------------------------------------------- state
for f in xu.FEATURES:
    ss.setdefault(f"w_{f}", sh.to_widget(f, sh.DEFAULTS[f]))


def _fill(values: dict, truth=None):
    for f in xu.FEATURES:
        ss[f"w_{f}"] = sh.to_widget(f, int(values[f]))
    ss.pop("result", None)
    if truth is None:
        ss.pop("example_truth", None)
    else:
        ss.example_truth = int(truth)


def _example(which):
    if which == "random":
        row = EXAMPLES.sample(1).iloc[0]
    elif which == "low":
        row = EXAMPLES.loc[EXAMPLES["_p"].idxmin()]
    else:
        row = EXAMPLES.loc[EXAMPLES["_p"].idxmax()]
    _fill(row, truth=row[xu.TARGET])


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Try an example")
    st.caption("Fill the form with a real person from the held-out test set, then press Predict.")
    st.button("🎲 Random person", on_click=_example, args=("random",))
    c1, c2 = st.columns(2)
    c1.button("Low risk", on_click=_example, args=("low",))
    c2.button("High risk", on_click=_example, args=("high",))
    st.button("↺ Reset answers", on_click=_fill, args=(sh.DEFAULTS,))
    if "example_truth" in ss:
        st.info(f"True label of the loaded person: **{xu.CLASS_NAMES[ss.example_truth]}**")
    st.divider()
    tm = META["test_metrics"]
    st.subheader("About the model")
    st.markdown(f"**{META['model_name']}**, chosen by 5-fold cross-validation  \n"
                f"Test ROC-AUC **{tm['roc_auc']:.3f}**  \n"
                f"Decision threshold **{THRESHOLD:.1%}** (recall {tm['recall']:.2f}, precision {tm['precision']:.2f})  \n"
                "Data: CDC BRFSS 2015 survey, 253,680 people")

# ----------------------------------------------------------------------------- header
sh.hero("🩺 Diabetes Risk Explainer",
        "Enter one person's answers to 21 health and lifestyle questions. See the estimated chance of "
        "prediabetes or diabetes, and why the model gave it.",
        tag="XGBoost · explained with SHAP and LIME · a course project, not a medical tool")

left, right = st.columns([1.25, 1], gap="large")

with left:
    sh.section(1, "Answers", "hover over ⓘ for the exact survey question")
    with st.form("answers", border=True):
        rows = [sh.GROUPS[:2], sh.GROUPS[2:]]
        for row in rows:
            gcols = st.columns(2, gap="medium")
            for gcol, (title, feats) in zip(gcols, row):
                with gcol:
                    st.markdown(f'<div class="grp">{title}</div>', unsafe_allow_html=True)
                    for f in feats:
                        sh.answer_widget(f, f"w_{f}")
        submitted = st.form_submit_button("Predict and explain", type="primary")

if submitted:
    raw = {f: sh.from_widget(f, ss[f"w_{f}"]) for f in xu.FEATURES}
    x, errors = xu.validate_input(raw)
    if errors:
        with left:
            st.error("Some answers need fixing:\n\n" + "\n".join(f"- {e}" for e in errors))
        ss.pop("result", None)
    else:
        with st.spinner("Working out the estimate and both explanations…"):
            ss.result = xu.explain_one(MODEL, SHAP_EXPLAINER, LIME_TRAIN, x, seed=SEED, num_samples=N_SAMPLES)
        lo99, hi99 = META.get("bmi_p01_p99", [None, None])
        ss.bmi_warning = (None if lo99 is None or lo99 <= x.BMI.iloc[0] <= hi99 else
                          f"BMI {x.BMI.iloc[0]} is outside the range of 98% of survey respondents "
                          f"({lo99:.0f}-{hi99:.0f}), so this estimate is less reliable.")

res = ss.get("result")

def _pct(p):
    return "under 0.1%" if p < 0.001 else (f"{p:.1%}" if p < 0.1 else f"{p:.0%}")


def _times(p):
    r = p / BASE_RATE
    return "less than 0.1×" if r < 0.1 else f"{r:.1f}×"


# ----------------------------------------------------------------------------- plain language
def plain_words(res):
    s, l, a = res["shap"], res["lime"], res["agreement"]
    p1 = res["proba"]
    x = res["x"]
    phi = np.asarray(s["phi"])
    ups = [i for i in np.argsort(-phi) if phi[i] > 0.0005][:3]
    downs = [i for i in np.argsort(phi) if phi[i] < -0.0005][:3]

    def _li(i):
        f = xu.FEATURES[i]
        cls = "up" if phi[i] > 0 else "down"
        return (f"<li>{xu.SHORT[f]}: <b>{xu.value_text(f, x[f])}</b> "
                f"<span class='{cls}'>{phi[i] * 100:+.1f} pts</span></li>")

    above = p1 >= THRESHOLD
    st.markdown(
        f'<div class="box"><h4>What the model says</h4>The model estimates a <b>{_pct(p1)}</b> chance that a person with '
        f'these answers has prediabetes or diabetes. The average person is at {s["base"]:.0%}. Because the estimate is '
        f'{"at or above" if above else "below"} the {THRESHOLD:.1%} threshold, the person is classified as '
        f'<b>{"likely" if above else "unlikely"}</b> to have it.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="box"><h4>What moved the estimate</h4>'
        + ('<div class="up">Raised it most</div><ul>' + "".join(_li(i) for i in ups) + "</ul>" if ups else "")
        + ('<div class="down" style="margin-top:6px">Lowered it most</div><ul>' + "".join(_li(i) for i in downs) + "</ul>"
           if downs else "")
        + "</div>", unsafe_allow_html=True)


def trust_section(res):
    s, l, a = res["shap"], res["lime"], res["agreement"]
    band, bcol = sh.fidelity_band(l["score"])
    n_sh = len(a["shared"])
    trust = [
        f"<li><b>SHAP</b> is exact: the contributions add up to the estimate (error {s['abs_error']:.0e}).</li>",
        f"<li><b>LIME</b> fit is {sh.chip(band, bcol)} (R² {l['score']:.2f})"
        + (", good enough to rely on." if l["score"] >= 0.7 else
           ", below the 0.7 level needed to trust it alone, so treat it as a cross-check.") + "</li>",
        f"<li>The two methods share <b>{n_sh} of 3</b> top answers"
        + ("" if a["directional_agreement"] is None else
           (" and agree on their direction." if a["directional_agreement"] == 1 else " but differ on direction."))
        + "</li>",
    ]
    lim = "".join(f"<li>{t}</li>" for t in xu.LIMITATIONS)
    exact = s["abs_error"] < 1e-6
    tiles = (f'<div class="tiles">'
             f'<div class="tile"><div class="k">SHAP error</div><div class="v">{s["abs_error"]:.0e}</div>'
             f'<div class="h">{"exact ✓" if exact else "gap"}</div></div>'
             f'<div class="tile"><div class="k">LIME fit R²</div><div class="v">{l["score"]:.2f}</div>'
             f'<div class="h">{sh.chip(band, bcol)}</div></div>'
             f'<div class="tile"><div class="k">Top-3 shared</div><div class="v">{n_sh}/3</div>'
             f'<div class="h">LIME vs SHAP</div></div></div>')
    verdict = ("Both methods can be relied on for this person." if l["score"] >= 0.7 and n_sh >= 2 else
               "Rely on SHAP for this person; use LIME only as a cross-check." if l["score"] < 0.7 else
               "Both fit well, but they rank the answers differently, so read SHAP first.")
    st.markdown(f'<div class="pair"><div class="box"><h4>How much to trust this</h4>{tiles}<ul>{"".join(trust)}</ul>'
                f'<div class="verdict">Overall: <b>{verdict}</b></div></div>'
                f'<div class="box"><h4>⚠️ Limitations of these explanations</h4><ul>{lim}</ul></div></div>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------- prediction
with right:
    sh.section(2, "Prediction")
    if res is None:
        with st.container(border=True):
            st.markdown("**No prediction yet.**  \nAnswer the questions on the left and press **Predict and explain**, "
                        "or load an example:")
            e1, e2, e3 = st.columns(3)
            e1.button("Random", on_click=_example, args=("random",), key="e1")
            e2.button("Low risk", on_click=_example, args=("low",), key="e2")
            e3.button("High risk", on_click=_example, args=("high",), key="e3")
    else:
        p1 = res["proba"]
        above = p1 >= THRESHOLD
        colour = sh.UP_DARK if above else sh.DOWN_DARK
        verdict = ("Predicted class 1: prediabetes or diabetes" if above else "Predicted class 0: no diabetes")
        st.markdown(f'<div class="risk-card" style="background:{colour}"><div class="label">{verdict}</div>'
                    f'<div class="big">{p1:.1%}</div><div class="sub">estimated chance of prediabetes or diabetes, '
                    f'{_times(p1)} the average respondent ({BASE_RATE:.0%}). Class 1 is predicted at '
                    f'{THRESHOLD:.1%} or above.</div></div>', unsafe_allow_html=True)
        st.markdown(sh.split_bar_html(p1), unsafe_allow_html=True)
        fig = sh.gauge_figure(p1, res["shap"]["base"], THRESHOLD)
        st.pyplot(fig)
        plt.close(fig)
        if ss.get("bmi_warning"):
            st.warning(ss.bmi_warning)
        if "example_truth" in ss:
            ok = ss.example_truth == int(above)
            st.caption(f"{'✅' if ok else '⚠️'} This test respondent's true label is "
                       f"**{xu.CLASS_NAMES[ss.example_truth].lower()}**, so the model is "
                       f"{'right' if ok else 'wrong'} here.")
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        sh.section(3, "In plain words")
        plain_words(res)

if res is None:
    st.stop()

s, l, a = res["shap"], res["lime"], res["agreement"]
p1 = res["proba"]

st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
trust_section(res)

# ----------------------------------------------------------------------------- explanations
st.divider()
sh.section(4, "Why? Local explanations", "both explain the same number: the predicted probability, on the 21 original answers")
st.markdown('<span class="up">Orange</span> pushes the estimate up, <span class="down">blue</span> pushes it down. '
            'Values are percentage points of probability.', unsafe_allow_html=True)
cs, cl = st.columns(2, gap="large")
with cs:
    st.markdown("#### SHAP")
    st.caption("Starts at the average person and adds each answer's contribution until it reaches this person.")
    fig = sh.shap_waterfall(res)
    st.pyplot(fig)
    plt.close(fig)
    exact = s["abs_error"] < 1e-6
    st.markdown(sh.cards_html([
        ("Baseline E[f(X)]", f"{s['base']:.4f}", "average prediction over the 200-person background"),
        ("Reconstructed output", f"{s['recon']:.4f}", "baseline + sum of all SHAP values"),
        ("Model output P(y=1)", f"{p1:.4f}", "the black-box prediction"),
        ("Absolute error", f"{s['abs_error']:.1e}", "exact ✓" if exact else "reconstruction gap"),
    ]) + '<div class="h" style="font-size:0.85rem;color:#9AA4AF">Output scale: <b>probability</b> '
         '(TreeSHAP, interventional, probability output).</div>', unsafe_allow_html=True)
with cl:
    st.markdown("#### LIME")
    st.caption("Fits a simple linear model to 5,000 small variations of this person and reads its weights.")
    fig = sh.lime_bars(res)
    st.pyplot(fig)
    plt.close(fig)
    band, bcol = sh.fidelity_band(l["score"])
    st.markdown(sh.cards_html([
        ("Weighted fidelity R²", f"{l['score']:.3f}", sh.chip(band, bcol)),
        ("Black-box prediction", f"{l['blackbox']:.4f}", "XGBoost at this observation"),
        ("Surrogate prediction", f"{l['local_pred']:.4f}", f"LIME's local model ({l['local_pred'] - l['blackbox']:+.4f})"),
        ("Samples · seed", f"{N_SAMPLES:,} · {SEED}", "perturbations used"),
    ]) + '<div class="h" style="font-size:0.85rem;color:#9AA4AF">Fidelity bands (course Ch. 19): above 0.9 excellent, '
         '0.7-0.9 good, 0.5-0.7 moderate, 0.5 or below poor. Below 0.7, use LIME only as a cross-check.</div>',
        unsafe_allow_html=True)

# ----------------------------------------------------------------------------- agreement
st.divider()
sh.section(5, "Do LIME and SHAP agree?", "features ranked by absolute importance")
ga, gb = st.columns([1, 1.6], gap="large")
with ga:
    n_sh = len(a["shared"])
    dir_txt = "n/a" if a["directional_agreement"] is None else f"{a['directional_agreement']:.2f}"
    level = "strong" if n_sh == 3 else ("partial" if n_sh == 2 else "weak")
    st.markdown(sh.cards_html([
        ("Top-3 agreement", f"{n_sh}/3 = {a['topk_agreement']:.2f}", f"{level} agreement"),
        ("Directional agreement", dir_txt, "share of shared answers pushing the same way"),
    ]), unsafe_allow_html=True)
    shared = ", ".join(xu.SHORT[f] for f in a["shared"]) or "none"
    st.markdown(f'<div class="box"><h4>Shared top-3 answers</h4>{shared}</div>', unsafe_allow_html=True)
    st.caption("Why they can differ: SHAP measures each answer against the average person, LIME measures the "
               "answer's own effect. A very common answer (96% had a cholesterol check) can rank high in LIME "
               "but near zero in SHAP.")
with gb:
    fig = sh.agreement_figure(res)
    st.pyplot(fig)
    plt.close(fig)

st.caption("Course project for Machine Learning, IBA Karachi. Not a medical tool. The model and explainers are "
           "loaded from saved artifacts; nothing is retrained when you use the app.")
