"""Model insights page: how the model was chosen and how trustworthy its explanations are (from saved records)."""
from pathlib import Path

import pandas as pd
import streamlit as st

import app_shared as sh
import xai_utils as xu

META, MODEL, _, _, _ = sh.load_artifacts()
E = sh.load_experiments()
FIG = sh.EXP / "figures"

sh.hero("📊 Model insights", "How the model was chosen and how far its explanations can be trusted.")
st.markdown("Every number on this page "
            "comes from the saved records of our Colab run (the `experiments/` folder); nothing is recomputed.")

# ----------------------------------------------------------------------------- headline
tm = META["test_metrics"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test ROC-AUC", f"{tm['roc_auc']:.3f}", help="Held-out test set, 50,736 respondents")
c2.metric("Test PR-AUC", f"{tm['pr_auc']:.3f}", help="Average precision; 0.139 would be random guessing")
c3.metric("Recall at threshold", f"{tm['recall']:.2f}", help=f"Threshold {META['threshold']:.3f}")
c4.metric("Precision at threshold", f"{tm['precision']:.2f}")

# ----------------------------------------------------------------------------- model comparison
st.subheader("Which model, and is the black box worth it?")
tmet = E.get("test_metrics")
if tmet is not None:
    d = tmet.reset_index().rename(columns={"index": "model"})
    if "model" not in d.columns:
        d = d.rename(columns={d.columns[0]: "model"})
    d["kind"] = ["Deployed" if m == META["model_name"] else ("Interpretable baseline" if m == "LogisticRegression"
                 else "Other black box") for m in d["model"]]
    d["auc_txt"] = d["roc_auc"].map(lambda v: f"{v:.4f}")
    lo, hi = float(d.roc_auc.min()) - 0.004, float(d.roc_auc.max()) + 0.003
    spec = {
        "height": 190, "width": "container",
        "layer": [
            {"mark": {"type": "rule", "color": "#D0D5DA"},
             "encoding": {"y": {"field": "model", "type": "nominal", "sort": "-x", "axis": {"title": None}},
                          "x": {"datum": lo}, "x2": {"field": "roc_auc"}}},
            {"mark": {"type": "point", "filled": True, "size": 160},
             "encoding": {"y": {"field": "model", "type": "nominal", "sort": "-x"},
                          "x": {"field": "roc_auc", "type": "quantitative", "title": "Test ROC-AUC",
                                "scale": {"domain": [lo, hi], "zero": False}},
                          "color": {"field": "kind", "type": "nominal", "title": None,
                                    "scale": {"domain": ["Deployed", "Other black box", "Interpretable baseline"],
                                              "range": [sh.DOWN, sh.GREY, sh.UP]},
                                    "legend": {"orient": "bottom"}},
                          "tooltip": [{"field": "model"}, {"field": "auc_txt", "title": "ROC-AUC"},
                                      {"field": "pr_auc", "title": "PR-AUC", "format": ".3f"},
                                      {"field": "f1", "title": "F1", "format": ".3f"}]}},
            {"mark": {"type": "text", "align": "left", "dx": 9, "fontSize": 11, "color": sh.INK},
             "encoding": {"y": {"field": "model", "type": "nominal", "sort": "-x"},
                          "x": {"field": "roc_auc", "type": "quantitative"}, "text": {"field": "auc_txt"}}},
        ],
        "config": sh.VL_CONFIG,
    }
    st.vega_lite_chart(d, spec, theme=None)
    st.caption("The axis is zoomed in: all five models lie within 0.007 AUC of each other.")
    with st.expander("All test metrics"):
        show = tmet[["roc_auc", "pr_auc", "brier", "threshold", "precision", "recall", "specificity", "f1"]]
        st.dataframe(show.astype(float).round(3))
tr = E.get("tradeoff")
if tr:
    st.info(f"**Accuracy vs interpretability.** {tr['deployed_model']} beats logistic regression by "
            f"{tr['test_auc_gain']:.4f} test AUC (95% bootstrap CI {tr['gain_95ci'][0]:.4f} to "
            f"{tr['gain_95ci'][1]:.4f}). The gain is real but small, so on accuracy alone it does not clearly "
            "justify giving up logistic regression's built-in odds ratios. This app shows what post-hoc "
            "explanations add, and how far they can be trusted.")

# ----------------------------------------------------------------------------- global importance
st.subheader("What the model relies on overall")
g = E.get("global_shap")
if g is not None:
    g = g.copy()
    g.columns = ["feature", "mean_abs_shap"]
    g["label"] = g["feature"].map(lambda f: xu.SHORT.get(f, f))
    g["pts"] = g["mean_abs_shap"] * 100
    g = g.head(12)
    spec = {
        "height": 26 * len(g) + 20, "width": "container",
        "mark": {"type": "bar", "color": sh.DOWN, "cornerRadius": 2, "height": {"band": 0.65}},
        "encoding": {"y": {"field": "label", "type": "nominal", "sort": "-x", "axis": {"title": None, "labelLimit": 260}},
                     "x": {"field": "pts", "type": "quantitative",
                           "title": "Average size of SHAP value (percentage points)"},
                     "tooltip": [{"field": "label", "title": "Answer"},
                                 {"field": "pts", "title": "Mean |SHAP| (points)", "format": ".2f"}]},
        "config": sh.VL_CONFIG,
    }
    st.vega_lite_chart(g, spec, theme=None)
    st.caption("Mean absolute SHAP value over 500 test respondents. General health, BMI, high blood pressure, "
               "age and high cholesterol move the estimate most.")

# ----------------------------------------------------------------------------- explanation evaluation
st.subheader("How trustworthy are the explanations? (30 random test respondents)")
x30 = E.get("xai30")
if x30 is not None and len(x30):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LIME fidelity R² (mean)", f"{x30.lime_fidelity_r2.mean():.3f}",
              help=f"Median {x30.lime_fidelity_r2.median():.3f}; {(x30.lime_fidelity_r2 < 0.5).sum()} of "
                   f"{len(x30)} below 0.5")
    c2.metric("SHAP reconstruction error (max)", f"{x30.shap_abs_error.max():.1e}")
    c3.metric("Top-3 agreement (mean)", f"{x30.top3_agreement.mean():.2f}")
    c4.metric("Directional agreement", f"{x30.directional_agreement.mean():.2f}")
    left, right = st.columns(2, gap="large")
    with left:
        spec = {
            "height": 220, "width": "container",
            "mark": {"type": "bar", "color": sh.GREY, "cornerRadius": 2},
            "encoding": {"x": {"field": "lime_fidelity_r2", "type": "quantitative", "bin": {"step": 0.05},
                               "title": "LIME weighted R²"},
                         "y": {"aggregate": "count", "type": "quantitative", "title": "Respondents"},
                         "tooltip": [{"aggregate": "count", "type": "quantitative", "title": "Respondents"}]},
            "config": sh.VL_CONFIG,
        }
        st.vega_lite_chart(x30, spec, theme=None)
        st.caption("LIME's local fit is usually moderate: most explanations have R² between 0.3 and 0.6.")
    with right:
        rows = []
        for col, meth in (("top3_lime", "LIME"), ("top3_shap", "SHAP")):
            for f, n in pd.Series("|".join(x30[col]).split("|")).value_counts().items():
                rows.append({"feature": xu.SHORT.get(f, f), "method": meth, "n": int(n)})
        fr = pd.DataFrame(rows)
        spec = {
            "height": 240, "width": "container",
            "mark": {"type": "bar", "cornerRadius": 2},
            "encoding": {"y": {"field": "feature", "type": "nominal", "sort": "-x", "axis": {"title": None, "labelLimit": 220}},
                         "x": {"field": "n", "type": "quantitative", "title": "Times in the top 3 (of 30)"},
                         "yOffset": {"field": "method"},
                         "color": {"field": "method", "type": "nominal", "title": None,
                                   "scale": {"domain": ["LIME", "SHAP"], "range": [sh.UP, sh.DOWN]},
                                   "legend": {"orient": "bottom"}},
                         "tooltip": [{"field": "feature"}, {"field": "method"}, {"field": "n", "title": "Times"}]},
            "config": sh.VL_CONFIG,
        }
        st.vega_lite_chart(fr, spec, theme=None)
        st.caption("'Cholesterol check in last 5 years' is in LIME's top 3 for every respondent but in SHAP's "
                   "only once: 96% of people answer Yes, so SHAP sees nothing unusual about it while LIME "
                   "measures its full effect.")

# ----------------------------------------------------------------------------- cases
st.subheader("Three representative cases")
cases = E.get("cases") or {}
texts = {
    "case1_high_fidelity_strong_agreement": ("Strongest agreement",
        "Both methods pick the same top 3 (excellent general health, no cholesterol check, no high blood pressure), "
        "all lowering the risk. Fidelity is only moderate, and the surrogate even predicts a negative probability, "
        "because the model's output is flat near 0%."),
    "case2_low_fidelity": ("Lowest LIME fidelity",
        "Mixed signals (good health, high cholesterol, age 60-64, male raise the risk; no high blood pressure and "
        "high income lower it). The model's effects interact on the probability scale, so one straight-line "
        "surrogate fits poorly (R² 0.27)."),
    "case3_disagreement": ("Biggest disagreement",
        "A missed positive. SHAP's top answer is heavy drinking (rare, so SHAP credits it fully); LIME's is having "
        "had a cholesterol check (common, so SHAP ignores it). The model links heavy drinking with lower risk, an "
        "association in survey data, not a protective effect."),
}
for key, (title, text) in texts.items():
    c = cases.get(key, {})
    head = (f"{title}: test row {c.get('row_id', '?')}, predicted {float(c.get('p_model', 0)):.1%}, "
            f"LIME R² {float(c.get('lime_fidelity_r2', 0)):.2f}, top-3 agreement {float(c.get('top3_agreement', 0)):.2f}")
    with st.expander(head):
        st.markdown(text)
        img = FIG / f"{key}.png"
        if img.exists():
            st.image(str(img), caption="SHAP waterfall (left) and LIME weights (right) from the notebook")

stab = E.get("stability")
if stab:
    st.subheader("LIME seed stability (notebook run)")
    st.markdown(f"One respondent explained with five LIME seeds: the top 3 answers were "
                f"{'identical' if stab['top3_identical_across_seeds'] else 'not identical'} across seeds, top-5 "
                f"overlap (Jaccard) averaged {stab['mean_pairwise_jaccard_top5']:.2f}, and fidelity varied by only "
                f"{stab['fidelity_std']:.3f} (SD). You can run the same check for any person in the **Stability "
                "check** tab of the main page.")

ri = E.get("run_info")
with st.expander("Data and training details"):
    st.markdown(
        "- **Data:** CDC Diabetes Health Indicators (BRFSS 2015), UCI repository id 891: 253,680 respondents, "
        "21 answers, 13.9% with prediabetes or diabetes.\n"
        "- **Split:** stratified 80/20 train/test; tuning by 5-fold stratified CV on 60,000 training rows; "
        "every scaler/encoder fitted inside the CV folds.\n"
        "- **Models compared:** logistic regression (baseline), random forest, XGBoost, LightGBM, MLP.\n"
        f"- **Deployed:** {META['model_name']} with threshold {META['threshold']:.3f} chosen on out-of-fold "
        "predictions.\n"
        "- **Explanations:** TreeSHAP (interventional, 200-row background, probability scale) and LIME "
        "(5,000 samples, quartile discretiser, seed 42).")
    if ri:
        st.caption(f"Python {ri.get('python')}, " + ", ".join(f"{k} {v}" for k, v in ri.get("packages", {}).items()))
    st.markdown("Code, notebook and all records: "
                "[github.com/AbdulWahab2001/explainable-ml-app](https://github.com/AbdulWahab2001/explainable-ml-app)")
