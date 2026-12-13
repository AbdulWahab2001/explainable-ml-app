"""Predict and explain page: step-by-step input, estimate, SHAP/LIME explanations, what-if explorer."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import app_shared as sh
import xai_utils as xu

META, MODEL, SHAP_EXPLAINER, LIME_TRAIN, EXAMPLES = sh.load_artifacts()
THRESHOLD = float(META["threshold"])
SEED = int(META.get("lime", {}).get("seed", 42))
N_SAMPLES = int(META.get("lime", {}).get("num_samples", 5000))
BASE_RATE = float(META.get("positive_rate_train", 0.139))
ss = st.session_state

# ----------------------------------------------------------------------------- state
if "ans" not in ss:
    ss.ans = dict(sh.DEFAULTS)
ss.setdefault("step", 0)
ss.setdefault("result_n", 0)


def _sync(f):
    ss.ans[f] = sh.from_widget(f, ss[f"w_{f}"])


def _load(values: dict, truth=None):
    ss.ans = {f: int(values[f]) for f in xu.FEATURES}
    ss.pop("result", None)
    ss.pop("stab", None)
    if truth is None:
        ss.pop("example_truth", None)
    else:
        ss.example_truth = int(truth)


def _load_example(which):
    if which == "random":
        row = EXAMPLES.sample(1).iloc[0]
    elif which == "low":
        row = EXAMPLES.loc[EXAMPLES["_p"].idxmin()]
    else:
        row = EXAMPLES.loc[EXAMPLES["_p"].idxmax()]
    _load(row, truth=row[xu.TARGET])


def _go(step):
    ss.step = max(0, min(len(sh.STEPS) - 1, step))


def _input(f):
    key = f"w_{f}"
    ss[key] = sh.to_widget(f, ss.ans[f])
    sh.answer_widget(f, key, on_change=_sync, args=(f,))


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Try an example")
    st.caption("Fill the form with a real person from the held-out test set.")
    st.button("🎲 Random person", on_click=_load_example, args=("random",))
    c1, c2 = st.columns(2)
    c1.button("Low risk", on_click=_load_example, args=("low",))
    c2.button("High risk", on_click=_load_example, args=("high",))
    st.button("↺ Clear answers", on_click=_load, args=(sh.DEFAULTS,))
    if "example_truth" in ss:
        st.info(f"True label of the loaded person: **{xu.CLASS_NAMES[ss.example_truth]}**")
    st.divider()
    tm = META["test_metrics"]
    st.markdown(f"**Model:** {META['model_name']}  \n"
                f"Test ROC-AUC **{tm['roc_auc']:.3f}**, recall {tm['recall']:.2f}, precision {tm['precision']:.2f}")
    st.page_link("views/insights.py", label="See how the model was evaluated", icon="📊")
    st.page_link("views/guide.py", label="How to read the results", icon="📖")

# ----------------------------------------------------------------------------- header
res = ss.get("result")
st.title("🩺 Diabetes Risk Explainer")
st.markdown("Answer 21 short health and lifestyle questions. The app estimates the chance of "
            "**prediabetes or diabetes** and shows **which answers drove that estimate**.")
with st.expander("New here? How it works in 30 seconds", expanded=res is None):
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown('<div class="hint"><b>1. Answer</b><br>Go through 4 short steps, or load an example '
                'from the sidebar.</div>', unsafe_allow_html=True)
    g2.markdown('<div class="hint"><b>2. Predict</b><br>Press <b>Predict and explain</b>. It takes a '
                'second or two.</div>', unsafe_allow_html=True)
    g3.markdown('<div class="hint"><b>3. Read why</b><br>Start with <b>In plain words</b>. '
                '<span class="legend-up">Orange</span> raises the estimate, '
                '<span class="legend-down">blue</span> lowers it.</div>', unsafe_allow_html=True)
    g4.markdown('<div class="hint"><b>4. Explore</b><br>Use <b>What if?</b> to see how changing '
                'answers would move the estimate.</div>', unsafe_allow_html=True)
    st.caption("A course project, not a medical tool. Only a blood test and a clinician can diagnose diabetes.")

left, right = st.columns([1.15, 1], gap="large")

# ----------------------------------------------------------------------------- input
with left:
    st.subheader("1. Answers")
    mode = st.radio("How would you like to answer?", ["Step by step", "All questions on one page"],
                    horizontal=True, key="mode", label_visibility="collapsed")
    with st.container(border=True):
        if mode == "Step by step":
            i = ss.step
            title, icon, feats = sh.STEPS[i]
            st.progress((i + 1) / len(sh.STEPS), text=f"Step {i + 1} of {len(sh.STEPS)}: {icon} {title}")
            cols = st.columns(2)
            for k, f in enumerate(feats):
                with cols[k % 2]:
                    _input(f)
            b1, b2, _ = st.columns([1, 1, 2])
            b1.button("← Back", on_click=_go, args=(i - 1,), disabled=i == 0)
            if i < len(sh.STEPS) - 1:
                b2.button("Next →", on_click=_go, args=(i + 1,))
            else:
                b2.markdown("✅ Last step")
        else:
            tabs = st.tabs([f"{icon} {title}" for title, icon, _ in sh.STEPS])
            for tab, (_, _, feats) in zip(tabs, sh.STEPS):
                with tab:
                    cols = st.columns(2)
                    for k, f in enumerate(feats):
                        with cols[k % 2]:
                            _input(f)
        st.caption("Your answers are kept when you move between steps. Hover over ⓘ for the exact survey question.")
    p1c, p2c = st.columns([2, 1])
    predict = p1c.button("Predict and explain", type="primary")
    p2c.button("Clear answers", on_click=_load, args=(sh.DEFAULTS,),
               key="clear_main")

if predict:
    x, errors = xu.validate_input(ss.ans)
    if errors:
        with left:
            st.error("Some answers need fixing:\n\n" + "\n".join(f"- {e}" for e in errors))
    else:
        with st.spinner("Working out the estimate and both explanations…"):
            ss.result = xu.explain_one(MODEL, SHAP_EXPLAINER, LIME_TRAIN, x, seed=SEED, num_samples=N_SAMPLES)
        ss.result_ans = dict(ss.ans)
        ss.result_n += 1
        ss.pop("stab", None)
        lo99, hi99 = META.get("bmi_p01_p99", [None, None])
        ss.bmi_warning = (None if lo99 is None or lo99 <= x.BMI.iloc[0] <= hi99 else
                          f"BMI {x.BMI.iloc[0]} is outside the range of 98% of survey respondents "
                          f"({lo99:.0f}-{hi99:.0f}), so this estimate is less reliable.")
        res = ss.result

# ----------------------------------------------------------------------------- estimate card
with right:
    st.subheader("2. Estimate")
    if res is None:
        with st.container(border=True):
            st.markdown("**No estimate yet.**  \nAnswer the questions on the left, or try an example:")
            e1, e2, e3 = st.columns(3)
            e1.button("Random", on_click=_load_example, args=("random",), key="e_rand")
            e2.button("Low risk", on_click=_load_example, args=("low",), key="e_low")
            e3.button("High risk", on_click=_load_example, args=("high",), key="e_high")
            st.caption("Then press **Predict and explain**.")
    else:
        if ss.get("result_ans") != ss.ans:
            st.warning("You've changed some answers since this estimate. Press **Predict and explain** to update it.")
        p1 = res["proba"]
        above = p1 >= THRESHOLD
        colour = sh.UP_DARK if above else sh.DOWN_DARK
        verdict = "Above the threshold: prediabetes or diabetes is likely" if above else \
                  "Below the threshold: prediabetes or diabetes is unlikely"
        st.markdown(
            f'<div class="risk-card" style="background:{colour}"><div class="label">{verdict}</div>'
            f'<div class="big">{p1:.1%}</div><div class="sub">estimated chance of prediabetes or diabetes · '
            f'{p1 / BASE_RATE:.1f}× the average respondent ({BASE_RATE:.0%})</div></div>',
            unsafe_allow_html=True)
        fig = sh.gauge_figure(p1, res["shap"]["base"], THRESHOLD)
        st.pyplot(fig)
        plt.close(fig)
        m1, m2, m3 = st.columns(3)
        m1.metric("P(no diabetes)", f"{1 - p1:.1%}")
        m2.metric("P(pre/diabetes)", f"{p1:.1%}")
        m3.metric("Predicted class", "1" if above else "0",
                  help=f"{xu.CLASS_NAMES[int(above)]}. Class 1 when P(pre/diabetes) ≥ {THRESHOLD:.1%}; the "
                       "threshold maximises F1 on cross-validation because the condition is rare.")
        if ss.get("bmi_warning"):
            st.warning(ss.bmi_warning)
        if "example_truth" in ss and ss.get("result_ans") == ss.ans:
            ok = ss.example_truth == int(above)
            st.caption(f"{'✅' if ok else '⚠️'} This person's true label is "
                       f"**{xu.CLASS_NAMES[ss.example_truth].lower()}**; the model is "
                       f"{'right' if ok else 'wrong'} here.")

if res is None:
    st.stop()

# ----------------------------------------------------------------------------- explanations
s, l, a = res["shap"], res["lime"], res["agreement"]
p1 = res["proba"]
st.divider()
st.subheader("3. Why this estimate?")
st.markdown('Both methods explain the same number, the predicted probability, using the 21 original answers. '
            '<span class="legend-up">Orange</span> pushes the estimate up, '
            '<span class="legend-down">blue</span> pushes it down. Values are percentage points.',
            unsafe_allow_html=True)
t_sum, t_what, t_shap, t_lime, t_agree, t_stab = st.tabs(
    ["💬 In plain words", "🔀 What if?", "📊 SHAP", "🔍 LIME", "🤝 Do they agree?", "🔁 Stability check"])

with t_sum:
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        st.markdown(xu.plain_language(res, THRESHOLD))
        st.download_button("⬇️ Download this result (CSV)", data=sh.result_csv(res, THRESHOLD, META),
                           file_name="diabetes_risk_explanation.csv", mime="text/csv")
    with c2:
        with st.container(border=True):
            st.markdown("**Biggest drivers (SHAP)**")
            for i in np.argsort(-np.abs(s["phi"]))[:5]:
                f, v = xu.FEATURES[i], s["phi"][i]
                colr = sh.UP if v > 0 else sh.DOWN
                st.markdown(f"{'▲' if v > 0 else '▼'} {xu.SHORT[f]}: **{xu.value_text(f, res['x'][f])}** "
                            f"<span style='color:{colr};font-weight:600'>({v * 100:+.1f})</span>",
                            unsafe_allow_html=True)
    with st.expander("⚠️ Limitations of these explanations", expanded=True):
        for t in xu.LIMITATIONS:
            st.markdown(f"- {t}")

with t_what:
    st.markdown("Change answers below and the estimate updates straight away. The model is only asked for a "
                "new prediction; nothing is retrained.")
    rid = ss.result_n
    if ss.get("wi_for") != rid:
        for f in xu.FEATURES:
            ss[f"wi_{f}"] = sh.to_widget(f, res["x"][f])
        ss["wi_extra"] = []
        ss.wi_for = rid
    ss.setdefault("wi_extra", [])

    def _reset_whatif():
        for f in xu.FEATURES:
            ss[f"wi_{f}"] = sh.to_widget(f, res["x"][f])
        ss["wi_extra"] = []

    w1, w2 = st.columns([1.1, 1], gap="large")
    with w1:
        top = [xu.FEATURES[i] for i in np.argsort(-np.abs(s["phi"]))[:6]]
        others = [f for f in xu.FEATURES if f not in top]
        st.markdown("**The 6 answers that matter most for this person**")
        wc = st.columns(2)
        for k, f in enumerate(top):
            with wc[k % 2]:
                ss.setdefault(f"wi_{f}", sh.to_widget(f, res["x"][f]))
                sh.answer_widget(f, f"wi_{f}")
        extra = st.multiselect("Change other answers too", others, key="wi_extra",
                               format_func=lambda f: xu.SHORT[f])
        if extra:
            ec = st.columns(2)
            for k, f in enumerate(extra):
                with ec[k % 2]:
                    ss.setdefault(f"wi_{f}", sh.to_widget(f, res["x"][f]))
                    sh.answer_widget(f, f"wi_{f}")
        st.button("↺ Undo all changes", on_click=_reset_whatif)
    with w2:
        x_new = {f: sh.from_widget(f, ss.get(f"wi_{f}", sh.to_widget(f, res["x"][f]))) for f in xu.FEATURES}
        p_new = float(xu.positive_proba(MODEL, pd.DataFrame([x_new], columns=xu.FEATURES))[0])
        changed = [f for f in xu.FEATURES if int(x_new[f]) != int(res["x"][f])]
        st.metric("Estimate with your changes", f"{p_new:.1%}", delta=f"{(p_new - p1) * 100:+.1f} points",
                  delta_color="inverse")
        df_c, spec_c = sh.compare_spec(p1, p_new, THRESHOLD)
        st.vega_lite_chart(df_c, spec_c, theme=None)
        if changed:
            st.caption("Changed: " + "; ".join(
                f"{xu.SHORT[f]} {xu.value_text(f, res['x'][f])} → {xu.value_text(f, x_new[f])}" for f in changed))
            side = "above" if p_new >= THRESHOLD else "below"
            st.caption(f"With these changes the person would be **{side}** the decision threshold ({THRESHOLD:.0%}).")
        else:
            st.caption("No answers changed yet.")

    st.markdown("#### Suggested changes (counterfactual explanations)")
    p0, singles, path, p_end = sh.counterfactuals(MODEL, {f: int(res["x"][f]) for f in xu.FEATURES}, THRESHOLD)
    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.markdown("**Single changes that lower the estimate most**")
        if len(singles):
            st.dataframe(pd.DataFrame({
                "Change": singles["change"],
                "New estimate": [f"{v:.1%}" for v in singles["new_p"]],
                "Effect (points)": [f"{v:+.1f}" for v in singles["delta_pts"]],
            }), hide_index=True)
        else:
            st.info("None of the realistic changes lowers this person's estimate.")
    with k2:
        if p0 < THRESHOLD:
            st.markdown("**Already below the threshold**")
            st.success(f"This person's estimate ({p0:.1%}) is already below the decision threshold "
                       f"({THRESHOLD:.0%}).")
        else:
            st.markdown(f"**Shortest path below the {THRESHOLD:.0%} threshold** (up to 3 changes)")
            if len(path):
                st.dataframe(pd.DataFrame({
                    "Step": path["step"], "Change": path["change"],
                    "Estimate after": [f"{v:.1%}" for v in path["new_p"]],
                    "Effect (points)": [f"{v:+.1f}" for v in path["delta_pts"]]}), hide_index=True)
                if p_end < THRESHOLD:
                    st.success(f"These {len(path)} change(s) take the estimate from {p0:.1%} to {p_end:.1%}, "
                               "below the threshold.")
                else:
                    st.warning(f"Even after {len(path)} change(s) the estimate is {p_end:.1%}, still above the "
                               "threshold. Most of this person's risk comes from answers that cannot change.")
            else:
                st.info("No realistic change lowers this estimate.")
    st.caption(sh.ACTIONABLE_NOTE + " These show how the model responds, not medical advice: the model learned "
               "associations in survey data, not causes.")

with t_shap:
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        df_s, spec_s = sh.shap_spec(res, max_display=10)
        st.vega_lite_chart(df_s, spec_s, theme=None)
        st.caption("Read from the top: the estimate starts at the average person and each answer moves it, "
                   "ending at this person's estimate. Hover a bar for details.")
    with c2:
        with st.container(border=True):
            st.markdown("**SHAP diagnostics**  \nOutput scale: **probability**")
            st.metric("Baseline E[f(X)]", f"{s['base']:.4f}",
                      help="The model's average prediction over a 200-person reference sample.")
            st.metric("Reconstructed output", f"{s['recon']:.4f}", help="Baseline + sum of all SHAP values.")
            st.metric("Model output P(y=1)", f"{p1:.4f}")
            st.metric("Absolute reconstruction error", f"{s['abs_error']:.1e}",
                      help="Should be essentially zero: SHAP values always add up to the prediction.")
        with st.popover("How to read SHAP"):
            st.markdown("SHAP shares out the difference between the **average estimate** and **this person's "
                        "estimate** among the 21 answers. A bar of +5 means that answer added 5 percentage points "
                        "compared with a typical person. The bars always add up exactly, which is why the "
                        "reconstruction error is about zero. An answer most people give (e.g. having had a "
                        "cholesterol check) gets a small SHAP value even if it matters to the model, because "
                        "it doesn't make this person different from the average.")

with t_lime:
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        df_l, spec_l = sh.lime_spec(res, max_display=10)
        st.vega_lite_chart(df_l, spec_l, theme=None)
        st.caption("Each bar is one rule LIME learned around this person, e.g. 'HighBP=Yes' or a BMI range. "
                   "Hover a bar to see the person's answer.")
    with c2:
        r2 = l["score"]
        word, col = ("good", sh.DOWN_DARK) if r2 >= 0.7 else (("moderate", "#8C6D1F") if r2 >= 0.4 else ("weak", sh.UP_DARK))
        with st.container(border=True):
            st.markdown(f"**LIME diagnostics**<span class='pill' style='background:{col}'>fit: {word}</span>",
                        unsafe_allow_html=True)
            st.metric("Local weighted fidelity R²", f"{r2:.3f}",
                      help="How well LIME's simple model matches the real model near this person (1 = perfect).")
            st.metric("Black-box prediction", f"{l['blackbox']:.4f}")
            st.metric("Surrogate prediction at x", f"{l['local_pred']:.4f}",
                      delta=f"{l['local_pred'] - l['blackbox']:+.4f} vs black box", delta_color="off")
            st.caption(f"{N_SAMPLES:,} perturbation samples · seed {SEED} · quartile discretiser")
        with st.popover("How to read LIME"):
            st.markdown("LIME makes thousands of slightly different versions of this person, asks the model "
                        "about each, and fits a simple straight-line model to the answers. Its weights say how "
                        "much having this answer (or this BMI range) changes the estimate. **R²** says how well "
                        "that simple model fits: below 0.5 means treat the chart as a rough guide only. LIME is "
                        "random, so numbers shift slightly between runs: see the **Stability check** tab.")

with t_agree:
    c1, c2, c3 = st.columns(3)
    c1.metric("Top-3 agreement", f"{a['topk_agreement']:.2f}",
              help="How many of the top-3 answers (by absolute size) the two methods share, divided by 3.")
    c2.metric("Directional agreement",
              "n/a" if a["directional_agreement"] is None else f"{a['directional_agreement']:.2f}",
              help="Among the shared answers, the share where both methods agree on up or down.")
    c3.metric("Shared answers", str(len(a["shared"])))
    rows = []
    for rank in range(3):
        fl, fs = a["top_lime"][rank], a["top_shap"][rank]
        rows.append({"Rank": rank + 1,
                     "LIME top-3": f"{'✅ ' if fl in a['shared'] else ''}{xu.SHORT[fl]} "
                                   f"({l['weights'][xu.FEATURES.index(fl)] * 100:+.1f})",
                     "SHAP top-3": f"{'✅ ' if fs in a['shared'] else ''}{xu.SHORT[fs]} "
                                   f"({s['phi'][xu.FEATURES.index(fs)] * 100:+.1f})"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("✅ = in both lists. Why they can differ: SHAP measures each answer against the average person, "
               "LIME measures the effect of the answer itself. So a very common answer (96% of people had a "
               "cholesterol check) can rank high in LIME but near zero in SHAP, and a rare one (heavy drinking) "
               "the other way round.")
    with st.expander("All 21 answers with both explanations"):
        st.dataframe(pd.DataFrame({
            "Answer": [xu.value_text(f, res["x"][f]) for f in xu.FEATURES],
            "LIME rule": [l["rules"].get(f, "") for f in xu.FEATURES],
            "LIME weight": np.round(l["weights"], 4),
            "SHAP value": np.round(s["phi"], 4),
        }, index=[xu.SHORT[f] for f in xu.FEATURES]))

with t_stab:
    st.markdown("LIME uses random sampling. This check re-runs it for this person with **five different random "
                "seeds** and shows how much the important answers move.")
    if st.button("Run the stability check (about 5 seconds)"):
        x_df = pd.DataFrame([res["x"]], columns=xu.FEATURES)
        with st.spinner("Running LIME five times…"):
            ss.stab = (ss.result_n,) + sh.lime_stability(MODEL, LIME_TRAIN, x_df, num_samples=N_SAMPLES)
    if ss.get("stab") and ss.stab[0] == ss.result_n:
        _, long_df, table, summ = ss.stab
        c1, c2, c3 = st.columns(3)
        c1.metric("Top 3 identical in all 5 runs", "Yes" if summ["top3_same"] else "No")
        c2.metric("Top-5 overlap (mean Jaccard)", f"{summ['mean_jaccard']:.2f}",
                  help="1.00 = the same five answers every time.")
        c3.metric("Fidelity R² range", f"{summ['fid_min']:.3f} – {summ['fid_max']:.3f}")
        order = (long_df.groupby("feature").weight.mean().abs().sort_values(ascending=False).index[:8].tolist())
        st.vega_lite_chart(long_df[long_df.feature.isin(order)], sh.stability_spec(long_df, order), theme=None)
        st.dataframe(table, hide_index=True)
        st.caption("Bars are the mean weight over the five runs; black dots are the individual runs and the "
                   "whiskers one standard deviation. Short whiskers mean a stable explanation.")
