"""Guide page: how to use the app and how to read each explanation, for non-technical users."""
import streamlit as st

import app_shared as sh

META = sh.load_artifacts()[0]
THR = float(META["threshold"])

st.title("📖 How to read the results")
st.markdown("A short guide for anyone, no machine-learning background needed. "
            "The app gives an **estimate**, then explains it in several ways.")

st.subheader("1. The estimate")
st.markdown(
    f"- The big number is the model's **estimated chance** that a person with these answers has prediabetes or "
    f"diabetes. It is learned from 253,680 people in a 2015 US health survey.\n"
    f"- The **average** person in the survey sits at about 14%.\n"
    f"- The **decision threshold** is {THR:.0%}. At or above it, the model says 'likely' (class 1). It is below "
    f"50% on purpose: the condition is rare, and a lower bar catches more real cases (59% of them on the test "
    f"set) at the cost of more false alarms.\n"
    f"- It is **not a diagnosis**. Only a blood test and a clinician can tell.")

st.subheader("2. In plain words")
st.markdown("Start here. It names the answers that raised and lowered the estimate most, in **percentage points**, "
            "and says whether the two explanation methods agree. "
            '<span class="legend-up">Orange</span> always means "raises the estimate", '
            '<span class="legend-down">blue</span> always means "lowers it".', unsafe_allow_html=True)

st.subheader("3. SHAP")
st.markdown(
    "- SHAP starts from the **average estimate** (the *baseline*) and shares the gap to this person's estimate "
    "among the 21 answers.\n"
    "- Read the chart from the top: each bar moves the running total, and the last bar ends exactly at this "
    "person's estimate.\n"
    "- **Reconstructed output** = baseline + all SHAP values. It always equals the model's output, so the "
    "**reconstruction error** is about zero. That is SHAP's guarantee.\n"
    "- Everything is on the **probability** scale, so +5 means 5 percentage points.\n"
    "- A very common answer gets a small SHAP value even if the model uses it, because it doesn't make the "
    "person different from average.")

st.subheader("4. LIME")
st.markdown(
    "- LIME makes thousands of slightly changed copies of the person, asks the model about each, and fits a "
    "simple straight-line model to the results.\n"
    "- Each bar is a **rule** such as 'HighBP=Yes' or a BMI range, with how much it changes the estimate.\n"
    "- **Fidelity R²** says how well that simple model matches the real one near this person: 1 is perfect, "
    "below 0.5 means use it as a rough guide only.\n"
    "- **Surrogate prediction** is LIME's own estimate; compare it with the **black-box prediction**.\n"
    "- LIME is random. The **Stability check** tab re-runs it with five seeds to show how much it moves.")

st.subheader("5. Do they agree?")
st.markdown(
    "- **Top-3 agreement:** how many of the three most important answers both methods share, divided by 3 "
    "(0, 0.33, 0.67 or 1).\n"
    "- **Directional agreement:** among the shared answers, how often both say the same direction (up or down).\n"
    "- They can disagree for good reasons: SHAP compares with the average person, LIME measures the answer's "
    "own effect. On 30 test respondents they shared 2 of 3 top answers on average and never disagreed on direction.")

st.subheader("6. What if?")
st.markdown(
    "- Change any answer and see the new estimate immediately. The saved model is only asked again; nothing "
    "is retrained.\n"
    "- **Suggested changes** (counterfactual explanations) list realistic changes that lower the estimate most, "
    "and the shortest path below the threshold.\n"
    "- These describe how the **model** reacts, not what would happen to a real person's health.")

st.subheader("Glossary")
st.table({
    "Term": ["Probability", "Threshold", "Baseline E[f(X)]", "SHAP value", "LIME weight", "Fidelity (R²)",
             "Surrogate", "Counterfactual", "ROC-AUC"],
    "Meaning": [
        "The model's estimated chance, from 0% to 100%.",
        f"The cut-off ({THR:.0%}) above which the model predicts class 1.",
        "The average estimate over a 200-person reference sample.",
        "How much one answer moved this person's estimate away from the average, in probability.",
        "How much having this answer (or range) changes the estimate in LIME's simple local model.",
        "How closely LIME's simple model matches the real model near this person (1 = exactly).",
        "LIME's simple straight-line stand-in for the real model.",
        "A small change to the answers that would change the model's estimate.",
        "How well the model ranks people with the condition above people without it (0.5 = chance, 1 = perfect).",
    ],
})

st.subheader("Limitations")
import xai_utils as xu
for t in xu.LIMITATIONS:
    st.markdown(f"- {t}")
