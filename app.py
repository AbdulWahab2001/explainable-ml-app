"""
Streamlit entry point: explainable diabetes-risk prediction (Project 2, Machine Learning, IBA Karachi).

Inference only. Every page loads the saved model and explainer artifacts produced by the Colab
notebook (artifacts/) through app_shared.load_artifacts(); nothing calls fit().

Pages
  views/predict.py   Predict and explain (step-by-step input, estimate, SHAP, LIME, what-if, stability)
  views/insights.py  Model insights (model comparison, global SHAP, explanation evaluation, cases)
  views/guide.py     How to read the results (guide and glossary)
"""
import matplotlib
matplotlib.use("Agg")
import streamlit as st

import app_shared as sh

st.set_page_config(page_title="Diabetes Risk Explainer", page_icon="🩺", layout="wide")
st.markdown(sh.CSS, unsafe_allow_html=True)

try:
    sh.load_artifacts()
except FileNotFoundError as e:
    st.error(f"Artifact missing: {e}. Run the Colab notebook and copy its artifacts/ folder next to app.py.")
    st.stop()

pages = [
    st.Page("views/predict.py", title="Predict and explain", icon="🩺", default=True),
    st.Page("views/insights.py", title="Model insights", icon="📊"),
    st.Page("views/guide.py", title="How to read the results", icon="📖"),
]
st.navigation(pages).run()

st.divider()
st.caption("Course project for Machine Learning, IBA Karachi. Not a medical tool. The model and explainers are "
           "loaded from saved artifacts; nothing is retrained when you use the app.")
