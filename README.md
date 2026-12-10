# Explainable diabetes-risk prediction (LIME + SHAP)

Machine Learning, IBA Karachi, Project 2: *Building and Deploying an Explainable ML Application*.

**Live app:** `<add Streamlit URL>` · **Team:** Abdul Wahab Abbasi (36198), `<add members>`

The app takes one person's answers to 21 health and lifestyle questions from the CDC BRFSS 2015 survey. It predicts the probability of **prediabetes or diabetes** and explains that prediction with **SHAP** (TreeSHAP) and **LIME**. It also reports diagnostics for both methods and how much they agree.

## Repository layout

```
app.py                     Streamlit app (inference only, never retrains)
xai_utils.py               Shared code: schema, validation, LIME/SHAP wrappers, agreement, plain-language text, charts
notebooks/Project2_ExplainableML.ipynb   Colab notebook: EDA, tuning, evaluation, explanation study, artifacts
artifacts/                 Created by the notebook, loaded by the app
  model.joblib             Deployed tree-ensemble model
  shap_explainer.joblib    Pickled TreeExplainer (the app rebuilds it from model + background if unpickling fails)
  shap_background.csv      200 training rows used as the SHAP background
  lime_train_sample.csv    10,000 training rows used by LIME for feature statistics
  model_meta.json          Model name, threshold, metrics, LIME/SHAP settings, data checksum
  example_rows.csv         200 test rows for the "load example" button
  baseline_logreg.joblib   Interpretable baseline (for reference)
experiments/               Experiment records written by the notebook
  cv_results_<model>.csv   Every hyper-parameter candidate with its CV scores
  cv_summary.csv, test_metrics.csv, tradeoff.json
  xai_eval.csv, xai_eval_weights.csv, xai_summary_50.csv, xai_summary_first30.csv
  case*.csv / cases.json, seed_stability.csv, seed_stability_summary.json
  run_info.json            Python and package versions, seeds, data source and MD5, runtime
  figures/                 All plots used in the report
requirements.txt           Exact package versions from the training run
```

## Reproduce the model and artifacts

1. Open `notebooks/Project2_ExplainableML.ipynb` in Google Colab and choose **Runtime → Run all** (CPU is enough, about 45–75 min).
2. The data downloads automatically from the UCI repository (`ucimlrepo`, id 891). If that fails, the notebook asks you to upload `diabetes_binary_health_indicators_BRFSS2015.csv` from Kaggle, which is the same data.
3. At the end, `project2_outputs.zip` downloads. Unzip it into the repository root. It adds or overwrites `artifacts/`, `experiments/`, `requirements.txt` and `xai_utils.py`.

All randomness uses seed 42, so a re-run reproduces the same split, search, model and explanations, up to small differences between library versions.

## Run the app locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub, including `artifacts/` (the files are small).
2. Go to <https://share.streamlit.io>, choose **Create app**, then deploy from an existing GitHub repo.
3. Pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose the **same Python version** the notebook printed in Section 12. This keeps the pickled model compatible.
5. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes.

## Method summary

* **Split:** stratified 80/20 train/test, done once before any modelling. The search uses 5-fold stratified CV on a stratified 60,000-row subsample of the training set; the chosen settings are then refit on the full training set.
* **Models:** Logistic Regression is the interpretable baseline. Random Forest, XGBoost, LightGBM and an MLP are the black boxes. The deployed model is the tree ensemble with the best CV ROC-AUC whose SHAP values reconstruct its output.
* **Decision threshold:** chosen to maximise F1 on out-of-fold CV predictions, not on the test set.
* **SHAP:** `TreeExplainer(model, data=background, feature_perturbation="interventional", model_output="probability")`. Baseline plus the sum of SHAP values equals the predicted probability.
* **LIME:** `LimeTabularExplainer` on the original features. Binary answers are categorical; BMI, the health-day counts and the ordinal scales use quartile discretisation. Defaults are 5,000 samples, kernel width 0.75·√21 and seed 42. Fidelity is LIME's weighted R² (`exp.score`).
* **Agreement:** top-3 agreement is |top-3 LIME ∩ top-3 SHAP| / 3. Directional agreement is the share of shared features with the same sign.

## AI tools

`<declare AI tools used>`
