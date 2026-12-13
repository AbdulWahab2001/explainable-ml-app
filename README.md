# Explainable diabetes-risk prediction (LIME + SHAP)

Machine Learning, IBA Karachi, Project 2: *Building and Deploying an Explainable ML Application*.

**Live app:** <https://diabetes-xai-iba.streamlit.app/> · **Team:** Abdul Wahab Abbasi (36198), Muneeb (36199), Daniyal (36195)

The app takes one person's answers to 21 health and lifestyle questions from the CDC BRFSS 2015 survey. It predicts the probability of **prediabetes or diabetes** and explains that prediction with **SHAP** (TreeSHAP) and **LIME**. It also reports diagnostics for both methods and how much they agree.

## Results at a glance

| | Value |
|---|---|
| Data | CDC Diabetes Health Indicators (UCI id 891): 253,680 respondents, 21 features, 13.9% positive |
| Deployed model | XGBoost, test ROC-AUC **0.828** (logistic regression baseline: 0.821) |
| Decision threshold | 0.245 (maximises F1 on out-of-fold CV predictions) |
| SHAP reconstruction error (30 test rows) | mean 6.5 × 10⁻⁸ (exact up to floating-point error) |
| LIME weighted R² (30 test rows) | mean 0.445, median 0.447 |
| Top-3 agreement (30 test rows) | mean 0.60; directional agreement 1.00 |

## Using the app

The app is one page with five numbered sections:

1. **Answers.** Enter one person's answers to the 21 questions, grouped into health conditions, body and general health, lifestyle, and background and care. Hover over ⓘ to see the exact survey question. To try a real held-out test respondent, use the sidebar's **Random**, **Low risk** or **High risk** buttons. Then press **Predict and explain**. Answers are validated first: missing or out-of-range values are rejected with a message.
2. **Prediction.** Shows the predicted class, both class probabilities, and a gauge against the average respondent and the decision threshold.
3. **In plain words.** Appears right under the prediction and says what the model estimates and which answers moved the estimate. A full-width row below shows how much to trust the result (SHAP error, LIME fit and agreement, plus an overall verdict) beside the limitations of these explanations.
4. **Why? Local explanations.** Shows a SHAP waterfall and a LIME chart for the same output (probability), with diagnostics:
   - SHAP: the baseline E[f(X)], reconstructed output, model output and absolute reconstruction error.
   - LIME: the weighted fidelity R² (with the course's quality band) and the black-box and surrogate predictions.
5. **Do LIME and SHAP agree?** Shows top-3 agreement, directional agreement, and a chart comparing the two rankings.

Orange always means "raises the estimate" and blue "lowers it" (a colour-blind-safe palette). The app only loads saved artifacts and queries the model; nothing is retrained.

## Repository layout

```
app.py                     Streamlit app: one page, inference only (never retrains)
app_shared.py              App helpers: cached artifact loading, input widgets, charts, result cards
xai_utils.py               Shared with the notebook: schema, validation, LIME/SHAP wrappers, agreement, plain-language text
.streamlit/config.toml     App theme
notebooks/Project2_ExplainableML.ipynb   Colab notebook: EDA, tuning, evaluation, explanation study, artifacts
artifacts/                 Created by the notebook, loaded by the app
  model.joblib             Deployed XGBoost model
  shap_explainer.joblib    Pickled TreeExplainer (the app rebuilds it from model + background if unpickling fails)
  shap_background.csv      200 training rows used as the SHAP background
  lime_train_sample.csv    10,000 training rows used by LIME for feature statistics
  model_meta.json          Model name, threshold, metrics, LIME/SHAP settings, data checksum
  example_rows.csv         200 test rows for the example buttons
  baseline_logreg.joblib   Interpretable baseline (for reference)
experiments/               Experiment records written by the notebook
  cv_results_<model>.csv   Every hyper-parameter candidate with its CV scores
  cv_summary.csv, test_metrics.csv, tradeoff.json, lr_odds_ratios.csv
  xai_eval_30.csv          Explanation evaluation on the 30 random test rows (the brief's evaluation set)
  xai_summary_first30.csv  Summary statistics for those 30 rows
  xai_eval.csv, xai_summary_50.csv   The same draw extended to 50 rows (robustness check)
  xai_eval_weights.csv     Every LIME weight and SHAP value for each evaluated row
  case*.csv / cases.json   The three representative cases
  seed_stability.csv, seed_stability_summary.json   LIME with seeds 0-4 on one row
  run_info.json            Python and package versions, seeds, data source and MD5, runtime
  figures/                 All plots used in the report
requirements.txt           Exact package versions from the training run
```

## Reproduce the model and artifacts

1. Open `notebooks/Project2_ExplainableML.ipynb` in Google Colab and choose **Runtime → Run all**. A CPU runtime is enough; our run took 28 minutes.
2. The data downloads automatically from the UCI repository (`ucimlrepo`, id 891). If that fails, the notebook asks you to upload `diabetes_binary_health_indicators_BRFSS2015.csv` from Kaggle, which is the same data.
3. At the end, `project2_outputs.zip` downloads. Unzip it into the repository root. It adds or overwrites `artifacts/`, `experiments/`, `requirements.txt` and `xai_utils.py`.

All randomness uses seed 42, so a re-run reproduces the same split, search, model and explanations, up to small differences between library versions.

## Run the app locally

Use Python 3.13 (the version of the training run):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub, including `artifacts/` (the files are small; the model is 0.28 MB).
2. Go to <https://share.streamlit.io>, choose **Create app**, then deploy from an existing GitHub repo.
3. Pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose **Python 3.13**, the version the notebook ran with. This keeps the pickled model compatible.
5. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes. Later pushes to `main` redeploy automatically.

## Method summary

* **Split:** stratified 80/20 train/test, done once before any modelling. The search uses 5-fold stratified CV on a stratified 60,000-row subsample of the training set; the chosen settings are then refit on the full training set.
* **Models:** Logistic Regression is the interpretable baseline. Random Forest, XGBoost, LightGBM and an MLP are the black boxes. The deployed model is the tree ensemble with the best CV ROC-AUC whose SHAP values reconstruct its output (XGBoost).
* **Decision threshold:** chosen to maximise F1 on out-of-fold CV predictions, not on the test set.
* **SHAP:** `TreeExplainer(model, data=background, feature_perturbation="interventional", model_output="probability")`. Baseline plus the sum of SHAP values equals the predicted probability.
* **LIME:** `LimeTabularExplainer` on the original features. Binary answers are categorical; BMI, the health-day counts and the ordinal scales use quartile discretisation. Defaults are 5,000 samples, kernel width 0.75·√21 and seed 42. Fidelity is LIME's weighted R² (`exp.score`).
* **Agreement:** top-3 agreement is |top-3 LIME ∩ top-3 SHAP| / 3. Directional agreement is the share of shared features with the same sign.
* **Evaluation:** 30 random held-out test rows (seed 42), as the brief requires; the same draw extended to 50 rows gives almost identical results.

## AI tools

We used Claude (Anthropic) as an assistant to plan the project, shortlist datasets, write first versions of the notebook, the app and `xai_utils.py`, and draft the report from our experiment outputs. We chose the dataset, ran the notebook on Google Colab, and deployed and tested the app. Every number comes from our own run's saved records, and each member has reviewed the code and results.

*Course project, not a medical tool.*
