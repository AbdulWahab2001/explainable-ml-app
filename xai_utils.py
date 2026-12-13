"""
Shared explanation utilities for Project 2 (Explainable ML application).

The SAME file is used by the Colab notebook (evaluation) and by the Streamlit app
(inference), so the numbers in the report and in the app come from identical code.

Design decisions (see report, Section 2):
  * Both LIME and SHAP explain the SAME model output: P(class = 1) = P(prediabetes or diabetes),
    on the PROBABILITY scale.
  * SHAP: TreeExplainer, interventional perturbation over a fixed background sample,
    model_output="probability"  ->  base value + sum(phi) = predicted probability.
  * LIME: LimeTabularExplainer on the ORIGINAL 21 features; binary features are treated as
    categorical, the 7 ordinal/count features are discretised into quartiles (lime default).
    Each LIME weight therefore says how much "having this person's value / bin" moves the
    probability, which has the same direction meaning as a SHAP value.
  * The dataset has no one-hot encoding, so every LIME weight and SHAP value maps 1:1 to an
    original input feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Dataset schema (CDC Diabetes Health Indicators, BRFSS 2015, UCI id 891)
# --------------------------------------------------------------------------------------
TARGET = "Diabetes_binary"
CLASS_NAMES = ["No diabetes", "Prediabetes or diabetes"]

FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
NON_BINARY = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]
BINARY = [f for f in FEATURES if f not in NON_BINARY]

# Allowed ranges from the BRFSS / UCI codebook (used for input validation)
FEATURE_RANGES = {f: (0, 1) for f in BINARY}
FEATURE_RANGES.update({"BMI": (12, 98), "GenHlth": (1, 5), "MentHlth": (0, 30),
                       "PhysHlth": (0, 30), "Age": (1, 13), "Education": (1, 6), "Income": (1, 8)})

SHORT = {
    "HighBP": "High blood pressure", "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol check in last 5 years", "BMI": "BMI",
    "Smoker": "Smoked 100+ cigarettes in life", "Stroke": "Ever had a stroke",
    "HeartDiseaseorAttack": "Heart disease or heart attack",
    "PhysActivity": "Physical activity in last 30 days", "Fruits": "Eats fruit daily",
    "Veggies": "Eats vegetables daily", "HvyAlcoholConsump": "Heavy alcohol use",
    "AnyHealthcare": "Has health-care coverage", "NoDocbcCost": "Skipped doctor due to cost",
    "GenHlth": "General health", "MentHlth": "Poor mental-health days (of 30)",
    "PhysHlth": "Poor physical-health days (of 30)", "DiffWalk": "Difficulty walking/climbing stairs",
    "Sex": "Sex", "Age": "Age group", "Education": "Education", "Income": "Household income",
}

QUESTION = {
    "HighBP": "Has a doctor ever said you have high blood pressure?",
    "HighChol": "Has a doctor ever said you have high cholesterol?",
    "CholCheck": "Cholesterol checked in the last 5 years?",
    "BMI": "Body Mass Index (kg/m²)",
    "Smoker": "Smoked at least 100 cigarettes in your life?",
    "Stroke": "Ever told you had a stroke?",
    "HeartDiseaseorAttack": "Coronary heart disease or heart attack?",
    "PhysActivity": "Physical activity (not job) in the last 30 days?",
    "Fruits": "Eat fruit 1 or more times per day?",
    "Veggies": "Eat vegetables 1 or more times per day?",
    "HvyAlcoholConsump": "Heavy drinker (men >14, women >7 drinks/week)?",
    "AnyHealthcare": "Any kind of health-care coverage?",
    "NoDocbcCost": "Needed a doctor in the last 12 months but could not afford it?",
    "GenHlth": "In general, your health is…",
    "MentHlth": "Days of poor mental health in the last 30 days",
    "PhysHlth": "Days of physical illness or injury in the last 30 days",
    "DiffWalk": "Serious difficulty walking or climbing stairs?",
    "Sex": "Sex",
    "Age": "Age group",
    "Education": "Highest education level",
    "Income": "Annual household income",
}

CODE_LABELS = {f: {0: "No", 1: "Yes"} for f in BINARY}
CODE_LABELS["Sex"] = {0: "Female", 1: "Male"}
CODE_LABELS["GenHlth"] = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
CODE_LABELS["Age"] = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49",
                      7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74",
                      12: "75-79", 13: "80 or older"}
CODE_LABELS["Education"] = {1: "Never attended / kindergarten", 2: "Grades 1-8",
                            3: "Grades 9-11", 4: "Grade 12 or GED",
                            5: "College 1-3 years", 6: "College 4+ years"}
CODE_LABELS["Income"] = {1: "< $10k", 2: "$10k-15k", 3: "$15k-20k", 4: "$20k-25k",
                         5: "$25k-35k", 6: "$35k-50k", 7: "$50k-75k", 8: "$75k or more"}

LIMITATIONS = [
    "The explanations describe how this model uses the answers, not what causes diabetes. "
    "Changing an answer in real life will not necessarily change a person's risk by the amount shown.",
    "LIME fits a simple model to random samples around this person, so its numbers change slightly "
    "between runs and depend on settings (number of samples, kernel width, discretisation). "
    "A low LIME fidelity (R²) means the LIME picture should not be trusted for this person.",
    "SHAP values depend on the background (reference) sample. Correlated answers, such as general "
    "health and difficulty walking, can share or swap credit, so one feature can look less important "
    "simply because a related one already carries the information.",
    "The model was trained on self-reported 2015 US survey data (BRFSS). It may be less accurate for "
    "other populations and it can reflect biases in who answered the survey.",
    "This is a course project, not a medical tool. It is not a diagnosis; only a blood test and a "
    "clinician can tell whether someone has diabetes.",
]


def value_text(feature: str, value) -> str:
    """Human-readable text for a feature value."""
    if feature in CODE_LABELS:
        try:
            return CODE_LABELS[feature][int(round(float(value)))]
        except (KeyError, ValueError):
            pass
    v = float(value)
    return f"{v:.0f}" if v.is_integer() else f"{v:.1f}"


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------
def validate_input(values: dict) -> tuple[pd.DataFrame | None, list[str]]:
    """Check a single observation. Returns (one-row DataFrame in FEATURES order, errors)."""
    errors = []
    row = {}
    for f in FEATURES:
        if f not in values or values[f] is None or (isinstance(values[f], str) and not values[f].strip()):
            errors.append(f"{SHORT[f]}: value is missing.")
            continue
        try:
            v = float(values[f])
        except (TypeError, ValueError):
            errors.append(f"{SHORT[f]}: '{values[f]}' is not a number.")
            continue
        if not np.isfinite(v):
            errors.append(f"{SHORT[f]}: value must be a finite number.")
            continue
        lo, hi = FEATURE_RANGES[f]
        if v < lo or v > hi:
            errors.append(f"{SHORT[f]}: {v:g} is outside the allowed range {lo}-{hi}.")
            continue
        if not float(v).is_integer():
            errors.append(f"{SHORT[f]}: must be a whole number (the survey records whole numbers).")
            continue
        row[f] = int(v)
    if errors:
        return None, errors
    return pd.DataFrame([row], columns=FEATURES), []


# --------------------------------------------------------------------------------------
# Model output
# --------------------------------------------------------------------------------------
def positive_proba(model, X) -> np.ndarray:
    """P(class = 1) for a DataFrame or array with the FEATURES columns."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X, dtype=float).reshape(-1, len(FEATURES)), columns=FEATURES)
    return model.predict_proba(X[FEATURES])[:, 1]


def make_predict_fn(model):
    """Function numpy (n, p) -> (n, 2) class probabilities; this is what LIME queries."""
    def predict_fn(arr):
        X = pd.DataFrame(np.asarray(arr, dtype=float).reshape(-1, len(FEATURES)), columns=FEATURES)
        return model.predict_proba(X)
    return predict_fn


# --------------------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------------------
def build_shap_explainer(model, background: pd.DataFrame):
    """TreeSHAP on the probability scale (interventional, fixed background sample)."""
    import shap
    return shap.TreeExplainer(model, data=background[FEATURES],
                              feature_perturbation="interventional",
                              model_output="probability")


def _positive_class_arrays(values, base_values, n_rows: int):
    v = np.asarray(values, dtype=float)
    b = np.asarray(base_values, dtype=float)
    if v.ndim == 3:            # (n, p, n_classes) -> positive class
        v = v[:, :, -1]
    if v.ndim == 1:
        v = v.reshape(1, -1)
    if b.ndim == 2:            # (n, n_classes)
        b = b[:, -1]
    if b.ndim == 1 and b.size == 2 and n_rows != 2:   # expected_value as [E0, E1]
        b = np.full(n_rows, b[-1])
    if b.ndim == 0:
        b = np.full(n_rows, float(b))
    return v, b


def shap_explain(shap_explainer, model, X: pd.DataFrame) -> dict:
    """SHAP values for one or more rows. Returns arrays with the positive class only."""
    X = X[FEATURES]
    ex = shap_explainer(X, check_additivity=False)
    phi, base = _positive_class_arrays(ex.values, ex.base_values, len(X))
    model_out = positive_proba(model, X)
    recon = base + phi.sum(axis=1)
    return {"phi": phi, "base": base, "recon": recon, "model_out": model_out,
            "abs_error": np.abs(recon - model_out)}


# --------------------------------------------------------------------------------------
# LIME
# --------------------------------------------------------------------------------------
LIME_DEFAULTS = {"num_samples": 5000, "discretize_continuous": True, "discretizer": "quartile",
                 "kernel_width": None}   # None -> lime default 0.75 * sqrt(n_features)


def build_lime_explainer(train_sample: pd.DataFrame, seed: int = 42, kernel_width=None):
    from lime.lime_tabular import LimeTabularExplainer
    cat_idx = [FEATURES.index(f) for f in BINARY]
    cat_names = {FEATURES.index(f): [CODE_LABELS[f][0], CODE_LABELS[f][1]] for f in BINARY}
    return LimeTabularExplainer(
        training_data=train_sample[FEATURES].to_numpy(dtype=float),
        mode="classification",
        feature_names=FEATURES,
        class_names=CLASS_NAMES,
        categorical_features=cat_idx,
        categorical_names=cat_names,
        discretize_continuous=LIME_DEFAULTS["discretize_continuous"],
        discretizer=LIME_DEFAULTS["discretizer"],
        kernel_width=kernel_width,
        random_state=seed,
    )


def _label_value(obj, label=1):
    """lime stores score / local_pred per label in a dict in recent versions, a scalar in old ones."""
    if isinstance(obj, dict):
        obj = obj[label]
    return float(np.ravel(obj)[0])


def lime_explain(lime_explainer, model, x: pd.DataFrame, num_samples: int = 5000) -> dict:
    """LIME explanation of P(class=1) for a single row (all 21 features kept in the surrogate)."""
    x = x[FEATURES]
    exp = lime_explainer.explain_instance(
        x.iloc[0].to_numpy(dtype=float), make_predict_fn(model), labels=(1,),
        num_features=len(FEATURES), num_samples=num_samples)
    weights = np.zeros(len(FEATURES))
    for idx, w in exp.as_map()[1]:
        weights[int(idx)] = float(w)
    # Readable rule per feature, e.g. "HighBP=Yes" or "27.00 < BMI <= 31.00".
    # as_list() and as_map() come from the same local_exp in the same order; as_list() uses the
    # discretised names (exp_feature_names alone holds only the bare names for discretised features).
    rules = {}
    try:
        for (idx, _), (rule, _) in zip(exp.as_map()[1], exp.as_list(label=1)):
            rules[FEATURES[int(idx)]] = str(rule)
    except Exception:
        for idx, _ in exp.as_map()[1]:
            rules[FEATURES[int(idx)]] = FEATURES[int(idx)]
    intercept = exp.intercept[1] if isinstance(exp.intercept, dict) else exp.intercept
    return {
        "weights": weights,
        "rules": rules,
        "intercept": float(np.ravel(intercept)[0]),
        "score": _label_value(exp.score),              # weighted R^2 of the local surrogate
        "local_pred": _label_value(exp.local_pred),    # surrogate prediction at x
        "blackbox": float(positive_proba(model, x)[0]),
        "exp": exp,
    }


# --------------------------------------------------------------------------------------
# Agreement between methods
# --------------------------------------------------------------------------------------
def top_k(scores: np.ndarray, k: int = 3) -> list[str]:
    order = np.argsort(-np.abs(np.asarray(scores)), kind="stable")[:k]
    return [FEATURES[i] for i in order]


def agreement(lime_w: np.ndarray, shap_phi: np.ndarray, k: int = 3) -> dict:
    """Top-k agreement = |topk(LIME) ∩ topk(SHAP)| / k.
    Directional agreement = share of the shared features whose LIME weight and SHAP value have
    the same sign (None if the two top-k lists share no feature)."""
    tl, ts = top_k(lime_w, k), top_k(shap_phi, k)
    shared = [f for f in tl if f in ts]
    if shared:
        same = [np.sign(lime_w[FEATURES.index(f)]) == np.sign(shap_phi[FEATURES.index(f)]) for f in shared]
        directional = float(np.mean(same))
    else:
        directional = None
    return {"top_lime": tl, "top_shap": ts, "shared": shared,
            "topk_agreement": len(shared) / k, "directional_agreement": directional}


# --------------------------------------------------------------------------------------
# Everything for one observation (used by the app and the notebook evaluation)
# --------------------------------------------------------------------------------------
def explain_one(model, shap_explainer, lime_train: pd.DataFrame, x: pd.DataFrame,
                seed: int = 42, num_samples: int = 5000, kernel_width=None, k: int = 3) -> dict:
    x = x[FEATURES]
    s = shap_explain(shap_explainer, model, x)
    lime_exp = build_lime_explainer(lime_train, seed=seed, kernel_width=kernel_width)
    l = lime_explain(lime_exp, model, x, num_samples=num_samples)
    phi = s["phi"][0]
    agr = agreement(l["weights"], phi, k=k)
    return {
        "x": x.iloc[0].to_dict(),
        "proba": float(s["model_out"][0]),
        "shap": {"phi": phi, "base": float(s["base"][0]), "recon": float(s["recon"][0]),
                 "abs_error": float(s["abs_error"][0])},
        "lime": {k_: v for k_, v in l.items() if k_ != "exp"},
        "agreement": agr,
    }


# --------------------------------------------------------------------------------------
# Plain-language text
# --------------------------------------------------------------------------------------
def plain_language(res: dict, threshold: float, n_each: int = 3) -> str:
    p = res["proba"]
    base = res["shap"]["base"]
    phi = res["shap"]["phi"]
    x = res["x"]
    cls = CLASS_NAMES[1] if p >= threshold else CLASS_NAMES[0]
    order = np.argsort(-phi)
    ups = [i for i in order if phi[i] > 0.0005][:n_each]
    downs = [i for i in order[::-1] if phi[i] < -0.0005][:n_each]

    def fmt(i):
        f = FEATURES[i]
        return f"{SHORT[f]} = {value_text(f, x[f])} ({phi[i] * 100:+.1f} points)"

    lines = [
        f"The model estimates a **{p:.0%}** chance that a person with these answers has "
        f"prediabetes or diabetes. The average estimate for a typical person in the reference sample is "
        f"{base:.0%}. Because {p:.0%} is {'at or above' if p >= threshold else 'below'} the decision "
        f"threshold of {threshold:.0%}, the person is classified as **{cls.lower()}**."
    ]
    if ups:
        lines.append("Answers that **raised** the estimate most: " + "; ".join(fmt(i) for i in ups) + ".")
    if downs:
        lines.append("Answers that **lowered** the estimate most: " + "; ".join(fmt(i) for i in downs) + ".")
    lines.append("The 'points' are percentage points of predicted probability from SHAP; they add up "
                 "exactly from the average estimate to this person's estimate.")
    agr = res["agreement"]
    if agr["topk_agreement"] >= 2 / 3:
        lines.append("LIME and SHAP mostly agree on what matters here, which makes the explanation more trustworthy.")
    else:
        lines.append("LIME and SHAP disagree on the most important answers for this person, so treat the "
                     "explanation with extra caution.")
    if res["lime"]["score"] < 0.7:
        lines.append(f"LIME's local fit is below 0.7 (R² = {res['lime']['score']:.2f}), the level the course sets for "
                     "trusting an explanation, so rely mainly on the SHAP explanation here.")
    return "\n\n".join(lines)


# --------------------------------------------------------------------------------------
# Charts (matplotlib only, so they look the same in the notebook and the app)
# --------------------------------------------------------------------------------------
POS_COLOR, NEG_COLOR = "#C0392B", "#2471A3"


def shap_waterfall_figure(res: dict, max_display: int = 10, ax=None):
    import matplotlib.pyplot as plt
    phi = np.asarray(res["shap"]["phi"])
    base = res["shap"]["base"]
    x = res["x"]
    order = list(np.argsort(-np.abs(phi)))
    keep, rest = order[:max_display], order[max_display:]
    items = [(f"{SHORT[FEATURES[i]]} = {value_text(FEATURES[i], x[FEATURES[i]])}", phi[i]) for i in keep]
    if rest:
        items.append((f"{len(rest)} other features", float(phi[rest].sum())))
    items = items[::-1]   # smallest at bottom ... draw largest at top
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(items) + 1.6))
    else:
        fig = ax.figure
    # read bottom-up like shap's own waterfall: starts at E[f(X)] at the bottom, ends at f(x) at the top
    start = base
    lefts = []
    for _, v in items:
        lefts.append(start)
        start += v
    ends = [l_ + v for (_, v), l_ in zip(items, lefts)]
    lo, hi = min(lefts + ends + [base]), max(lefts + ends + [base])
    span = max(hi - lo, 1e-6)
    off = 0.01 * span
    for y, ((label, v), left) in enumerate(zip(items, lefts)):
        ax.barh(y, v, left=left, color=POS_COLOR if v >= 0 else NEG_COLOR, height=0.6)
        ax.text(left + v + (off if v >= 0 else -off), y, f"{v * 100:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for lab, _ in items], fontsize=8)
    ax.axvline(base, color="grey", lw=0.8, ls="--")
    ax.axvline(res["shap"]["recon"], color="black", lw=0.8)
    ax.set_xlabel("Predicted probability of prediabetes/diabetes")
    ax.set_title(f"SHAP: E[f(X)] = {base:.3f}  →  f(x) = {res['shap']['recon']:.3f}  (probability scale)",
                 fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def lime_bar_figure(res: dict, max_display: int = 10, ax=None):
    import matplotlib.pyplot as plt
    w = np.asarray(res["lime"]["weights"])
    rules = res["lime"]["rules"]
    order = list(np.argsort(-np.abs(w)))[:max_display][::-1]
    labels = [rules.get(FEATURES[i], FEATURES[i]) for i in order]
    vals = [w[i] for i in order]
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(order) + 1.6))
    else:
        fig = ax.figure
    ax.barh(range(len(order)), vals, color=[POS_COLOR if v >= 0 else NEG_COLOR for v in vals], height=0.6)
    span = max(max(vals + [0]) - min(vals + [0]), 1e-6)
    for y, v in enumerate(vals):
        ax.text(v + (0.01 * span if v >= 0 else -0.01 * span), y, f"{v * 100:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(vals + [0]) - 0.12 * span, max(vals + [0]) + 0.12 * span)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("LIME weight (change in predicted probability)")
    ax.set_title(f"LIME: weighted R² = {res['lime']['score']:.3f}, surrogate = {res['lime']['local_pred']:.3f}, "
                 f"model = {res['lime']['blackbox']:.3f}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
