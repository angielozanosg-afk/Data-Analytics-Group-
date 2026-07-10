"""
analysis.py — Pure analytical/ML logic for the BridgeCompliance dashboard.

No Streamlit imports here on purpose: everything in this file can be run and
unit-tested standalone (see the __main__ block at the bottom). app.py imports
these functions and wraps them with Streamlit caching + UI.

Design principle: the three binary targets (High_Intent, High_WTP, Priority)
were *derived by thresholding* the survey features during synthetic generation
(High_Intent from Q8_Likelihood, High_WTP from the WTP tier, Priority ≈
Intent AND WTP). That is target leakage. So every predictive number here is
computed on a LEAKAGE-FREE feature set (firmographics + pain + behaviour only)
to report *honest* performance, and we also expose the leaked version purely to
demonstrate the trap.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.multioutput import ClassifierChain
from sklearn.model_selection import cross_val_score, train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, r2_score, mean_absolute_error,
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Column groups                                                               #
# --------------------------------------------------------------------------- #

# Features that are firmographic / behavioural and NOT used to build the labels.
# This is the honest, leakage-free predictor set.
HONEST_FEATURES = [
    "ENC_Market",        # 0/1 Dubai vs Singapore
    "ENC_Stage",         # 1..4 funding stage
    "Q4_Licensing", "Q4_AMLCFT", "Q4_DataProtection",
    "Q4_DigitalAssets", "Q4_AIGovernance",
    "Q4_Pain_Count",
    "Q5_Urgency",        # 3..10 urgency score
    "LE_Q2_Industry",
    "LE_Q6_Engagement",
    "LE_Q9_Deal_Breaker",
]

# The feature that LEAKS into High_Intent (label was thresholded from it).
LEAK_FEATURE_INTENT = "Q8_Likelihood"

TARGETS = ["TARGET_High_Intent", "TARGET_High_WTP", "TARGET_Priority"]
TARGET_PRETTY = {
    "TARGET_High_Intent": "Alta Intención (¿quiere?)",
    "TARGET_High_WTP": "Alta Capacidad de Pago (¿puede pagar?)",
    "TARGET_Priority": "Cliente Prioritario (¿lo persigo ya?)",
}


# --------------------------------------------------------------------------- #
# Data loading                                                                #
# --------------------------------------------------------------------------- #

def load_data(xlsx_path: str) -> pd.DataFrame:
    """Load the 'Clean Dataset' sheet, drop bots, return a modelling frame."""
    df = pd.read_excel(xlsx_path, sheet_name="Clean Dataset", header=1)
    if "BOT_Flag" in df.columns:
        df = df[df["BOT_Flag"] == 0].copy()
    df = df.reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# TAB 1 — Descriptive & Diagnostic                                            #
# --------------------------------------------------------------------------- #

def market_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Head-to-head demand signals by market."""
    g = df.groupby("Q1_Market").agg(
        Intent_Rate=("TARGET_High_Intent", "mean"),
        Avg_WTP_SGD=("ENC_WTP_SGD", "mean"),
        Avg_Urgency=("Q5_Urgency", "mean"),
        Avg_Likelihood=("Q8_Likelihood", "mean"),
        N=("ResponseID", "count"),
    )
    return g.round(2)


def wtp_by_stage(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Pre-seed (1-5 ppl)", "Seed (6-20 ppl)",
             "Series A-B (21-100 ppl)", "Series C+ (100+ ppl)"]
    g = df.groupby("Q3_Stage")["ENC_WTP_SGD"].mean().reindex(order).round(0)
    return g


def spearman_vs_wtp(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation of each numeric driver against WTP (SGD)."""
    drivers = {
        "Stage": "ENC_Stage",
        "Urgency": "Q5_Urgency",
        "Likelihood": "Q8_Likelihood",
        "Pain Count": "Q4_Pain_Count",
        "Market (Dubai=1)": "ENC_Market",
        "Pain: Licensing": "Q4_Licensing",
        "Pain: AML/CFT": "Q4_AMLCFT",
        "Pain: Data Prot.": "Q4_DataProtection",
        "Pain: Digital Assets": "Q4_DigitalAssets",
        "Pain: AI Gov.": "Q4_AIGovernance",
    }
    rows = []
    for name, col in drivers.items():
        rho, p = spearmanr(df[col], df["ENC_WTP_SGD"])
        rows.append({"Driver": name, "Spearman_rho": round(rho, 3), "p_value": round(p, 4)})
    out = pd.DataFrame(rows).sort_values("Spearman_rho", ascending=False).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- #
# TAB 2 — Predictive                                                          #
# --------------------------------------------------------------------------- #

def honest_classification_scores(df: pd.DataFrame) -> pd.DataFrame:
    """5-fold CV accuracy on the leakage-free feature set vs the naive baseline."""
    X = df[HONEST_FEATURES]
    rows = []
    for t in TARGETS:
        y = df[t]
        baseline = max(y.mean(), 1 - y.mean())
        logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,
                              class_weight="balanced"))
        gb = GradientBoostingClassifier(random_state=RANDOM_STATE)
        acc_logit = cross_val_score(logit, X, y, cv=5, scoring="accuracy").mean()
        acc_gb = cross_val_score(gb, X, y, cv=5, scoring="accuracy").mean()
        auc_gb = cross_val_score(gb, X, y, cv=5, scoring="roc_auc").mean()
        rows.append({
            "Target": TARGET_PRETTY[t],
            "Baseline (azar)": round(baseline, 3),
            "Logistic (honesto)": round(acc_logit, 3),
            "Gradient Boosting (honesto)": round(acc_gb, 3),
            "AUC (honesto)": round(auc_gb, 3),
        })
    return pd.DataFrame(rows)


def leakage_demonstration(df: pd.DataFrame) -> dict:
    """Show the trap: adding the label's source feature inflates accuracy to ~1.0."""
    y = df["TARGET_High_Intent"]
    X_honest = df[HONEST_FEATURES]
    X_leak = df[HONEST_FEATURES + [LEAK_FEATURE_INTENT]]
    gb = GradientBoostingClassifier(random_state=RANDOM_STATE)
    acc_honest = cross_val_score(gb, X_honest, y, cv=5, scoring="accuracy").mean()
    acc_leak = cross_val_score(gb, X_leak, y, cv=5, scoring="accuracy").mean()
    return {
        "honest_acc": round(acc_honest, 3),
        "leaked_acc": round(acc_leak, 3),
        "baseline": round(max(y.mean(), 1 - y.mean()), 3),
    }


def fit_classifier_chain(df: pd.DataFrame) -> dict:
    """
    Classifier Chain over [Intent -> WTP -> Priority] on honest features.
    Returns per-label test accuracy + the confusion matrix for Priority.
    """
    X = df[HONEST_FEATURES].values
    Y = df[TARGETS].values
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=0.3, random_state=RANDOM_STATE, stratify=Y[:, 2]
    )
    base = GradientBoostingClassifier(random_state=RANDOM_STATE)
    chain = ClassifierChain(base, order=[0, 1, 2], random_state=RANDOM_STATE)
    chain.fit(Xtr, Ytr)
    Ypred = chain.predict(Xte)

    per_label = {}
    for i, t in enumerate(TARGETS):
        per_label[TARGET_PRETTY[t]] = round((Ypred[:, i] == Yte[:, i]).mean(), 3)

    cm = confusion_matrix(Yte[:, 2], Ypred[:, 2])
    return {"per_label_acc": per_label, "priority_cm": cm}


def feature_importance_priority(df: pd.DataFrame) -> pd.DataFrame:
    X = df[HONEST_FEATURES]
    y = df["TARGET_Priority"]
    gb = GradientBoostingClassifier(random_state=RANDOM_STATE).fit(X, y)
    imp = (pd.DataFrame({"Feature": HONEST_FEATURES, "Importance": gb.feature_importances_})
           .sort_values("Importance", ascending=False).reset_index(drop=True))
    pretty = {
        "Q5_Urgency": "Urgencia", "ENC_Stage": "Etapa (funding)",
        "Q4_Pain_Count": "Nº de dolores regulatorios", "LE_Q2_Industry": "Industria",
        "LE_Q9_Deal_Breaker": "Factor decisivo", "LE_Q6_Engagement": "Modelo de contrato",
        "ENC_Market": "Mercado", "Q4_Licensing": "Dolor: Licencias",
        "Q4_AMLCFT": "Dolor: AML/CFT", "Q4_DataProtection": "Dolor: Datos",
        "Q4_DigitalAssets": "Dolor: Activos digitales", "Q4_AIGovernance": "Dolor: Gob. de IA",
    }
    imp["Feature"] = imp["Feature"].map(pretty).fillna(imp["Feature"])
    return imp


def wtp_regression(df: pd.DataFrame) -> dict:
    """
    Honest regression of WTP in real SGD on firmographic features (stage is a
    LEGITIMATE driver — it is not derived from WTP). Compares Linear/Ridge/Lasso.
    """
    feats = [f for f in HONEST_FEATURES]  # excludes WTP itself -> no leakage
    X = df[feats].values
    y = df["ENC_WTP_SGD"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=RANDOM_STATE)

    results = {}
    coefs = {}
    for name, model in [
        ("Linear", make_pipeline(StandardScaler(), LinearRegression())),
        ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        ("Lasso", make_pipeline(StandardScaler(), Lasso(alpha=50.0))),
    ]:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        results[name] = {
            "R2_test": round(r2_score(yte, pred), 3),
            "MAE_SGD": int(mean_absolute_error(yte, pred)),
        }
        # grab coefficients from the linear step
        lin = model.steps[-1][1]
        coefs[name] = lin.coef_

    # Lasso surviving drivers
    lasso_coef = pd.DataFrame({"Feature": feats, "Lasso_coef": coefs["Lasso"]})
    lasso_coef["abs"] = lasso_coef["Lasso_coef"].abs()
    lasso_coef = lasso_coef.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)

    # actual vs predicted for the plot (Ridge)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xtr, ytr)
    pred_plot = ridge.predict(Xte)
    return {"metrics": results, "lasso_coef": lasso_coef,
            "actual": yte, "pred": pred_plot}


# --------------------------------------------------------------------------- #
# TAB 3 — Prescriptive                                                        #
# --------------------------------------------------------------------------- #

def run_clustering(df: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """
    K-Prototypes (mixed numeric + categorical). Falls back to KMeans on a
    one-hot+scaled matrix if the kmodes package is unavailable.
    Returns a per-segment profile table.
    """
    num_cols = ["Q5_Urgency", "Q8_Likelihood", "ENC_WTP_SGD", "ENC_Stage", "Q4_Pain_Count"]
    cat_cols = ["Q1_Market", "Q2_Industry", "Q6_Engagement", "Q9_Deal_Breaker"]
    work = df[num_cols + cat_cols].copy()

    labels = None
    try:
        from kmodes.kprototypes import KPrototypes
        mat = work.copy()
        mat[num_cols] = StandardScaler().fit_transform(mat[num_cols])
        arr = mat.to_numpy()
        cat_idx = [work.columns.get_loc(c) for c in cat_cols]
        kp = KPrototypes(n_clusters=k, init="Huang", random_state=RANDOM_STATE, n_init=3)
        labels = kp.fit_predict(arr, categorical=cat_idx)
    except Exception:
        from sklearn.cluster import KMeans
        num = StandardScaler().fit_transform(work[num_cols])
        cat = pd.get_dummies(work[cat_cols]).to_numpy()
        X = np.hstack([num, cat])
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X)

    tmp = df.copy()
    tmp["Segment"] = labels
    prof = tmp.groupby("Segment").agg(
        Urgency=("Q5_Urgency", "mean"),
        Likelihood=("Q8_Likelihood", "mean"),
        WTP_SGD=("ENC_WTP_SGD", "mean"),
        Stage=("ENC_Stage", "mean"),
        Pain_Count=("Q4_Pain_Count", "mean"),
        Priority_Rate=("TARGET_Priority", "mean"),
        N=("ResponseID", "count"),
    ).round(2)
    prof = prof.sort_values("WTP_SGD", ascending=False)
    # human labels
    names = []
    for _, r in prof.iterrows():
        if r["Priority_Rate"] >= 0.55:
            names.append("Convertidor Prioritario")
        elif r["Priority_Rate"] >= 0.30:
            names.append("Comprador Emergente")
        else:
            names.append("Explorador Pre-seed")
    prof.insert(0, "Perfil", names)
    return prof.reset_index()


def association_rules_pain(df: pd.DataFrame, min_support: float = 0.15,
                           min_lift: float = 1.0) -> pd.DataFrame:
    """Apriori on the 5 binary regulatory pain flags → service-bundle rules."""
    from mlxtend.frequent_patterns import apriori, association_rules
    pain_cols = {
        "Q4_Licensing": "Licencias",
        "Q4_AMLCFT": "AML/CFT",
        "Q4_DataProtection": "Protección de Datos",
        "Q4_DigitalAssets": "Activos Digitales",
        "Q4_AIGovernance": "Gobernanza de IA",
    }
    basket = df[list(pain_cols)].rename(columns=pain_cols).astype(bool)
    freq = apriori(basket, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame(columns=["SI (tiene)", "ENTONCES (también necesita)",
                                     "Soporte", "Confianza", "Lift"])
    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    rules = rules[rules["lift"] > min_lift].sort_values("lift", ascending=False)

    def fmt(s):
        return " + ".join(sorted(list(s)))

    out = pd.DataFrame({
        "SI (tiene)": rules["antecedents"].apply(fmt),
        "ENTONCES (también necesita)": rules["consequents"].apply(fmt),
        "Soporte": rules["support"].round(3),
        "Confianza": rules["confidence"].round(3),
        "Lift": rules["lift"].round(3),
    }).reset_index(drop=True)
    return out.head(10)


def lead_ranking(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    Prescriptive lead list = P(Priority) × predicted WTP (expected value).
    Uses honest features only, out-of-fold probabilities to avoid overfitting.
    """
    X = df[HONEST_FEATURES]
    y = df["TARGET_Priority"]
    gb = GradientBoostingClassifier(random_state=RANDOM_STATE)
    proba = cross_val_predict(gb, X, y, cv=5, method="predict_proba")[:, 1]

    out = df[["ResponseID", "Q1_Market", "Q2_Industry", "Q3_Stage",
              "ENC_WTP_SGD", "Q5_Urgency"]].copy()
    out["P_Prioritario"] = proba.round(3)
    out["Valor_Esperado_SGD"] = (proba * out["ENC_WTP_SGD"]).round(0)
    out = out.sort_values("Valor_Esperado_SGD", ascending=False).head(top_n).reset_index(drop=True)
    out = out.rename(columns={
        "Q1_Market": "Mercado", "Q2_Industry": "Industria", "Q3_Stage": "Etapa",
        "ENC_WTP_SGD": "WTP (SGD/mes)", "Q5_Urgency": "Urgencia",
    })
    return out


def pricing_tiers() -> pd.DataFrame:
    return pd.DataFrame([
        {"Tier": "Starter", "Etapa": "Pre-seed / Seed", "WTP (SGD/mes)": "800 – 2,000",
         "Paquete recomendado": "Auditoría regulatoria única + roadmap de licencias"},
        {"Tier": "Growth", "Etapa": "Series A–B", "WTP (SGD/mes)": "2,000 – 5,000",
         "Paquete recomendado": "Retainer mensual — marco AML + monitoreo regulatorio"},
        {"Tier": "Scale", "Etapa": "Series C+", "WTP (SGD/mes)": "5,000 – 10,000",
         "Paquete recomendado": "Contrato anual — infraestructura de compliance dual-jurisdicción"},
    ])


# --------------------------------------------------------------------------- #
# Standalone smoke test                                                       #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    name = "BridgeCompliance_Preprocessed_Dataset.xlsx"
    path = next((p for p in [os.path.join(here, name),
                             os.path.join(here, "data", name)]
                 if os.path.exists(p)), os.path.join(here, name))
    df = load_data(path)
    print("rows:", len(df))
    print("\n[market_summary]\n", market_summary(df))
    print("\n[wtp_by_stage]\n", wtp_by_stage(df))
    print("\n[spearman_vs_wtp]\n", spearman_vs_wtp(df).head())
    print("\n[honest_classification_scores]\n", honest_classification_scores(df))
    print("\n[leakage_demonstration]\n", leakage_demonstration(df))
    print("\n[classifier_chain]\n", fit_classifier_chain(df))
    print("\n[feature_importance_priority]\n", feature_importance_priority(df).head())
    reg = wtp_regression(df)
    print("\n[wtp_regression metrics]\n", reg["metrics"])
    print("\n[lasso_coef]\n", reg["lasso_coef"].head())
    print("\n[clustering]\n", run_clustering(df))
    print("\n[association_rules]\n", association_rules_pain(df))
    print("\n[lead_ranking]\n", lead_ranking(df).head())
    print("\nALL OK")
