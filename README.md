# 🧭 BridgeCompliance Advisory — Market Validation Dashboard

Interactive Streamlit dashboard that turns a synthetic B2B compliance-advisory
survey (n = 1,190) into **descriptive, predictive and prescriptive** insight for
a cross-border legal advisory firm targeting tech/fintech startups in **Dubai
(DIFC/ADGM)** and **Singapore (MAS)**.

Author: **Angie Ximena Lozano Rincón** — Data Analytics, Term 2, SP Jain Global
School of Management.

---

## What it answers

1. **Which market / customer to target?**
2. **What is their buying capacity (willingness to pay)?**
3. **How do they buy (behaviour / engagement)?**
4. **Which product/service should we recommend?**

## The four tabs

| Tab | Layer | What happens |
|-----|-------|--------------|
| **1 · Descriptive & Diagnostic** | *What is happening* | Market head-to-head + Spearman diagnostics on willingness to pay |
| **2 · Predictive** | *What will happen* | **Classifier Chains** (Intent → WTP → Priority) + Ridge/Lasso regression, all **leakage-free** |
| **3 · Prescriptive** | *What to do* | K-Prototypes segments · Apriori service bundles · expected-value lead ranking · pricing tiers |
| **4 · Business Recommendations** | *So what* | Data sufficiency · collection plan · model synthesis · real-life monitoring & tuning (managerial) |

Every section follows the same structure: **🪜 step-by-step (plain language) → 🧠 which models apply and why we chose one → 📊 a chart/table → 💡 a zero-jargon business insight.**

## A note on honesty (important for the defence)

The dataset is **synthetic**, and the target labels (High Intent, High WTP,
Priority) were **derived by thresholding the survey features** during
generation. That is *target leakage*. This app therefore reports predictive
performance on a **leakage-free feature set** and explicitly **demonstrates the
trap** (accuracy jumps to ~100% the moment the label's source feature is added
back). `Priority ≈ High_Intent AND High_WTP` (≈99% of rows) — which is why the
targets form a **chain** and Classifier Chains is the right model.

---

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dataset ships **bundled** in the repo — no upload needed. The app finds
`BridgeCompliance_Preprocessed_Dataset.xlsx` whether it sits at the repo root,
in a `data/` folder, or anywhere in the project.

## Deploy on Streamlit Community Cloud

1. Create a **new GitHub repo** and upload **all the files in this folder** (they
   are all flat — select them and drag them in together).
2. Go to <https://share.streamlit.io> → **Create app** → **Deploy from GitHub**.
3. Pick your repo, branch `main`, **Main file path: `app.py`** → **Deploy**.

## Files

```
app.py                                   # Streamlit UI — the 4 tabs
analysis.py                              # Pure ML/analytics logic (runs standalone)
requirements.txt
README.md
.gitignore
BridgeCompliance_Preprocessed_Dataset.xlsx   # the bundled dataset (at root)
```

## Methodology references

Read et al. (2011), *Machine Learning* 85(3) — Classifier Chains · Huang (1998) —
K-Prototypes · Rousseeuw (1987) — Silhouette · Agrawal & Srikant (1994) — Apriori
· James et al. (2013), *ISLR* — cross-validation · Cawley & Talbot (2010), *JMLR* —
nested CV / model-selection bias · Elkan (2001) — cost-sensitive learning.
