# Telecom Customer Churn Prediction & Retention ROI Proof of Concept

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Program](https://img.shields.io/badge/GCI_World_2026-University_of_Tokyo-informational.svg)](https://edu.omnicamp.us/en/courses/170/)

End-to-end machine learning Proof of Concept (PoC) predicting subscriber churn across **100,000 telecom accounts** and comparing two budget-constrained retention strategies by simulated annualized return on investment (**ROI**). Developed as the final assignment project for the **GCI World 2026 September** Data Science & Machine Learning Program (University of Tokyo, Japan).

**Headline Result:** Targeting the **top 20% churn-risk subscribers within the top 50% monthly spenders** (10,000 accounts) with a \$30 retention offer unlocks a simulated **\$1.17M net annual revenue lift (389.7% ROI)** at **half the campaign budget** (\$300K vs. \$600K) of untargeted top-risk outreach (224.8% ROI).

---

## Table of Contents

- [Business Problem](#business-problem)
- [Dataset Overview](#dataset-overview)
- [Key Exploratory Insights](#key-exploratory-insights)
- [Methodology & Feature Engineering](#methodology--feature-engineering)
- [Model Evaluation](#model-evaluation)
- [Retention Strategy & ROI Comparison](#retention-strategy--roi-comparison)
- [Phased Rollout Plan](#phased-rollout-plan)
- [Assumptions & Limitations](#assumptions--limitations)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [References](#references)
- [Author](#author)

---

## Business Problem

Company A faces a **49.56% overall churn rate** across 100,000 subscribers (49,562 churned vs. 50,438 retained) without an internal ML pipeline separating low-margin attrition from high-value revenue leakage. Treating every account equally wastes retention discounts on satisfied customers and low-ARPU subscribers.

**PoC Objective:** Rank active subscribers by 31–60 day churn risk using billing, call-quality, and handset telemetry—then allocate a limited retention budget where net revenue saved per dollar spent is highest.

---

## Dataset Overview

- **Source:** GCI World 2026 September Final Assignment dataset (`Client.csv` and `Record.csv`, *not redistributed in this repository*).
- **Integration:** 1:1 inner join on `Customer_ID` → **100,000 rows × 100 columns** (`69 float64`, `10 int64`, `21 object`; 98 raw predictors + `Customer_ID` + binary target `churn`).
- **Target Balance:** 0 missing labels; `churn = 0` (50,438 | 50.44%), `churn = 1` (49,562 | 49.56%).
- **Missingness Audit:** 43 of 100 columns contain missing values (highest: `numbcars` at 49.37%, `dwllsize` at 38.31%, `HHstatin` at 37.92%, `ownrent` at 33.71%, `dwlltype` at 31.91%, `lor` at 30.19%).

> **Data Dictionary Note:** While standard dataset documentation labels `change_rev` and `change_mou` as percentage changes vs. the 3-month average, spot-checking raw records indicates exact cent- and minute-level differences (e.g., `rev_Mean = 23.9975`, `change_rev = -18.9975`). Verify unit scaling in `docs/data_dictionary_notes.md` before interpreting threshold labels literally.

---

## Key Exploratory Insights

### 1. High-Value Revenue Leakage Is Heavily Concentrated
Monthly revenue loss across `pd.qcut` spending quartiles (99,643 accounts with non-missing `rev_Mean`):

| Spending Tier | Customers | Churn Rate | Monthly Revenue Lost |
| :--- | :---: | :---: | :---: |
| Tier 1 (Low) | 24,921 | 52.65% | \$316,672.75 (\$0.32M) |
| Tier 2 (Mid-Low) | 24,901 | 47.70% | \$466,667.92 (\$0.47M) |
| Tier 3 (Mid-High) | 24,911 | 49.01% | \$697,653.22 (\$0.70M) |
| **Tier 4 (Top 25%, ≥\$70.75/mo)** | **24,910** | **48.61%** | **\$1,389,801.63 (\$1.39M)** |

- **Top 25% cutoff:** `$70.75/mo` (`rev_Mean >= 70.75` yields `$1,389,943.13/mo` / `$16.68M/yr`, a \$141.50/mo boundary-tie gap vs. `qcut`).
- Tier 4 accounts alone represent **4.4× the monthly revenue loss** of Tier 1 and **48.4% of total monthly churn loss** across all four tiers (\$2.87M/mo).

![Revenue at Risk by Tier](reports/figures/eda_1_revenue_at_risk.png)

### 2. Early Usage & Billing Slowdowns Signal Silent Churn
- Subscribers with sharp drops in call minutes (`change_mou < -50`) churn at **52.3%** vs. **45.8%** for growing users (+6.5 percentage points).
- **13,718 subscribers (13.72%)** exhibit `change_rev < -20` and churn at **52.18%**.

![Usage Drop vs Churn](reports/figures/eda_2_usage_drop_churn.png)

### 3. Aging Handsets Drive Switching Friction
- Churn rises **+16.1 percentage points** with handset age (`eqpdays`): from **41.8%** (0–6 months) and **47.0%** (6–12 months) to **53.7%** (12–18 months) and **57.9%** (24+ months).
- *Practical implication:* Tying retention offers to **device upgrade vouchers** addresses a primary structural churn driver rather than handing out generic cash rebates.

![Equipment Age vs Churn](reports/figures/eda_3_equipment_age_churn.png)

---

## Methodology & Feature Engineering

### Leak-Free 4-Step Pipeline
1. **Unify Tables:** 1:1 inner join of `Record.csv` and `Client.csv` on `Customer_ID`.
2. **Prune Noise:** Drop identifier / unusable columns prior to modeling.
3. **Split First:** Stratified **80/20 train-test split** (80,000 train / 20,000 unseen test; 9,912 churners and 10,088 retained in test).
4. **Safe Imputation & Encoding:** Fit imputers and encoders inside the training pipeline only to prevent target/data leakage.

### 5 Domain-Engineered Signals (100 columns → 204 model features)
| Feature | Business Signal |
| :--- | :--- |
| `mou_drop_ratio` | Slowdown in call minutes relative to the customer's 3-month baseline |
| `rev_drop_ratio` | Relative monthly billing contraction prior to formal cancellation |
| `overage_share` | Proportion of total bill driven by unexpected overage fees ("bill shock") |
| `eqp_tenure_ratio` | Handset age relative to customer tenure (flags loyal users on outdated devices) |
| `network_fail_rate` | Share of placed calls dropped or blocked by the network |

---

## Model Evaluation

### Baseline vs. Proposed Classifier (Hold-Out Test Set, n = 20,000)

| Model | Accuracy | ROC-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 59.59% | 0.6308 | 59.24% | 59.19% | 0.5921 |
| **LightGBM Classifier (Proposed)** | **63.88%** | **0.6982** | **63.42%** | **64.04%** | **0.6373** |

### Confusion Matrix at 0.50 Threshold (LightGBM, n = 20,000)
- **True Positives (Churners Caught):** 6,348 (64.04% recall)
- **True Negatives (Loyalists Spared):** 6,427 (63.71% specificity)
- **False Positives (False Alarms):** 3,661
- **False Negatives (Missed Churners):** 3,564

### Why Risk Ranking Beats a Fixed 0.50 Cutoff
Retention teams operate under fixed budget limits. Prioritizing only the **Top 20% highest-risk scores** raises precision from 63.42% to **73.9%** (**1.49× lift** over the 49.56% random baseline).

*(Export `model_comparison.png`, `confusion_matrix_lift.png`, and `feature_importance.png` from the presentation into `reports/figures/` to display them here.)*

---

## Retention Strategy & ROI Comparison

Scaled to the full **100,000-subscriber base**, assuming a **\$30/subscriber offer** (bill credit or handset upgrade voucher), **20% incremental save rate** among targeted true churners, and **12-month post-save retention**.

| Metric | Strategy A: All-Base Top 20% | Strategy B (Proposed): High-Value Top 20% |
| :--- | :---: | :---: |
| **Eligible Pool** | All subscribers (100,000) | Top 50% spenders (Tiers 3 & 4, ~50,000) |
| **Targeted Subscribers** | 20,000 | **10,000** |
| **Precision / True Churners** | 73.9% (14,775) | 71.6% (7,160) |
| **Avg. Churner Monthly ARPU** | \$54.95 / mo | **\$85.50 / mo** |
| **Saved Customers (20% Lift)** | 2,955 | 1,432 |
| **Gross 12-Month Revenue Saved** | \$1.95M (\$1,948,527) | \$1.47M (\$1,469,232) |
| **Campaign Budget (\$30/user)** | \$600,000 | **\$300,000** |
| **Net Annual Revenue Lift** | **\$1.35M (\$1,348,527)** | **\$1.17M (\$1,169,232)** |
| **Simulated Annualized ROI** | **224.8%** | **389.7%** |

**Takeaway:** While Strategy A produces a slightly higher raw dollar lift (+\$179K), **Strategy B delivers 1.73× higher capital efficiency (389.7% vs. 224.8% ROI)** and frees up \$300K in budget. *(Note: EDA spotlights Tier 4 [Top 25%] as the highest-loss concentration; Strategy B expands eligibility to Tiers 3 & 4 [Top 50%] to preserve campaign scale of 10,000 targeted accounts.)*

---

## Phased Rollout Plan

1. **Months 1–2 — Controlled A/B Pilot:** Score active high-value accounts; split top-risk tier into **2,000 treatment vs. 500 holdout control**. Deliver \$30 upgrade vouchers or loyalty credits via SMS/app. *Gate metric:* verify ≥15–20% incremental save rate before scaling.
2. **Months 3–4 — CRM & Billing Integration:** Automate monthly batch scoring from billing and network telemetry; route risk alerts directly to CRM queues. *Gate metric:* 99% pipeline reliability and offer fulfillment.
3. **Months 5–6 — Full Scale & Optimization:** Expand to all 10,000 high-value at-risk accounts (\$300K annual run-rate); retrain LightGBM quarterly and tailor offers by SHAP/driver segment. *Gate metric:* cumulative net revenue saved vs. \$1.17M target.

---

## Assumptions & Limitations

- **Revenue-Based (Not Margin-Adjusted) ROI:** Financial lift is modeled using **gross monthly ARPU × 12**. Production business cases should multiply ARPU by Company A's contribution margin (after COGS/taxes/service cost) and track post-month-12 retention decay.
- **Unvalidated Causal Uplift:** The 20% save rate is a conservative simulation benchmark rather than a measured causal effect. **Uplift modeling** combined with the Phase 1 A/B holdout is required to separate persuadables from "sure things" and "lost causes."
- **Static Snapshot & Class Calibration:** The model treats the dataset as a single cross-section without temporal out-of-time validation; probability calibration (e.g., isotonic/Platt scaling) should be checked before deploying exact cutoffs.
- **Data Privacy & Redistribution:** Raw CSV files are omitted from this repository in compliance with course dataset usage guidelines.

---

## Repository Structure

```text
telecom-churn-roi-lightgbm/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                  # Place Client.csv & Record.csv locally (gitignored)
│   └── processed/            # Cached intermediates (gitignored)
├── notebooks/
│   └── telecom_churn_poc_gci.ipynb
├── presentation/
│   └── Binyameen_GCI_Final_Proposal.pdf
├── reports/
│   └── figures/              # High-resolution charts (300 DPI)
└── docs/
    └── data_dictionary_notes.md
