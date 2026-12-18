<div align="center">

# Telecom Customer Churn & Retention ROI

### Predicting 31–60 day subscriber defection and turning churn risk into profitable retention decisions

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-02569B)](https://lightgbm.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Pipeline-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GCI World 2026](https://img.shields.io/badge/GCI_World_2026-University_of_Tokyo-1E3A8A.svg)](https://edu.omnicamp.us/en/courses/170/)

**[Executive Analysis](#-key-findings)** · **[Model Results](#-model-performance)** · **[ROI Strategy](#-retention-roi)** · **[Run the Project](#-quick-start)** · **[View the Slides](presentation/Binyameen_GCI_Final_Proposal.pptx)**

</div>

---

## 📌 Project at a Glance

Company A has a **49.56% baseline churn rate** across 100,000 subscriber accounts. This proof of concept combines a leak-free **LightGBM classification pipeline** with value-weighted risk ranking to identify high-risk accounts and allocate a limited retention budget where it creates the greatest return.

<div align="center">

| | | | |
|:---:|:---:|:---:|:---:|
| **49.56%**<br>Baseline churn | **0.6982**<br>LightGBM ROC-AUC | **73.9%**<br>Top-20% precision | **393.0%**<br>Strategy B simulated ROI |
| **100,000**<br>subscriber accounts | **204**<br>model features | **$1.176M**<br>net annual revenue lift | **$299.1K**<br>campaign budget |

</div>

> **Recommended action:** Target approximately 10,000 high-risk subscribers in the top 50% revenue segment with a $30 retention offer. The reproduced simulation estimates a **$1.176M net annual revenue lift** and **393.0% simulated ROI**.

---

## 🧭 Navigation

| Section | What you'll find |
|---|---|
| [Key Findings](#-key-findings) | High-value leakage, usage signals, and handset lifecycle insights |
| [Data Audit](#-data-and-audit) | Dataset structure, missing values, and preprocessing safeguards |
| [Methodology](#-methodology) | Training pipeline, feature engineering, and leakage controls |
| [Model Performance](#-model-performance) | ROC curves, confusion matrix, precision, and feature importance |
| [Retention ROI](#-retention-roi) | Strategy A vs. Strategy B and rollout recommendation |
| [Repository Structure](#-repository-map) | Where each project artifact lives |
| [Quick Start](#-quick-start) | Setup and execution instructions |

---

## 🎯 Key Findings

### 1. Revenue leakage is concentrated

The top 25% spending tier contains 24,910 accounts and accounts for approximately **48.4% of total monthly revenue lost to churn**.

| Spending tier | Accounts | Churn rate | Monthly revenue lost |
|:---|---:|---:|---:|
| Tier 1 — Low | 24,921 | 52.65% | $316,672.75 |
| Tier 2 — Mid-low | 24,901 | 47.70% | $466,667.92 |
| Tier 3 — Mid-high | 24,911 | 49.01% | $697,653.22 |
| **Tier 4 — Top 25%** | **24,910** | **48.61%** | **$1,389,801.63** |

<p align="center">
  <img src="reports/figures/eda_1_revenue_at_risk.png"
       alt="Monthly revenue lost to churn across customer spending tiers"
       width="90%">
</p>

### 2. Usage contraction is an early warning sign

Subscribers with more than 50 call minutes of usage contraction churn at **52.3%**, compared with **45.8%** for growing users. Another 13,718 accounts experienced revenue decline and should be included in an early-warning workflow.

<p align="center">
  <img src="reports/figures/eda_2_usage_drop_churn.png"
       alt="Churn rate by change in call minutes"
       width="90%">
</p>

### 3. Aging handsets increase attrition

Churn rises as equipment age increases:

| Equipment age | Churn rate | Lift vs. 0–6 months |
|---|---:|---:|
| 0–6 months | 41.8% | Baseline |
| 6–12 months | 47.0% | +5.2 pts |
| 12–18 months | 53.7% | +11.9 pts |
| 24+ months | 57.9% | +16.1 pts |

<p align="center">
  <img src="reports/figures/eda_3_equipment_age_churn.png"
       alt="Churn rate by handset age"
       width="90%">
</p>

> **Commercial implication:** A generic discount is not the best default. Usage decline, billing decline, and handset age can inform targeted credit or upgrade offers.

---

## 📊 Data and Audit

| Item | Detail |
|---|---|
| Source tables | `Client.csv` and `Record.csv` |
| Client table | 100,000 rows × 50 columns |
| Record table | 100,000 rows × 51 columns |
| Merge | One-to-one inner join on `Customer_ID` |
| Merged shape | 100,000 rows × 100 columns |
| Target | `churn = 0`: 50,438 retained · `churn = 1`: 49,562 churned |
| Missing values | 43 of 100 columns contain missing data |

The raw subscriber CSVs are intentionally excluded from GitHub. Place `Client.csv` and `Record.csv` in `data/raw/` before executing the notebook.

<details>
<summary><strong>Highest-missing fields and preprocessing</strong></summary>

| Column | Missing | Handling |
|---|---:|---|
| `numbcars` | 49.37% | Dropped |
| `dwllsize` | 38.31% | Dropped |
| `HHstatin` | 37.92% | Dropped |
| `ownrent` | 33.71% | Dropped |
| `dwlltype` | 31.91% | Dropped |
| `lor` | 30.19% | Dropped |
| Remaining numeric fields | 25.44% or less | Training-fold median |
| Remaining categorical fields | When present | Explicit `"Unknown"` category |

See [the data dictionary and audit notes](docs/data_dictionary_notes.md) for the complete 43-column report and unit-scaling caveats.

</details>

---

## ⚙️ Methodology

```mermaid
flowchart LR
    A[Client.csv<br/>50 columns] --> C[One-to-One Merge<br/>on Customer_ID]
    B[Record.csv<br/>51 columns] --> C
    C --> D[Stratified 80/20 Split]
    D --> E[Train-Only Imputation<br/>and Encoding]
    E --> F[Domain Feature Engineering]
    F --> G[Logistic Regression<br/>Baseline]
    F --> H[LightGBM<br/>Primary Model]
    H --> I[Top-20% Risk Ranking]
    I --> J[Value-Weighted<br/>ROI Simulation]
```

### Leakage controls

1. **Split before transformation** — 80,000 training rows and 20,000 test rows.
2. **Fit preprocessing on training data only** — no test-fold leakage.
3. **Clean invalid handset ages** — negative `eqpdays` values become missing.
4. **Engineer features consistently** — five domain features expand the model to 204 features.

| Engineered feature | What it represents |
|---|---|
| `mou_drop_ratio` | Call-minute contraction relative to baseline usage |
| `rev_drop_ratio` | Billing contraction relative to baseline revenue |
| `overage_share` | Overage charges as a share of monthly revenue |
| `eqp_tenure_ratio` | Handset age relative to customer tenure |
| `network_fail_rate` | Dropped or blocked calls relative to attempted calls |

---

## 📈 Model Performance

LightGBM outperforms the logistic regression baseline on the unseen test set.

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 59.59% | 0.6308 | 59.24% | 59.19% | 0.5921 |
| **LightGBM** | **63.88%** | **0.6982** | **63.42%** | **64.04%** | **0.6373** |
| Improvement | +4.29 pts | +0.0674 | +4.18 pts | +4.85 pts | +0.0452 |

<div align="center">
  <img src="reports/figures/model_1_roc_comparison.png"
       alt="ROC curve comparison"
       width="49%">
  <img src="reports/figures/model_2_confusion_matrix.png"
       alt="LightGBM confusion matrix"
       width="49%">
</div>

### Confusion matrix

| Actual class | Predicted retain | Predicted churn |
|---|---:|---:|
| Retained | 6,427 | 3,661 |
| Churned | 3,564 | 6,348 |

Ranking customers by predicted probability rather than using a fixed cutoff produced **73.9% precision** in the top 20% risk segment, representing a **1.49× lift** over the 49.56% random baseline.

<p align="center">
  <img src="reports/figures/model_3_feature_importance.png"
       alt="Top LightGBM feature importances"
       width="82%">
</p>

---

## 💰 Retention ROI

The final simulation compares broad risk targeting with value-weighted targeting across the full 100,000-account base.

| Metric | Strategy A — All-base top 20% | Strategy B — High-value top 20% |
|---|---:|---:|
| Eligible pool | 100,000 accounts | Top 50% spenders |
| Targeted subscribers | 20,000 | 9,970 |
| True churners found | 14,785 | 7,175 |
| Precision | 73.9% | 72.0% |
| Average churner ARPU | $55.36/month | $85.64/month |
| Saved customers | 2,957 | 1,435 |
| Gross 12-month revenue saved | $1,964,456 | $1,474,645 |
| Campaign cost | $600,000 | $299,100 |
| **Net annual revenue lift** | **$1,364,456** | **$1,175,545** |
| **Simulated annual ROI** | **227.4%** | **393.0%** |

<p align="center">
  <img src="reports/figures/proposal_roi_comparison.png"
       alt="Retention strategy ROI comparison"
       width="88%">
</p>

### Recommendation

**Deploy Strategy B** for the initial controlled rollout.

- It requires approximately half the upfront campaign budget.
- It concentrates outreach on subscribers with stronger recurring revenue.
- It produces $3.93 in net revenue per $1 spent.
- Its 20% save rate remains a planning assumption, not a measured causal uplift.

> The correct pilot gate is incremental saved customers against a holdout control—not a return estimate based on model predictions alone.

---

## 🗺️ Rollout Plan

| Phase | Timeline | Action | Gate metric |
|---|---|---|---|
| Controlled pilot | Months 1–2 | Split high-risk accounts into treatment and holdout groups; test $30 credits or handset upgrades | Verify 15–20% incremental save rate |
| CRM integration | Months 3–4 | Automate monthly scoring and route priority alerts to retention teams | Fulfillment SLA and pipeline reliability |
| Quarterly optimization | Months 5–6 | Scale to approximately 10,000 high-value accounts; retrain and tailor offers | Net revenue against the $1.176M target |

---

## 🗂️ Repository Map

```text
telecom-churn-roi-lightgbm/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── .vscode/
│   └── settings.json
├── data/
│   ├── raw/                         # Client.csv + Record.csv stay local
│   └── processed/                   # Optional intermediate outputs
├── notebooks/
│   └── telecom_churn_poc_gci.ipynb
├── presentation/
│   └── Binyameen_GCI_Final_Proposal.pptx
├── reports/
│   └── figures/
├── src/
│   └── extract_charts.py
└── docs/
    └── data_dictionary_notes.md
```

---

## 🚀 Quick Start

### 1. Clone and open

```bash
git clone https://github.com/binz1486/telecom-churn-roi-lightgbm.git
cd telecom-churn-roi-lightgbm
code .
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Add the data and run

Place `Client.csv` and `Record.csv` inside `data/raw/`.

Open `notebooks/telecom_churn_poc_gci.ipynb` in VS Code, select the `.venv` kernel, and choose **Run All**. The notebook regenerates all seven charts in `reports/figures/`.

### 4. Refresh charts from the presentation

```bash
python src/extract_charts.py
```

---

## ⚠️ Assumptions and Governance

- ROI is based on gross monthly ARPU multiplied by 12, not contribution margin.
- The 20% save rate is a benchmark and should be replaced with measured incremental lift.
- The holdout is cross-sectional rather than a temporal out-of-time test.
- Probability calibration should be reviewed before production deployment.
- Raw subscriber data must remain excluded from version control.
- Any production decision should include privacy, fairness, and regulatory review.

---

## 📚 References

1. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
2. Reichheld, F. F., & Sasser, W. E. (1990). *Zero Defections: Quality Comes to Services*. Harvard Business Review.
3. Reichheld, F. F., & Schefter, P. (2000). *E-Loyalty: Your Secret Weapon on the Web*. Harvard Business Review.
4. Gallo, A. (2014). *The Value of Keeping the Right Customers*. Harvard Business Review.
5. GSMA Intelligence. *The Mobile Economy Industry Reports*.
6. GCI World 2026 September Data Science & Machine Learning Program. [Omnicampus course portal](https://edu.omnicamp.us/en/courses/170/).

---

## 👤 Author

**Binyameen**

- GitHub: [@binz1486](https://github.com/binz1486)
- ORCID: [0009-0009-6395-063X](https://orcid.org/0009-0009-6395-063X)
- Program: BS Computer Science, University of Narowal · GCI World 2026 September Participant

If this work is referenced in an academic or professional report, cite it using [CITATION.cff](CITATION.cff).
