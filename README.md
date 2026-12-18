<div align="center">
Telecom Customer Churn Prediction & Retention ROI Proof of Concept
Predicting 31–60 Day Subscriber Defection Across 100,000 Telecom Accounts & Optimizing Retention Spend with LightGBM
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-02569B?logo=scikit-learn&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Pipeline-Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Program](https://img.shields.io/badge/GCI_World_2026-University_of_Tokyo-1E3A8A.svg)
Executive Summary •
Key Insights •
Pipeline & Architecture •
Model Performance •
ROI Simulation •
Quick Start
</div>
---
📌 Executive Summary
Company A faces a 49.56% baseline churn rate across 100,000 subscriber accounts (49,562 churned vs. 50,438 retained) without an internal machine learning pipeline to separate high-value revenue leakage from low-margin attrition. Treating every customer equally wastes retention discounts on satisfied users and low-ARPU accounts.
This Proof of Concept (PoC)—developed as the final assignment for the GCI World 2026 September Data Science & Machine Learning Program (University of Tokyo, Japan)—delivers a leak-free LightGBM risk-ranking pipeline paired with a budget-constrained ROI simulation.
Headline Results at a Glance
KPI	Result	Business Context
Baseline Churn Rate	49.56%	49,562 churned accounts out of 100,000 total subscribers
Tier 4 Monthly Revenue at Risk	$1.39M / mo	Top 25% spenders (`≥$70.75/mo`) lose $16.68M/yr (4.4× Tier 1 loss)
LightGBM Hold-Out ROC-AUC	0.6982	Outperforms Logistic Regression baseline (0.6308) by +0.0674
Top-20% Risk-Ranking Precision	73.9%	1.49× lift over the 49.56% random baseline
Proposed Strategy B Net Annual Lift	$1.175M / yr	$1,175,544.74 net gain on a $299,100 campaign budget
Proposed Strategy B Simulated ROI	393.0%	1.73× higher capital efficiency than All-Base Top 20% (227.4% ROI)
> **Bottom Line:** Targeting the **top 20% churn-risk subscribers within the top 50% monthly spenders** (9,970 accounts) with a **$30 retention offer** unlocks a reproduced **$1.176M net annual revenue lift (393.0% ROI)** at **approximately half the budget** ($299,100 vs. $600,000) of untargeted top-risk outreach.
---
📑 Table of Contents
Business Problem & Objectives
Dataset Overview & Audit
Key Exploratory Insights
Methodology & Leak-Free Pipeline
Model Evaluation & Lift Analysis
Retention Strategy & ROI Comparison
Phased Rollout Roadmap
Assumptions, Limitations & Governance
Repository Structure
Quick Start
References
Author & Citation
---
🎯 Business Problem & Objectives
Telecom customer acquisition typically costs 5×–25× more than retaining an existing subscriber (Gallo, 2014). With nearly half of its customer base churning, Company A needed to answer two concrete operational questions:
Who is most likely to churn in the next 31–60 days? Build an interpretable, leak-free predictive model using billing, call-quality, and handset telemetry.
Where should a limited retention budget be spent? Compare broad risk targeting against value-weighted targeting using net annualized return on investment (ROI).
---
🗂️ Dataset Overview & Audit
Source: GCI World 2026 September Final Assignment (`Client.csv` and `Record.csv`, omitted from this repository per course data-sharing guidelines).
Integration: 1:1 inner join on `Customer_ID`
`Client.csv`: `100,000 rows × 50 columns`
`Record.csv`: `100,000 rows × 51 columns`
Merged Table: `100,000 rows × 100 columns` (`69 float64`, `10 int64`, `21 object` — 98 raw predictors + `Customer_ID` + binary target `churn`).
Target Balance: `0` missing labels | `churn = 0`: 50,438 (50.44%) | `churn = 1`: 49,562 (49.56%).
Missingness Profile: 43 of 100 columns contain missing values. Highest missingness occurs in demographic/household attributes:
Column	Missing %	Type	Handling Strategy
`numbcars`	49.37%	Numeric	Median / indicator imputation (fit on train only)
`dwllsize`	38.31%	Categorical	Explicit `"Missing"` category (fit on train only)
`HHstatin`	37.92%	Categorical	Explicit `"Missing"` category (fit on train only)
`ownrent`	33.71%	Categorical	Explicit `"Missing"` category (fit on train only)
`dwlltype`	31.91%	Categorical	Explicit `"Missing"` category (fit on train only)
`lor`	30.19%	Numeric	Median / indicator imputation (fit on train only)
> **Data Dictionary Note (`change_rev` & `change_mou`):** Although standard documentation labels these fields as *percentage changes* vs. the prior 3-month average, spot-checking raw records indicates exact cent- and minute-level differences (e.g., `rev_Mean = 23.9975`, `change_rev = -18.9975` → `5.00`). See `docs/data_dictionary_notes.md` for full verification details before interpreting threshold labels literally.
---
🔍 Key Exploratory Insights
1. High-Value Revenue Leakage Is Heavily Concentrated
Segmenting the 99,643 subscribers with non-missing `rev_Mean` into `pd.qcut` spending quartiles reveals that attrition cost is heavily skewed toward top spenders:
Spending Tier	Accounts	Churn Rate	Monthly Revenue Lost	Share of Total Loss
Tier 1 (Low Spend)	24,921	52.65%	$316,672.75 ($0.32M)	11.0%
Tier 2 (Mid-Low Spend)	24,901	47.70%	$466,667.92 ($0.47M)	16.3%
Tier 3 (Mid-High Spend)	24,911	49.01%	$697,653.22 ($0.70M)	24.3%
Tier 4 (Top 25%, ≥$70.75/mo)	24,910	48.61%	$1,389,801.63 ($1.39M)	48.4%
Top 25% cutoff: `$70.75/mo` (`rev_Mean >= 70.75` yields `$1,389,943.13/mo` or `$16.68M/yr`, a minor `$141.50/mo` boundary-tie difference vs. `pd.qcut`).
4.4× Concentration Ratio: Tier 4 alone loses 4.4× more monthly revenue than Tier 1 (`$1.39M` vs. `$0.32M`) and accounts for nearly half (48.4%) of all `$2.87M/mo` churn loss.
<p align="center">
  <img src="reports/figures/eda_1_revenue_at_risk.png" alt="Monthly Revenue at Risk by Spending Tier" width="85%"/>
  <br>
  <em>Figure 1: Monthly revenue lost to churn across spending quartiles (Tier 4 accounts for 48.4% of total revenue leakage).</em>
</p>
2. Early Usage & Billing Slowdowns Precede Silent Churn
Subscribers with sharp drops in call minutes (`change_mou < -50`) churn at 52.3% vs. 45.8% for growing users (+6.5 percentage points).
13,718 subscribers (13.72%) exhibit `change_rev < -20` and churn at 52.18%.
<p align="center">
  <img src="reports/figures/eda_2_usage_drop_churn.png" alt="Churn Rate by Change in Call Minutes" width="85%"/>
  <br>
  <em>Figure 2: Behavioral churn signal — sharp drops in monthly call minutes precede higher cancellation rates.</em>
</p>
3. Aging Handsets Drive Switching Friction (+16.1 pts)
Churn rises monotonically with device age (`eqpdays`):
Handset Age Band	Churn Rate	Lift vs. 0–6 Months
0–6 months	41.8%	Baseline
6–12 months	47.0%	+5.2 pts
12–18 months	53.7%	+11.9 pts
24+ months	57.9%	+16.1 pts
> **Actionable Insight:** Pairing retention budgets with **device upgrade vouchers** directly targets one of the strongest structural churn drivers rather than issuing generic cash rebates.
<p align="center">
  <img src="reports/figures/eda_3_equipment_age_churn.png" alt="Churn Rate by Equipment Age" width="85%"/>
  <br>
  <em>Figure 3: Monotonic rise in churn rate as handset age increases beyond 12 and 24 months.</em>
</p>
---
⚙️ Methodology & Leak-Free Pipeline
```mermaid
flowchart LR
    A[Client.csv<br/>100K × 50] --> C[1:1 Inner Join<br/>on Customer_ID]
    B[Record.csv<br/>100K × 51] --> C
    C --> D[Stratified 80/20 Split<br/>80K Train / 20K Test]
    D --> E[Train-Only Imputation<br/>& Encoding]
    E --> F[Feature Engineering<br/>100 cols → 204 features]
    F --> G[Model Training<br/>LogReg vs. LightGBM]
    G --> H[Top-20% Risk Ranking<br/>& Value Segmentation]
    H --> I[ROI Simulation<br/>Strategy A vs. Strategy B]
```
Leak-Free 4-Step Engineering Workflow
Unify Tables: 1:1 inner join of `Record.csv` and `Client.csv` on `Customer_ID` (`100,000 × 100`).
Prune Noise: Remove identifier and unusable columns prior to training.
Split First: Perform a stratified 80/20 train-test split (`80,000` train / `20,000` hold-out test: `9,912` churners and `10,088` retained).
Safe Transformations: Fit all imputers, scalers, and encoders strictly on the training fold to prevent data leakage.
5 Domain-Engineered Features (100 columns → 204 model features)
Engineered Feature	Business Signal Captured
`mou_drop_ratio`	Slowdown in call minutes relative to the customer's 3-month baseline
`rev_drop_ratio`	Relative monthly billing contraction prior to formal cancellation
`overage_share`	Share of total monthly bill caused by unexpected overage fees ("bill shock")
`eqp_tenure_ratio`	Handset age relative to customer tenure (flags loyal users on outdated devices)
`network_fail_rate`	Proportion of placed calls dropped or blocked by the network
---
📊 Model Evaluation & Lift Analysis
Baseline vs. Proposed Model (Unseen Hold-Out Test Set, `n = 20,000`)
Model	Accuracy	ROC-AUC	Precision	Recall	F1-Score
Logistic Regression (Baseline)	59.59%	0.6308	59.24%	59.19%	0.5921
LightGBM Classifier (Proposed)	63.88%	0.6982	63.42%	64.04%	0.6373
Improvement (vs. Baseline)	+4.29 pts	+0.0674	+4.18 pts	+4.85 pts	+0.0452
Confusion Matrix at Default `0.50` Threshold (LightGBM, `n = 20,000`)
	Predicted Retain (`0`)	Predicted Churn (`1`)	Total Actual
Actual Retain (`0`)	TN: 6,427 (63.71% specificity)	FP: 3,661	10,088
Actual Churn (`1`)	FN: 3,564	TP: 6,348 (64.04% recall)	9,912
Total Predicted	9,991	10,009	20,000
Why Top-20% Risk Ranking Beats a Fixed Cutoff
Retention teams operate under fixed budgets rather than contacting half of the subscriber base. Ranking subscribers by predicted churn probability and targeting only the Top 20% highest-risk tier raises precision from 63.42% → 73.9%—a 1.49× lift over the 49.56% random baseline.
<p align="center">
  <img src="reports/figures/model_1_roc_comparison.png" alt="Logistic Regression vs LightGBM ROC Curves" width="48%"/>
  <img src="reports/figures/model_2_confusion_matrix.png" alt="LightGBM Confusion Matrix" width="48%"/>
  <br>
  <em>Figure 4: Model benchmark comparison (left) and LightGBM confusion matrix / Top-20% precision lift (right). Export from Slides 9–10 into <code>reports/figures/</code>.</em>
</p>
<p align="center">
  <img src="reports/figures/model_3_feature_importance.png" alt="LightGBM Feature Importance" width="80%"/>
  <br>
  <em>Figure 5: Top LightGBM churn drivers. Export from Slide 11 into <code>reports/figures/</code>.</em>
</p>
---
💰 Retention Strategy & ROI Comparison
Scaled to the full 100,000-subscriber base under conservative benchmark assumptions:
Incentive Cost: $30 / targeted subscriber (applied to all contacted users, including false positives)
Incremental Save Rate: 20% of contacted true churners
Post-Save Retention Window: 12 months of gross ARPU
Metric	Strategy A: All-Base Top 20%	Strategy B (Proposed): High-Value Top 20%
Eligible Pool	All subscribers (100,000)	Top 50% spenders — Tiers 3 & 4 (~50,000)
Targeted Subscribers	20,000	9,970
Precision / True Churners Caught	73.9% (14,785)	72.0% (7,175)
Avg. Churner Monthly ARPU	$55.36 / mo	$85.64 / mo
Saved Customers (20% Lift)	2,957	1,435
Gross 12-Month Revenue Saved	$1,964,456 ($1.96M)	$1,474,645 ($1.47M)
Campaign Cost ($30/user)	$600,000	$299,100
Net Annual Revenue Lift	$1,364,456 ($1.36M)	$1,175,545 ($1.176M)
Simulated Annualized ROI	227.4%	393.0%
Strategic Recommendation: Deploy Strategy B
1.73× Capital Efficiency: Strategy B generates $3.93 net revenue per $1 spent vs. $2.27 for Strategy A.
Approximately 50% Lower Upfront Risk: Requires $299,100 instead of $600,000, freeing capital for product/network improvements.
Note on Tier 4 vs. Tiers 3 & 4: EDA highlights Tier 4 (Top 25%, `≥$70.75/mo`) as the steepest loss concentration, while Strategy B expands eligibility to Tiers 3 & 4 (Top 50%) so a Top-20% risk slice still yields a meaningful ~10,000-account campaign.
<p align="center">
  <img src="reports/figures/proposal_roi_comparison.png" alt="Strategy A vs Strategy B ROI Comparison" width="85%"/>
  <br>
  <em>Figure 6: Annualized net revenue lift vs. campaign ROI comparing Strategy A and Strategy B. Export from Slide 12 into <code>reports/figures/</code>.</em>
</p>
---
🗺️ Phased Rollout Roadmap
Phase	Timeline	Scope & Action	Gate Metric / KPI
1. Controlled A/B Pilot	Months 1–2	Score high-value accounts; split top risk tier into 2,000 treatment vs. 500 holdout control. Offer $30 upgrade vouchers or loyalty credits via SMS/app.	Verify ≥15–20% incremental save rate before full scale
2. CRM & Billing Integration	Months 3–4	Automate monthly batch scoring from billing & network telemetry; route risk alerts directly to CRM retention queues.	99% pipeline reliability & offer fulfillment SLA
3. Full Scale & Optimization	Months 5–6	Expand to approximately 10,000 high-value at-risk accounts (~$299K annual run-rate); retrain LightGBM quarterly and tailor offers by driver segment.	Cumulative net revenue saved vs. $1.176M target
---
⚠️ Assumptions, Limitations & Governance
Revenue-Based (Not Margin-Adjusted) ROI: Annual lift is modeled using gross monthly ARPU × 12. Production investment cases should multiply ARPU by Company A's contribution margin (post-COGS/taxes/service cost) and monitor retention decay beyond month 12.
Unvalidated Causal Uplift: The 20% save rate is a planning benchmark, not a measured causal lift. Uplift modeling combined with the Phase 1 A/B holdout is required to separate persuadables from sure things and lost causes.
Cross-Sectional Snapshot: Model validation uses a stratified hold-out split rather than out-of-time temporal evaluation. Probability calibration (e.g., isotonic/Platt scaling) should be checked prior to live threshold deployment.
Data Privacy & Compliance: Raw subscriber CSVs (`Client.csv`, `Record.csv`) are excluded from this repository via `.gitignore` in accordance with course data-use policies.
---
📁 Repository Structure
```text
telecom-churn-roi-lightgbm/
├── README.md                          # Project overview, insights, model, ROI, setup
├── LICENSE                            # MIT License (code & docs only; excludes raw data)
├── CITATION.cff                       # Structured academic citation metadata
├── requirements.txt                   # Minimum Python dependencies
├── .gitignore                         # Blocks CSVs, checkpoints, models, and OS files
├── .vscode/settings.json              # Opens notebooks from the workspace root
├── data/
│   ├── raw/                           # Place Client.csv & Record.csv locally (gitignored)
│   │   └── .gitkeep
│   └── processed/                     # Intermediate artifacts (gitignored)
│       └── .gitkeep
├── notebooks/
│   └── telecom_churn_poc_gci.ipynb    # Reproducible end-to-end PoC notebook
├── presentation/
│   └── Binyameen_GCI_Final_Proposal.pptx  # Final executive slide deck
├── reports/
│   └── figures/                       # Charts extracted from the proposal deck
│       ├── eda_1_revenue_at_risk.png
│       ├── eda_2_usage_drop_churn.png
│       ├── eda_3_equipment_age_churn.png
│       ├── model_1_roc_comparison.png
│       ├── model_2_confusion_matrix.png
│       ├── model_3_feature_importance.png
│       └── proposal_roi_comparison.png
├── src/
│   └── extract_charts.py              # Refreshes figures from the PowerPoint deck
└── docs/
    └── data_dictionary_notes.md       # Missing-value audit and unit-scaling notes
```
---
🚀 Quick Start
1. Clone the repository
```bash
git clone https://github.com/binz1486/telecom-churn-roi-lightgbm.git
cd telecom-churn-roi-lightgbm
```
2. Create a virtual environment & install dependencies
```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
code .
```
3. Place `Client.csv` and `Record.csv` from the GCI World 2026 course portal in
   `data/raw/`. Open `notebooks/telecom_churn_poc_gci.ipynb` in VS Code, select
   the `.venv` Python kernel, and choose **Run All**. The seven charts will be
   generated in `reports/figures/`.

To re-extract the original slide images after editing the PowerPoint, run:
```bash
python src/extract_charts.py
```
---
📚 References
Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS 2017), pp. 3146–3154.
Reichheld, F. F., & Sasser, W. E. (1990). Zero Defections: Quality Comes to Services. Harvard Business Review, 68(5), 105–111. (25%–85% profit lift from reducing defections by 5 percentage points.)
Reichheld, F. F., & Schefter, P. (2000). E-Loyalty: Your Secret Weapon on the Web. Harvard Business Review, 78(4), 105–113. (25%–95% profit increase framing.)
Gallo, A. (2014). The Value of Keeping the Right Customers. Harvard Business Review. (5×–25× acquisition vs. retention cost range.)
GSMA Intelligence. The Mobile Economy Industry Reports.
GCI World 2026 September Data Science & Machine Learning Program. Omnicampus Course Portal: https://edu.omnicamp.us/en/courses/170/
---
👤 Author & Citation
Binyameen
GitHub: @binz1486
ORCID: 0009-0009-6395-063X
Program: BS Computer Science, University of Narowal | GCI World 2026 September Participant (University of Tokyo)
If you reference this project, please use GitHub's "Cite this repository" button (powered by `CITATION.cff`) or:
```bibtex
@software{binyameen_2026_telecom_churn_roi,
  author       = {Binyameen},
  title        = {Telecom Customer Churn Prediction \& Retention ROI Proof of Concept},
  year         = {2026},
  url          = {https://github.com/binz1486/telecom-churn-roi-lightgbm},
  license      = {MIT}
}
```
