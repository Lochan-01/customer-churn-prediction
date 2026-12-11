# Project 2: Customer Churn Prediction & Retention Analysis

> **In one line:** Using real data from 7,043 telecom customers, I found *why* customers leave, built a model that predicts *who* will leave next (ROC-AUC 0.84, catches 82% of churners), and turned it into a list of high-risk customers plus a revenue estimate for the retention team.

**Skills shown:** data cleaning, EDA, hypothesis testing (chi-square), feature engineering (one-hot encoding, scaling), classification models (Logistic Regression, Random Forest, Gradient Boosting), cross-validation, ROC-AUC / precision / recall, threshold tuning, model explainability, business impact sizing.

---

## 1. The problem, in plain words

**Churn** = a customer stops using your service (cancels the SIM or broadband plan).
Keeping a customer is much cheaper than finding a new one, so a telecom company asks:

1. **Why** do customers leave? (analysis)
2. **Who** is likely to leave next month? (prediction)
3. **How much money** could we save by contacting them first? (business impact)

## 2. The data (real, public)

**IBM Telco Customer Churn**: 7,043 customers, 21 columns. It is a well-known public dataset (IBM sample data, also on Kaggle), saved here as `data/telco_customer_churn.csv`.

| Type | Columns |
|---|---|
| Who they are | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure (months with the company), Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| **Target** | **Churn**: Yes = left last month |

## 3. Folder structure

```
02_customer_churn_prediction/
├── step1_clean_and_eda.py     clean + explore + chi-square tests + charts
├── step2_train_model.py       train 3 models, pick best, explain it, score customers
├── data/
│   ├── telco_customer_churn.csv   original data
│   └── telco_clean.csv            cleaned (created by step 1)
└── outputs/
    ├── eda_summary.txt, churn_by_feature_chi_square.csv
    ├── model_comparison.csv, model_metrics.json
    ├── logistic_coefficients.csv, random_forest_importance.csv
    ├── high_risk_customers.csv    <- the list the retention team would use
    └── charts/  (5 PNG charts)
```

## 4. How to run it

```bash
pip install -r ../requirements.txt
python step1_clean_and_eda.py
python step2_train_model.py
```

---

## 5. How each step works

### STEP 1: Clean and explore (`step1_clean_and_eda.py`)

**Cleaning**
- `TotalCharges` was stored as **text**, because 11 brand-new customers (tenure = 0) had a blank `" "`. I converted it to numbers and set those 11 to 0, since they haven't been billed yet.
- Checked for duplicate customers (none).
- Made a `tenure_group` column (0–12, 13–24, 25–48, 49–72 months) for easier comparison.

**Exploring (EDA).** For every group, what % left?

| Factor | Highest churn | Lowest churn |
|---|---|---|
| Contract | Month-to-month **42.7%** | Two-year **2.8%** |
| Tenure | First 12 months **47.4%** | 49–72 months **9.5%** |
| Internet | Fiber optic **41.9%** | No internet 7.4% |
| Payment | Electronic check **45.3%** | Credit card (auto) 15.2% |
| Tech support | No **41.6%** | Yes 15.2% |
| Senior citizen | Yes **41.7%** | No 23.6% |

Overall churn is **26.5%**, and churners take **30.5% of monthly revenue** with them ($139K of $456K a month).

**Is the difference real or luck? The chi-square test.**
A chi-square test checks if two categories (for example Contract and Churn) are related, or if the difference could be random chance. If the **p-value is below 0.05**, the link is real (statistically significant).
- Contract, tenure, online security, tech support, internet type and payment method all have p-values close to 0, so they are very strongly linked to churn.
- **Gender (p = 0.49)** and **PhoneService (p = 0.34)** are **not** linked to churn. This is a useful finding too: there is no point targeting by gender.

### STEP 2: The prediction model (`step2_train_model.py`)

**a) Turn text into numbers.** Models only understand numbers.
- **One-hot encoding**: `Contract = "Two year"` becomes three 0/1 columns, one per contract type.
- **Scaling**: tenure (0–72) and TotalCharges (0–8,000) are put on the same scale so neither dominates.
- Both are inside a scikit-learn **Pipeline**, so the exact same steps are applied to training and test data. This avoids "data leakage".

**b) Train/test split.** 80% of customers are used to **train**, and 20% are kept **hidden** to test the model fairly. `stratify` keeps 26.5% churners in both parts.

**c) Three models compared using 5-fold cross-validation.** The training data is split into 5 parts. The model trains on 4 and tests on 1, five times over, and the scores are averaged. That is more reliable than one lucky split.

| Model | Simple idea | CV ROC-AUC | Test ROC-AUC |
|---|---|---|---|
| Gradient Boosting | trees that fix the previous trees' mistakes | 0.848 | **0.844** |
| Logistic Regression | weighted sum → probability; easy to explain | 0.846 | 0.842 |
| Random Forest | 400 trees vote | 0.845 | 0.841 |

**What is ROC-AUC?** Pick one random churner and one random loyal customer. AUC is the chance that the model gives the churner the higher risk score. 0.5 = coin flip, 1.0 = perfect, and **0.84 is good** for this dataset. All three models score almost the same, which tells us that the *data* is the limit, not the algorithm.

**d) Choosing the threshold.** By default a model says "churn" when the probability is ≥ 50%. Here, **missing a churner costs more** (we lose them) than wrongly contacting a happy customer (a small discount). So I tested thresholds from 0.20 to 0.70 and picked the one with the best F1 score while still catching at least 75% of churners. The result was **0.24**.

Results on the hidden test set (1,409 customers):

| Metric | Value | Meaning in plain words |
|---|---|---|
| **Recall** | **81.8%** | Of all customers who really left, we caught 82% |
| Precision | 51.3% | Of the customers we flagged, about half really left |
| Accuracy | 74.6% | Overall correct (not the main goal; see below) |
| F1 | 0.63 | Balance of precision and recall |

**Why not just use accuracy?** If the model said "nobody leaves", it would be 73.5% accurate and completely useless. With imbalanced data, **recall, precision and AUC** matter more.

**e) Explaining the model.** Logistic-regression coefficients show the direction of each factor (`outputs/charts/05_churn_drivers.png`):
- **Raise churn:** month-to-month contract, fiber-optic internet, electronic check payment, paperless billing, no online security
- **Lower churn:** long tenure, two-year contract, DSL internet, having dependents

Random Forest importance agrees: **contract type, tenure and charges** matter most.

*Note:* MonthlyCharges shows a small negative coefficient even though churners pay more on average. That happens because it overlaps heavily with TotalCharges, tenure and fiber internet (multicollinearity), so the model has already "used" that information through the other columns. Read single coefficients with care.

**f) Business output**
- Every customer gets a **churn probability** and a **risk band** (Low < 30%, Medium 30–60%, High > 60%).
- Sanity check: actual churn was **8.7%** in Low, **44.7%** in Medium and **77.2%** in High, so the bands really do separate risk.
- `outputs/high_risk_customers.csv` lists the **227 current customers in the High band**, sorted by risk. They pay **$18.2K a month** in total.
- **What-if:** if a retention offer saves 25% of them, that is about **$54.6K of revenue saved per year**. The 25% save rate is an assumption; a real team would measure it with an A/B test (see Project 3).

---

## 6. Recommendations

1. **Move month-to-month customers onto 1–2 year contracts** with a discount or a free add-on. Two-year customers almost never leave (2.8%).
2. **Look after the first 12 months.** Nearly half of new customers leave in year 1, so run an onboarding call and a check-in at month 3.
3. **Investigate fiber optic.** It has high churn despite being the premium product, which points to a price or quality problem.
4. **Push auto-pay.** Electronic-check users churn 3× more than credit-card auto-pay users.
5. **Bundle Online Security and Tech Support.** Customers who have them churn far less.

## 7. Interview questions you should be ready for

- **"Your data is imbalanced (26/74). How did you handle it?"** Stratified split, `class_weight="balanced"`, evaluation with AUC/recall/precision instead of accuracy, and threshold tuning.
- **"Precision vs recall?"** Precision: *when I say churn, how often am I right?* Recall: *of all real churners, how many did I catch?* I favoured recall because a missed churner is lost revenue.
- **"Why cross-validation?"** One train/test split can be lucky or unlucky; 5 folds give a stable average (± 0.01 here).
- **"What is data leakage and how did you avoid it?"** When information from the test set sneaks into training. Scaling and encoding are fitted inside a Pipeline on the training data only.
- **"Why did you choose Gradient Boosting if all three were close?"** It had the best AUC. I'd happily deploy Logistic Regression instead because it's simpler to explain, at a 0.002 AUC cost. That trade-off is a good thing to discuss.

## 8. Ideas to extend it
- Add **SHAP** values to explain each customer's individual risk.
- Build a small **Streamlit** app: type in customer details → get a churn probability.
- Build a **Power BI** page: churn rate by contract, tenure and payment, with the high-risk list.
