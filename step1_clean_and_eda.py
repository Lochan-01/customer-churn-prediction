"""
STEP 1 - Clean the Telco data and explore it (EDA = Exploratory Data Analysis).

Dataset: IBM Telco Customer Churn (public dataset, 7,043 customers, 21 columns).
"Churn = Yes" means the customer LEFT the company last month.

What this script does:
  1. Fix data problems (TotalCharges stored as text, 11 blank values)
  2. Calculate the overall churn rate and how much monthly revenue is lost
  3. Compare churn rate across groups (contract type, tenure, payment, internet, ...)
  4. Run a chi-square test to check which differences are statistically real
  5. Save charts to outputs/charts/ and the clean file to data/telco_clean.csv
Run:  python step1_clean_and_eda.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
from scipy.stats import chi2_contingency

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).parent
OUT, CH = BASE / "outputs", BASE / "outputs" / "charts"
CH.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY, TEXT, MUTED = "#257de0", "#f47230", "#bdbdbd", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 130, "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": TEXT,
})

df = pd.read_csv(BASE / "data" / "telco_customer_churn.csv")
print(f"Raw shape: {df.shape}")

# ------------------------------------------------------------------ 1. cleaning
# TotalCharges is text because 11 brand-new customers (tenure = 0) have a blank " "
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"Blank TotalCharges: {df.TotalCharges.isna().sum()} rows (all tenure = 0) -> set to 0")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df["Churn_flag"] = (df["Churn"] == "Yes").astype(int)
df["tenure_group"] = pd.cut(df.tenure, [-1, 12, 24, 48, 72],
                            labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"])
print(f"Duplicate customer IDs: {df.customerID.duplicated().sum()}")
df.to_csv(BASE / "data" / "telco_clean.csv", index=False)

# ------------------------------------------------------------------ 2. headline numbers
churn_rate = df.Churn_flag.mean() * 100
lost_mrr = df.loc[df.Churn_flag == 1, "MonthlyCharges"].sum()
total_mrr = df.MonthlyCharges.sum()
lines = [
    f"Customers: {len(df):,}",
    f"Churned: {df.Churn_flag.sum():,}  ->  churn rate {churn_rate:.1f}%",
    f"Monthly revenue lost to churn: ${lost_mrr:,.0f} of ${total_mrr:,.0f} ({100*lost_mrr/total_mrr:.1f}%)",
    f"Avg monthly charge - churned: ${df[df.Churn_flag==1].MonthlyCharges.mean():.2f}, "
    f"stayed: ${df[df.Churn_flag==0].MonthlyCharges.mean():.2f}",
    f"Avg tenure - churned: {df[df.Churn_flag==1].tenure.mean():.1f} months, "
    f"stayed: {df[df.Churn_flag==0].tenure.mean():.1f} months",
]

# ------------------------------------------------------------------ 3/4. churn by group + chi-square
cols = ["Contract", "tenure_group", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
        "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents", "gender", "PhoneService"]
rows = []
for c in cols:
    p = chi2_contingency(pd.crosstab(df[c], df.Churn))[1]
    rates = df.groupby(c, observed=True).Churn_flag.mean() * 100
    rows.append({"feature": c, "p_value": p, "significant (p<0.05)": "Yes" if p < 0.05 else "No",
                 "highest_churn_group": rates.idxmax(), "highest_rate_%": round(rates.max(), 1),
                 "lowest_churn_group": rates.idxmin(), "lowest_rate_%": round(rates.min(), 1)})
chi = pd.DataFrame(rows).sort_values("p_value")
chi["p_value"] = chi.p_value.map(lambda v: f"{v:.2e}")
chi.to_csv(OUT / "churn_by_feature_chi_square.csv", index=False)

lines.append("\nChurn by group (chi-square test of independence):")
lines.append(chi.to_string(index=False))
(OUT / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# ------------------------------------------------------------------ 5. charts
def rate_chart(ax, col, title, order=None):
    r = df.groupby(col, observed=True).Churn_flag.mean() * 100
    if order is not None:
        r = r.reindex(order)
    colors = [ORANGE if v == r.max() else BLUE for v in r.values]
    ax.bar(range(len(r)), r.values, color=colors, width=0.6)
    ax.set_xticks(range(len(r)), [str(i).replace(" (automatic)", "\n(auto)") for i in r.index], fontsize=8.5)
    for i, v in enumerate(r.values):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9, color=TEXT)
    ax.axhline(churn_rate, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0, max(r.max() * 1.2, 60)); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title(title, fontsize=11); ax.grid(axis="x", visible=False)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
rate_chart(axes[0, 0], "Contract", "By contract type")
rate_chart(axes[0, 1], "tenure_group", "By tenure (how long a customer)")
rate_chart(axes[0, 2], "InternetService", "By internet service")
rate_chart(axes[1, 0], "PaymentMethod", "By payment method")
rate_chart(axes[1, 1], "TechSupport", "By tech support")
rate_chart(axes[1, 2], "SeniorCitizen", "Senior citizen?")
fig.suptitle(f"Churn rate by customer group  (dashed line = overall {churn_rate:.1f}%)",
             fontsize=13, fontweight="bold", color=TEXT)
fig.tight_layout(); fig.savefig(CH / "01_churn_rate_by_group.png"); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
for flag, color, label in [(0, BLUE, "Stayed"), (1, ORANGE, "Churned")]:
    sub = df[df.Churn_flag == flag]
    a1.hist(sub.tenure, bins=24, color=color, alpha=0.6, label=label, density=True)
    a2.hist(sub.MonthlyCharges, bins=24, color=color, alpha=0.6, label=label, density=True)
a1.set_title("Tenure: churners are mostly new customers"); a1.set_xlabel("Tenure (months)")
a2.set_title("Monthly charges: churners pay more"); a2.set_xlabel("Monthly charge ($)")
for a in (a1, a2):
    a.legend(frameon=False); a.set_yticks([]); a.set_ylabel("Share of customers")
fig.tight_layout(); fig.savefig(CH / "02_tenure_and_charges.png"); plt.close(fig)
print(f"\nCharts saved to {CH}")
