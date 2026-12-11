"""
STEP 2 - Build a model that predicts WHICH customers will leave (churn).

  1. Turn text columns into numbers (one-hot encoding) and scale numbers
  2. Split data: 80% to train the model, 20% kept hidden to test it
  3. Train 3 models and compare them with 5-fold cross-validation:
        - Logistic Regression  (simple, easy to explain)
        - Random Forest        (many decision trees voting)
        - Gradient Boosting    (trees that learn from previous mistakes)
  4. Pick the best by ROC-AUC, choose a decision threshold that catches most churners
  5. Explain the model: which factors push churn up or down
  6. Business view: score every customer, list the high-risk ones, estimate revenue we can save
Run:  python step2_train_model.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

df = pd.read_csv(BASE / "data" / "telco_clean.csv")
y = df["Churn_flag"]
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
               "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
X = df[numeric + categorical]

# 80/20 split; stratify keeps the same churn % in both parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
])
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
    "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                    random_state=42),
}

# ------------------------------------------------------------------ compare models
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    fitted[name] = (pipe, proba)
    results.append({"model": name, "cv_roc_auc_mean": cv_auc.mean(), "cv_roc_auc_std": cv_auc.std(),
                    "test_roc_auc": roc_auc_score(y_test, proba)})
res = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False).round(3)
res.to_csv(OUT / "model_comparison.csv", index=False)
print("Model comparison (ROC-AUC: 0.5 = guessing, 1.0 = perfect):")
print(res.to_string(index=False))

best_name = res.iloc[0].model
best_pipe, best_proba = fitted[best_name]

# ------------------------------------------------------------------ choose threshold
# Default rule is "churn if probability >= 0.5". Missing a churner costs more than
# calling a happy customer, so we pick the threshold with the best F1 score but
# require recall (share of real churners caught) to be at least 75%.
grid = []
for t in np.arange(0.20, 0.71, 0.01):
    pred = (best_proba >= t).astype(int)
    grid.append((t, f1_score(y_test, pred), recall_score(y_test, pred), precision_score(y_test, pred)))
grid = pd.DataFrame(grid, columns=["threshold", "f1", "recall", "precision"])
cand = grid[grid.recall >= 0.75]
threshold = float(cand.loc[cand.f1.idxmax(), "threshold"]) if len(cand) else 0.5

pred = (best_proba >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "best_model": best_name, "threshold": round(threshold, 2),
    "roc_auc": round(roc_auc_score(y_test, best_proba), 3),
    "accuracy": round(accuracy_score(y_test, pred), 3),
    "precision": round(precision_score(y_test, pred), 3),
    "recall": round(recall_score(y_test, pred), 3),
    "f1": round(f1_score(y_test, pred), 3),
    "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                         "false_negative": int(fn), "true_positive": int(tp)},
    "baseline_accuracy_if_we_say_nobody_churns": round(1 - y_test.mean(), 3),
}

# ------------------------------------------------------------------ explain the model
# Logistic regression coefficients are easy to read: positive = raises churn risk.
lr_pipe = fitted["Logistic Regression"][0]
names = lr_pipe.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr_pipe.named_steps["model"].coef_[0], index=names)
coef.index = coef.index.str.replace("num__", "").str.replace("cat__", "")
coef = coef.sort_values()
coef.round(3).to_csv(OUT / "logistic_coefficients.csv", header=["coefficient"])

rf_pipe = fitted["Random Forest"][0]
imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_,
                index=rf_pipe.named_steps["prep"].get_feature_names_out())
imp.index = imp.index.str.replace("num__", "").str.replace("cat__", "")
imp = imp.sort_values(ascending=False)
imp.round(4).to_csv(OUT / "random_forest_importance.csv", header=["importance"])

# ------------------------------------------------------------------ business view
df["churn_probability"] = best_pipe.predict_proba(X)[:, 1]
df["risk_band"] = pd.cut(df.churn_probability, [0, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"],
                         include_lowest=True)
current = df[df.Churn_flag == 0]  # customers still with us
high = current[current.risk_band == "High"].sort_values("churn_probability", ascending=False)
high[["customerID", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges",
      "churn_probability"]].round(3).to_csv(OUT / "high_risk_customers.csv", index=False)

# Simple "what-if": if a retention offer saves 25% of the high-risk customers we contact
save_rate = 0.25
mrr_at_risk = high.MonthlyCharges.sum()
metrics["business"] = {
    "current_customers": int(len(current)),
    "high_risk_current_customers": int(len(high)),
    "monthly_revenue_of_high_risk": round(float(mrr_at_risk), 0),
    "assumed_save_rate": save_rate,
    "estimated_annual_revenue_saved": round(float(mrr_at_risk * save_rate * 12), 0),
}
band = df.groupby("risk_band", observed=True).agg(customers=("Churn_flag", "size"),
                                                  actual_churn_rate=("Churn_flag", "mean"))
band["actual_churn_rate"] = (band.actual_churn_rate * 100).round(1)
metrics["risk_band_check"] = band.reset_index().astype({"risk_band": str}).to_dict(orient="records")
(OUT / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("\nFinal metrics:\n" + json.dumps(metrics, indent=2))

# ------------------------------------------------------------------ charts
fig, ax = plt.subplots(figsize=(6, 5))
for (name, (_, p)), color in zip(fitted.items(), [BLUE, ORANGE, "#00b894"]):
    fpr, tpr, _ = roc_curve(y_test, p)
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1, label="Random guess (AUC 0.5)")
ax.set_xlabel("False positive rate (happy customers flagged)")
ax.set_ylabel("True positive rate (churners caught)")
ax.set_title("ROC curve on the 20% test set"); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(CH / "03_roc_curves.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
cm = np.array([[tn, fp], [fn, tp]])
ax.imshow(cm, cmap="Blues"); ax.grid(False)
labels = [["Stayed, predicted stay", "Stayed, flagged"], ["Churned, missed", "Churned, caught"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n{labels[i][j]}", ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > cm.max() * 0.6 else TEXT)
ax.set_xticks([0, 1], ["Predicted: stay", "Predicted: churn"]); ax.set_yticks([0, 1], ["Actual: stay", "Actual: churn"])
ax.set_title(f"Confusion matrix ({best_name}, threshold {threshold:.2f})", fontsize=10)
fig.tight_layout(); fig.savefig(CH / "04_confusion_matrix.png"); plt.close(fig)

# hide the repeated "No internet service" dummies (they all say the same thing as InternetService_No)
show = coef[~coef.index.str.contains("_No internet service|_No phone service")]
top = pd.concat([show.head(7), show.tail(7)])
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(top.index, top.values, color=[BLUE if v < 0 else ORANGE for v in top.values], height=0.6)
ax.axvline(0, color=MUTED, lw=1); ax.grid(axis="y", visible=False)
ax.set_title("What drives churn? (logistic regression coefficients)")
ax.set_xlabel("← lowers churn risk          raises churn risk →")
fig.tight_layout(); fig.savefig(CH / "05_churn_drivers.png"); plt.close(fig)
print(f"\nCharts saved to {CH}")
