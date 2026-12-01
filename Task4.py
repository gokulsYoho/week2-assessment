import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score, 
    recall_score, f1_score, 
    confusion_matrix,
    roc_curve, 
    roc_auc_score,
    precision_recall_curve,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)
from xgboost import XGBClassifier


df = pd.read_csv("bank_loans.csv")
dt = pd.to_datetime(df["application_date"])
df["app_month"] = dt.dt.month
df["income_to_loan"] = df["income"] / (df["loan_amount"] + 1)
df["log_income"] = np.log1p(df["income"].fillna(df["income"].median()))

X = df.drop(["default", "application_date"], axis=1)
y = df["default"]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

num_cols = ["income", "loan_amount", "credit_score", "app_month", "income_to_loan", "log_income"]
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_cols),
    ("ohe", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), ["employment"]),
    ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ord", OrdinalEncoder(categories=[["HighSchool", "Graduate", "PostGrad"]]))]), ["education"])
])

models = {
    "Logistic Regression": Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000))]),
    "Random Forest": Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(random_state=42))]),
    "XGBoost": Pipeline([("prep", preprocessor), ("clf", XGBClassifier(eval_metric="logloss", random_state=42))])
}

# 1. Print metrics & plot 3 ROC curves
plt.figure(figsize=(7, 5))
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)
    probs = pipe.predict_proba(X_val)[:, 1]
    print(f"\n--- {name} ---")
    print("Acc:", round(accuracy_score(y_val, preds), 3), "Prec:", round(precision_score(y_val, preds), 3), "Rec:", round(recall_score(y_val, preds), 3), "F1:", round(f1_score(y_val, preds), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_val, preds))
    fpr, tpr, _ = roc_curve(y_val, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_val, probs):.2f})")

plt.plot((0, 1), (0, 1), "k--")
plt.title("ROC Curves Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("task4_roc_curves.png")
plt.close()

# Accuracy misleads when classes are imbalanced because predicting only the majority class
# still gives high accuracy while missing almost all actual defaults.

# 2. Threshold for >= 75% recall
xgb_probs = models["XGBoost"].predict_proba(X_val)[:, 1]
prec, rec, thresh = precision_recall_curve(y_val, xgb_probs)
chosen_t = 0.5
chosen_p = 0.0
for i in range(len(thresh)):
    if rec[i] >= 0.75:
        chosen_t = thresh[i]
        chosen_p = prec[i]
print("\nThreshold for >=75%  recall:", round(chosen_t, 3), "| Precision:", round(chosen_p, 3))

# 3. GridSearchCV & RandomizedSearchCV
rf_grid = GridSearchCV(
    models["Random Forest"],
    {"clf__n_estimators": (50, 100), "clf__max_depth": (3, 5, None), "clf__min_samples_leaf": (1, 2)},
    cv=3, scoring="roc_auc"
)
rf_grid.fit(X_train, y_train)
print("\nRF GridSearch Best Params:", rf_grid.best_params_, "| Best AUC:", round(rf_grid.best_score_, 3))

xgb_rand = RandomizedSearchCV(
    models["XGBoost"],
    {"clf__n_estimators": (50, 100, 150), "clf__max_depth": (2, 3, 5), "clf__learning_rate": (0.03, 0.05, 0.1, 0.2)},
    n_iter=15, cv=3, scoring="roc_auc", random_state=42
)
xgb_rand.fit(X_train, y_train)
print("XGB RandomizedSearch Best Params:", xgb_rand.best_params_, "| Best AUC:", round(xgb_rand.best_score_, 3))

# 4. Final single evaluation on held-out test set
best_model = xgb_rand.best_estimator_
test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = best_model.predict(X_test)
print("\nBest model: XGBoost | ROC-AUC", round(roc_auc_score(y_test, test_probs), 2), "| F1", round(f1_score(y_test, test_preds), 2))

# 5. Regression evaluation vs mean baseline
reg_df = df[["income", "credit_score", "app_month", "loan_amount"]].dropna()
Xr = reg_df[["income", "credit_score", "app_month"]]
yr = reg_df["loan_amount"]
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.20, random_state=42)

ridge_reg = Ridge(alpha=1.0).fit(Xr_tr, yr_tr)
reg_pred = ridge_reg.predict(Xr_te)
base_pred = np.full(len(yr_te), yr_tr.mean())

print("Regression: MAE", round(mean_absolute_error(yr_te, reg_pred), 2),
       "RMSE", round(root_mean_squared_error(yr_te, reg_pred), 2),
       "R2", round(r2_score(yr_te, reg_pred), 2),
      "vs baseline MAE", round(mean_absolute_error(yr_te, base_pred), 2), 
      "RMSE", round(root_mean_squared_error(yr_te, base_pred), 2))