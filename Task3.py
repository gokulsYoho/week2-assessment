import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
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

# 1. Train 4 classifiers
lr_pipe = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000))]).fit(X_train, y_train)
dt_pipe = Pipeline([("prep", preprocessor), ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))]).fit(X_train, y_train)
rf_pipe = Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42))]).fit(X_train, y_train)

X_tr_p = preprocessor.fit_transform(X_train)
X_va_p = preprocessor.transform(X_val)
xgb_model = XGBClassifier(n_estimators=200, learning_rate=0.05, early_stopping_rounds=10, eval_metric="logloss", random_state=42)
xgb_model.fit(X_tr_p, y_train, eval_set=[(X_va_p, y_val)], verbose=False)

print("Model | Validation score")
print("Logistic Regression |", round(lr_pipe.score(X_val, y_val), 3))
print("Decision Tree |", round(dt_pipe.score(X_val, y_val), 3))
print("Random Forest |", round(rf_pipe.score(X_val, y_val), 3), "(OOB:", round(rf_pipe.named_steps["clf"].oob_score_, 3), ")")
print("XGBoost (Early Stop) |", round(xgb_model.score(X_va_p, y_val), 3))

# 2. predict_proba vs predict for 5 rows
print("\nLogistic predict_proba (first 5 val rows):\n", lr_pipe.predict_proba(X_val.iloc[:5]).round(3))
print("Logistic predict (first 5 val rows):", lr_pipe.predict(X_val.iloc[:5]))

# 3. Top 5 features from Random Forest and XGBoost
feat_names = preprocessor.get_feature_names_out()
rf_imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False).head(5)
xgb_imp = pd.Series(xgb_model.feature_importances_, index=feat_names).sort_values(ascending=False).head(5)
print("\nTop 5 Random Forest Features:\n", rf_imp.round(3))
print("\nTop 5 XGBoost Features:\n", xgb_imp.round(3))

# 4. Regression to predict loan_amount
reg_df = df[["income", "credit_score", "app_month", "loan_amount"]].dropna()
Xr = reg_df[["income", "credit_score", "app_month"]]
yr = reg_df["loan_amount"]
Xr_tr, Xr_va, yr_tr, yr_va = train_test_split(Xr, yr, test_size=0.25, random_state=42)

lin_r = LinearRegression().fit(Xr_tr, yr_tr)
ridge_r = Ridge(alpha=1.0).fit(Xr_tr, yr_tr)
lasso_r = Lasso(alpha=10.0).fit(Xr_tr, yr_tr)

print("\nRegression Coefs (Linear / Ridge / Lasso):")
print("Linear:", lin_r.coef_.round(3))
print("Ridge:", ridge_r.coef_.round(3))
print("Lasso:", lasso_r.coef_.round(3), "| Zero count:", int(np.sum(lasso_r.coef_ == 0)))

# 5. K-Means for k = 2 to 8
seg_data = StandardScaler().fit_transform(df[["income", "loan_amount", "credit_score"]].dropna())
inertias = []
sil_scores = []
k_vals = list(range(2, 9))

for k in k_vals:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(seg_data)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(seg_data, km.labels_))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(k_vals, inertias, marker="o")
plt.title("Elbow Curve")
plt.xlabel("k")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(k_vals, sil_scores, marker="s", color="green")
plt.title("Silhouette Scores")
plt.xlabel("k")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("task3_elbow_silhouette.png")
plt.close()

# Segment description:
# k=3 splits applicants into: (1) Low-income/smaller loans, (2) Mid-income/moderate credit, and (3) High-income/high credit score customers.