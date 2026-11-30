import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score

df = pd.read_csv("bank_loans.csv")

# Compare KNNImputer on numeric columns
knn_filled = KNNImputer(n_neighbors=3).fit_transform(df[["income", "loan_amount", "credit_score"]])
print("KNNImputer sample mean income:", round(knn_filled[:, 0].mean(), 2))

# Create 3 new features (date decomposition, interaction, log transform)
def engineer_features(data):
    d = data.copy()
    dt = pd.to_datetime(d["application_date"])
    d["app_month"] = dt.dt.month
    d["app_weekday"] = dt.dt.weekday
    d["income_to_loan"] = d["income"] / (d["loan_amount"] + 1)
    d["log_income"] = np.log1p(d["income"].fillna(d["income"].median()))
    return d

df_feat = engineer_features(df)
X = df_feat.drop(["default", "application_date"], axis=1)
y = df_feat["default"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

num_cols = ["income", "loan_amount", "credit_score", "app_month", "app_weekday", "income_to_loan", "log_income"]
ohe_cols = ["employment"]
ord_cols = ["education"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
    ("ohe", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), ohe_cols),
    ("ord", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ord", OrdinalEncoder(categories=[["HighSchool", "Graduate", "PostGrad"]]))]), ord_cols)
])

full_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000))
])

cv_scores = cross_val_score(full_pipe, X_train, y_train, cv=5)
print("Pipeline CV accuracy:", round(cv_scores.mean(), 2))

full_pipe.fit(X_train, y_train)
joblib.dump(full_pipe, "loan_pipeline.joblib")

# Load saved pipeline and predict on 3 new raw rows
loaded_pipe = joblib.load("loan_pipeline.joblib")
raw_new = pd.DataFrame({
    "application_date": ["2026-03-10", "2026-06-15", "2026-09-20"],
    "income": (65000.0, 28000.0, 110000.0),
    "loan_amount": (15000.0, 22000.0, 30000.0),
    "credit_score": (740, 560, 810),
    "employment": ["Salaried", "Self-Employed", "Business"],
    "education": ["Graduate", "HighSchool", "PostGrad"]
})
new_feat = engineer_features(raw_new).drop("application_date", axis=1)
print("Predictions for 3 new rows:", loaded_pipe.predict(new_feat))