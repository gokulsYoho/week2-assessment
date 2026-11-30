import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 600

# Generate bank loan dataset (saved as bank_loans.csv for Tasks 2, 3, and 4)
dates = pd.date_range("2025-01-01", periods=n, freq="D")
income = np.round(np.random.lognormal(mean=10.8, sigma=0.5, size=n), 2)
loan_amount = np.round(income * np.random.uniform(0.2, 0.8, size=n) + np.random.normal(0, 2000, size=n), 2)
loan_amount = np.clip(loan_amount, 2000, 150000)
credit_score = np.random.randint(500, 850, size=n)
employment = np.random.choice(["Salaried", "Self-Employed", "Business"], size=n, p=(0.6, 0.25, 0.15))
edu_level = np.random.choice(["HighSchool", "Graduate", "PostGrad"], size=n, p=(0.3, 0.5, 0.2))

income_with_nan = income.copy()
income_with_nan[np.random.choice(n, 20, replace=False)] = np.nan
emp_with_nan = employment.astype(object)
emp_with_nan[np.random.choice(n, 15, replace=False)] = None

risk = 0.15 + (credit_score < 620) * 0.35 + ((loan_amount / income) > 0.55) * 0.25 - (edu_level == "PostGrad") * 0.10
default = (np.random.rand(n) < np.clip(risk, 0.05, 0.90)).astype(int)

df = pd.DataFrame({
    "application_date": dates,
    "income": income_with_nan,
    "loan_amount": loan_amount,
    "credit_score": credit_score,
    "employment": emp_with_nan,
    "education": edu_level,
    "default": default
})
df.to_csv("bank_loans.csv", index=False)

clean_df = df[["income", "loan_amount", "credit_score", "default"]].dropna()
X = clean_df[["income", "loan_amount", "credit_score"]]
y = clean_df["default"]

# 1. Stratified 60 / 20 / 20 split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

# 2. Overfitting across max_depth
depths = (1, 3, 5, 10, None)
train_accs = []
val_accs = []

for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree.fit(X_train, y_train)
    tr = round(tree.score(X_train, y_train), 2)
    va = round(tree.score(X_val, y_val), 2)
    train_accs.append(tr)
    val_accs.append(va)
    print("Depth", str(d) + ": train", tr, "val", va)

plt.figure(figsize=(7, 4))
plt.plot([str(d) for d in depths], train_accs, marker="o", label="Train Accuracy")
plt.plot([str(d) for d in depths], val_accs, marker="s", label="Validation Accuracy")
plt.title("Decision Tree Depth vs Accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("task1_overfitting.png")
plt.close()

# 3. 5-fold cross-validation
X_train_scaled = StandardScaler().fit_transform(X_train)
cv_scores = cross_val_score(LogisticRegression(), X_train_scaled, y_train, cv=5)
print("\nCV:", round(cv_scores.mean(), 2), "+/-", round(cv_scores.std(), 2))

# 4. Data leakage comparison
X_all_scaled = StandardScaler().fit_transform(X)
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(X_all_scaled, y, test_size=0.20, stratify=y, random_state=42)
leak_acc = LogisticRegression().fit(Xw_tr, yw_tr).score(Xw_te, yw_te)

sc = StandardScaler()
Xr_tr = sc.fit_transform(X_train)
Xr_te = sc.transform(X_test)
clean_acc = LogisticRegression().fit(Xr_tr, y_train).score(Xr_te, y_test)
print("With Leakage Acc:", round(leak_acc, 4), "| Without Leakage Acc:", round(clean_acc, 4))

# Difference in 4 lines:
# Scaling before splitting leaks the mean and standard deviation of validation/test rows into training.
# This gives the model hidden information about unseen data and makes test scores look overly optimistic.
# Fitting the scaler only on training data keeps the test set completely unseen.
# In real deployment, new loan applicants are scaled using only historical training statistics.

# Supervised vs Unsupervised & 7-step ML workflow:
# - Spam detection: Supervised (labeled spam/not-spam emails).
# - Customer segmentation: Unsupervised (groups customers without labels).
# - House price prediction: Supervised (predicts known continuous sale prices).
# - Anomaly detection: Unsupervised (finds outliers without prior labels).
# 7-Step ML Workflow: 1. Collect data -> 2. Clean & explore -> 3. Split train/val/test -> 4. Engineer features & preprocess -> 5. Train models -> 6. Evaluate & tune -> 7. Deploy & monitor.