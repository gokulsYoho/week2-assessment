# Week 2-Weekly Assessment (Bank Loan & Customer Segmentation)
End-to-end machine learning workflow predicting loan default, estimating requested loan amounts, and segmenting bank customers.

## Decisions & Workflow Summary
* **Task 1 (`task1_splits_leakage.py`):** Built a stratified `60/20/20` split (`random_state=42`), plotted overfitting across tree depths (`task1_overfitting.png`), ran 5-fold CV, and demonstrated why scaling must happen inside training folds to prevent data leakage.
* **Task 2 (`task2_preprocessing_pipeline.py`):** Engineered `app_month`, `app_weekday`, `income_to_loan`, and `log_income`; bundled `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, and `StandardScaler` inside a `ColumnTransformer` + `Pipeline`; and saved/reloaded the pipeline with `joblib`.
* **Task 3 (`task3_models_clustering.py`):** Evaluated Logistic Regression, Decision Tree, Random Forest (with OOB score), and XGBoost (with early stopping); compared Linear, Ridge, and Lasso regression for `loan_amount`; and ran K-Means (`k=2..8`) with Elbow and Silhouette plots (`task3_elbow_silhouette.png`).
* **Task 4 (`task4_evaluation_tuning.py`):** Plotted ROC curves (`task4_roc_curves.png`), found the decision threshold for `>= 75%` recall, tuned Random Forest (`GridSearchCV`) and XGBoost (`RandomizedSearchCV`), and evaluated the winning model once on the held-out test set.
