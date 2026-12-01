# Week 2 Assessment — Bank Loan Default, Amount Estimation & Customer Segmentation
​
An end-to-end machine learning workflow built to solve three core banking objectives: predicting whether a loan applicant will default, estimating the loan amount a customer will request, and segmenting bank customers into distinct behavioral groups.


# Decisions & Workflow Summary:

## 1. Problem & Objectives
* **Loan Default Prediction (Binary Classification):** Identify high-risk applicants early to minimize financial loss from defaults.
* **Loan Amount Estimation (Regression):** Predict requested loan amounts based on applicant income, credit score, and application timing.
* **Customer Segmentation (Clustering):** Group applicants into actionable tiers to support tailored loan products and risk policies.
​
## 2. Data Splitting & Leakage Prevention
* **Stratified 60/20/20 Split:** Divided the dataset into 60% training, 20% validation, and 20% held-out test sets (`random_state=42`, stratified on the default target) so class proportions remain consistent and the test set stays completely unseen until final evaluation.
* **Leakage Prevention:** Verified that scaling the full dataset before splitting leaks validation/test statistics into training, whereas fitting `StandardScaler` strictly inside training folds produces realistic, leak-free generalization scores.
* **Overfitting Analysis:** Evaluated Decision Trees across depths `1, 3, 5, 10, None` to confirm that unrestricted depth memorizes training noise while moderate depth balances bias and variance.
​
## 3. Preprocessing & Feature Engineering
* **Missing Value Imputation:** Applied median imputation for skewed numeric features and most-frequent imputation for categorical features, alongside `KNNImputer` comparison on numeric columns.
* **Categorical Encoding:** Used `OneHotEncoder(handle_unknown="ignore")` for nominal employment categories and `OrdinalEncoder` for ordered education levels (`HighSchool` < `Graduate` < `PostGrad`).
* **Engineered Features:**
  * **Date Decomposition:** Extracted `app_month` and `app_weekday` from `application_date`.
  * **Interaction Feature:** Computed `income_to_loan` (`income / loan_amount`) to capture repayment capacity.
  * **Log Transformation:** Applied `np.log1p` to right-skewed income values (`log_income`).
* **Reusable Pipeline:** Bundled all transformations inside a `ColumnTransformer` and `Pipeline`, verified with 5-fold cross-validation, and serialized with `joblib` for inference on new raw applicant rows.
​
## 4. Supervised & Unsupervised Modeling
* **Default Classification Models:** Compared Logistic Regression, Decision Tree, Random Forest (with Out-of-Bag validation), and XGBoost (with early stopping on the validation set).
* **Loan Amount Regression:** Evaluated Linear Regression, Ridge (L2), and Lasso (L1) regression, comparing coefficient shrinkage and feature sparsity against a mean-prediction baseline using MAE, RMSE, and R-squared.
* **Customer Segmentation:** Ran K-Means clustering across `k = 2 to 8` on standardized numeric features, using Elbow and Silhouette plots to segment customers into low-income/small-loan, mid-income/moderate-credit, and high-income/high-credit tiers.
​
## 5. Evaluation, Threshold Tuning & Final Selection
* **Imbalanced Metrics:** Reported Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC curves across models, addressing why raw accuracy misleads on imbalanced default rates.
* **Business Threshold Optimization:** Adjusted the classification probability cutoff to achieve at least **75% recall**, prioritizing catching potential defaults while monitoring precision trade-offs.
* **Hyperparameter Tuning:** Used `GridSearchCV` on Random Forest and `RandomizedSearchCV` (`n_iter=15`) on XGBoost optimizing `roc_auc`, followed by a single final evaluation of the winning model on the held-out test set.
