# Liquidity Stress Capstone Project (`liquidity_stress_next_30d`)

A machine learning classification project to predict short-term customer liquidity stress over the next 30 days using customer profile attributes, 90-day activity rates, and 6-month transaction and balance histories.

---
## Problem Statement
Financial service providers and mobile money ecosystems need early warning mechanisms to identify customers likely to experience short-term cash-flow strain before missed payments or defaults occur. Using historical customer profile attributes (arpu, age, gender, region, smartphone, segment, earning_pattern), 90-day activity rates, and 6-month behavioral and balance histories (M1 as most recent through M6 as oldest) across 40,000 training records and 30,000 test records (183–184 features), this project builds a binary classification pipeline to predict liquidity_stress_next_30d. Because liquidity stress affects 15.0% of the training cohort (6,000 positive vs. 34,000 negative cases), the solution uses StratifiedKFold cross-validation with a HistGradientBoostingClassifier, evaluates ranking and class-imbalance metrics (Average Precision, ROC-AUC, F1-score, and Precision-Recall curves), and optimizes the classification threshold to generate reliable test-set predictions.

* **Target:** `liquidity_stress_next_30d` (binary classification)
* **Class Distribution (Train):** 15.0% positive (`1`: 6,000 customers) vs. 85.0% negative (`0`: 34,000 customers)
* **Dataset Dimensions:**
  * **Train:** 40,000 rows × 184 columns
  * **Test:** 30,000 rows × 183 columns
  * **Data Dictionary:** 184 rows × 4 columns (`column_name`, `data_type`, `feature_group`, `description`)
* **Modeling & Evaluation Approach:** Uses `StratifiedKFold` cross-validation with a `HistGradientBoostingClassifier`, evaluates class-imbalance and ranking metrics (Average Precision, ROC-AUC, F1-score, and Precision-Recall curves), and selects a classification threshold suited to the task before generating test predictions.

---

## Project Workflow

1. **Problem Statement** — Define the business objective, dataset structure, class imbalance, and evaluation strategy.
2. **Loading Libraries** — Import `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn` preprocessing, pipeline, cross-validation, `HistGradientBoostingClassifier`, and evaluation modules.
3. **Loading Datasets** — Load the training set, test set, and data dictionary, inspect dataset shapes and sample rows, and review column types.
4. **Exploratory Data Analysis (EDA)** —
   * Verify missing values (`0` nulls found across train and test datasets, including `liquidity_stress_next_30d`).
   * Check `ID` uniqueness (`0` duplicate IDs in `train`).
   * Analyze target class balance and visualize the target distribution.
   * Explore liquidity stress rates across `earning_pattern` (`Weekly Earner`, `Irregular Earner`, `Monthly Earner`).
   * Track monthly average daily balances (`m1_daily_avg_bal` through `m5_daily_avg_bal`, where `M1` is most recent and `M6` is oldest) and inspect the `arpu` distribution.
5. **Model Building & Feature Engineering** — Construct preprocessing and `HistGradientBoostingClassifier` training pipelines with stratified cross-validation.
6. **Threshold Tuning & Test Predictions** — Optimize the probability threshold using Precision-Recall trade-offs and generate predictions on the test set.

---

## Key Features & Data Groups
According to the data dictionary and dataset structure, features span:
* **Identifier:** `ID`
* **Customer Profile:** `arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`
* **Activity:** `x_90_d_activity_rate` (90-day mobile money activity rate)
* **6-Month Behavioral & Balance History (`M1` most recent to `M6` oldest):** Monthly transaction counts, values, peak amounts, agent counts (such as paybill, merchant payments, and withdrawals), and daily average balances (`m1_daily_avg_bal`–`m6_daily_avg_bal`).

---
## Tech Stack
* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (`HistGradientBoostingClassifier`, `StratifiedKFold`, `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `precision_recall_curve`, `average_precision_score`, `roc_auc_score`, `f1_score`, `classification_report`)

---
## Summary
A threshold sensitivity analysis was conducted to examine the effect of different classification thresholds on the model's ability to identify financially stressed customers. Six thresholds ranging from 0.35 to 0.60 were evaluated using out-of-fold predicted probabilities.

The results demonstrated that reducing the classification threshold improved recall for the financially stressed class. At the original threshold of 0.60, the model achieved a recall of 58.88%, meaning that approximately 41.12% of genuinely stressed customers were missed. When the threshold was reduced to 0.50, recall increased to 70.67%, reducing the proportion of missed stressed customers to 29.33%. At the lowest evaluated threshold of 0.35, recall increased further to 84.60%, although precision decreased to 35.44%.

The highest F1-score for the stressed class was 58.45%, achieved at a threshold of 0.60. However, the threshold of 0.50 provided a more favourable recall level of 70.67%, representing a potential compromise between detecting financially stressed customers and maintaining reasonable classification precision.

Overall, the analysis demonstrates that classification threshold selection significantly influences the model's ability to detect liquidity stress. Therefore, the final threshold should be selected based on the relative importance of identifying genuinely stressed customers and minimizing false positive predictions.
## Link to the google colab Notebook
https://colab.research.google.com/drive/1WGCYnVyQUoxcotM1dghOHoAOcEw8uzC7?usp=sharing
