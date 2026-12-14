🇧🇷 [Ler esta documentação em Português](README.md)

# Banking Transaction Anomaly Detection with Python

Hands-on project developed during the **Bradesco Bootcamp – AI Agents from Scratch to Practice (DIO)**, focused on building and comparing an end-to-end Machine Learning pipeline for credit card fraud detection on highly imbalanced data.

## 🎯 The Problem
In the analyzed transactions dataset (`creditcard.csv`), only **0.17%** of records are fraudulent (`Class = 1`), while **99.83%** are legitimate (`Class = 0`). Because of this extreme imbalance, standard accuracy is misleading — a model predicting "not fraud" for every transaction would score 99.8% accuracy while failing completely to protect the bank.

Therefore, evaluation focused on the **fraud class (`1`)**, tracking:
- **Recall:** share of actual frauds caught by the model.
- **Precision:** share of fraud alerts that were truly fraudulent (avoiding false blocks on legitimate customers).
- **F1-score:** balance between Precision and Recall.
- **ROC Curve & Precision-Recall Curve.**

## 🧹 Data Preparation (Before Training)
Logarithmic transformation on `Amount` using `np.log1p`, feature scaling with `StandardScaler`, and train/test splitting preserving the fraud ratio with `stratify`.

## 🔄 Improvements Over the Expert's Baseline (Prof. Dr. Isadora Ferrão)
- Trained and evaluated **Undersampling** (`RandomUnderSampler`) and **Oversampling** (`SMOTE`) in practice, strictly isolated to the training set to avoid data leakage;
- Applied threshold tuning (`0.3`) by recalculating the actual predicted probabilities for both the **`Pipeline`** and **`XGBoost`**;
- Ran **`GridSearchCV`** including `scale_pos_weight=10` and compared optimization using **`recall`** vs. **`f1`**.

## 📊 Experiment Comparison (Class `1` – Fraud)

| Experiment / Model | Precision | Recall | F1-score | Key Takeaway |
|---|---:|---:|---:|---|
| Logistic Regression (baseline, `max_iter=2500`) | 0.85 | 0.69 | 0.76 | Linear baseline reference |
| Logistic Regression + Undersampling (`RandomUnderSampler`) | 0.06 | 0.88 | 0.11 | High recall, but unusable precision (excessive false alarms) |
| Logistic Regression + Oversampling (`SMOTE`) | 0.14 | 0.85 | 0.24 | Better than undersampling, still too many false positives |
| Pipeline (`StandardScaler` + Logistic Regression, threshold `0.5`) | 0.86 | 0.61 | 0.72 | Instant training with no convergence warnings |
| Pipeline (`StandardScaler` + Logistic Regression, threshold `0.3`) | 0.79 | 0.66 | 0.72 | Lowering the decision threshold increased recall by +5 p.p. |
| Random Forest (`class_weight="balanced"`) | 0.84 | 0.76 | 0.79 | Significant improvement over linear models |
| **XGBoost (`scale_pos_weight=10`, threshold `0.5`)** | **0.94** | **0.78** | **0.85** | **Best overall balance (highest F1-score)** |
| XGBoost (`scale_pos_weight=10`, threshold `0.3`) | 0.91 | 0.79 | 0.84 | +1 p.p. recall at the cost of -3 p.p. precision |
| **XGBoost + GridSearchCV (`scoring="recall"`)** | **0.80** | **0.80** | **0.80** | **Highest fraud capture (`max_depth=3, n_estimators=50`)** |
| XGBoost + GridSearchCV (`scoring="f1"`) | 0.93 | 0.77 | 0.84 | Very close to the champion XGBoost (`max_depth=5, n_estimators=100`) |

## 💡 Key Learnings & Business Trade-offs
- **Why Undersampling & SMOTE struggled with Logistic Regression:** forcing an artificial 50/50 training distribution combined with a linear boundary generated too many false positives, which would block legitimate customers in production.
- **Tree-based models with class weighting:** `Random Forest` and `XGBoost` captured non-linear fraud patterns much more effectively without discarding real data or generating hundreds of thousands of synthetic rows.
- **Business Decision (Threshold & Tuning):** choosing between the **default XGBoost (`F1 = 0.85`, 94% precision)** and the **recall-optimized XGBoost (`Recall = 0.80`)** is a business decision — weighing the cost of missed fraud against customer friction from false alerts.
- **Explainability (Feature Importance & SHAP):** both analyses showed that features such as `V14`, `V4`, `V12`, `V10`, and `V17` carry the greatest weight in model decisions.

## 🛠️ Tech Stack
- **Python** (Google Colab)
- **Pandas & NumPy** (data manipulation and preprocessing)
- **Scikit-Learn** (Pipeline, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `GridSearchCV`, metrics)
- **Imbalanced-learn** (`RandomUnderSampler`, `SMOTE`)
- **XGBoost** (`XGBClassifier`)
- **Matplotlib & SHAP** (visualization and explainability)
