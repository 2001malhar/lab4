# Feature Selection on the Pima Indians Diabetes Dataset

## Overview

This file demonstrates various **feature selection techniques** applied to the **Pima Indians Diabetes Dataset**. The goal is to identify the most informative features for predicting diabetes onset, compare different selection strategies, and evaluate how each affects model performance.

This notebook is adapted from a feature selection lab originally built around the Breast Cancer (Wisconsin) dataset. Key changes made:
- **Dataset**: Pima Indians Diabetes (sourced directly via URL — no local file needed)
- **Classifier**: `LogisticRegression` (instead of `RandomForestClassifier`)

---

## Dataset

**Pima Indians Diabetes Dataset**  
Source: [Plotly's public GitHub](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv)

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function score |
| `Age` | Age in years |
| `Outcome` | 1 = diabetic, 0 = non-diabetic *(target)* |

**Size**: 768 rows, 9 columns  
**Class distribution**: 500 non-diabetic (0), 268 diabetic (1)

### Data Cleaning

Several columns use `0` to encode missing values, which is biologically impossible (e.g., a BMI or blood pressure of 0). These were replaced with the column **median**:
- `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`

---

## Classifier

**Logistic Regression** (`sklearn.linear_model.LogisticRegression`)  
- `max_iter=1000`, `random_state=47`
- All features are **standardized** using `StandardScaler` before training
- 80/20 train/test split with **stratification**

---

## Feature Selection Methods

### Filter Methods

#### 1. Correlation with Target (Pearson)
Computes absolute Pearson correlation between each feature and `Outcome`. Features with `|r| > 0.2` are retained.

**Selected**: `Pregnancies`, `Glucose`, `SkinThickness`, `Insulin`, `BMI`, `Age` → **6 features**

#### 2. Removing Redundant Features
After inspecting the correlation matrix of the selected features, redundant ones are dropped:
- `Insulin` is removed (highly correlated with `Glucose`, which carries more signal)

**Selected**: `Pregnancies`, `Glucose`, `SkinThickness`, `BMI`, `Age` → **5 features**

#### 3. Univariate Selection — ANOVA F-test (`SelectKBest`)
Ranks features by their ANOVA F-statistic against the target and selects the top `k=5`.

**Selected**: `Pregnancies`, `Glucose`, `SkinThickness`, `BMI`, `Age` → **5 features**

---

### Wrapper Method

#### 4. Recursive Feature Elimination (RFE)
Wraps `LogisticRegression` and iteratively removes the least important feature (by coefficient magnitude) until `k=5` features remain.

**Selected**: `Pregnancies`, `Glucose`, `Insulin`, `BMI`, `DiabetesPedigreeFunction` → **5 features**

---

### Embedded Methods

#### 5. Feature Importance via Logistic Regression Coefficients
Trains a Logistic Regression model and uses `|coefficient|` magnitudes as feature importance scores. Features above `threshold=0.1` are kept via `SelectFromModel`.

**Selected**: `Pregnancies`, `Glucose`, `BloodPressure`, `Insulin`, `BMI`, `DiabetesPedigreeFunction` → **6 features**

#### 6. L1 Regularization
Uses `LogisticRegression(penalty='l1', solver='liblinear')` inside `SelectFromModel`. L1 regularization drives coefficients of unimportant features to zero.

**Selected**: All 8 features retained (no coefficients zeroed out at `C=1`) → **8 features**

---

## Results Summary

| Method | Accuracy | ROC | Precision | Recall | F1 Score | Feature Count |
|---|---|---|---|---|---|---|
| All features | 0.7662 | 0.7007 | 0.7647 | 0.4815 | 0.5909 | 8 |
| Strong features | 0.7597 | 0.6957 | 0.7429 | 0.4815 | 0.5843 | 6 |
| Subset features | 0.7662 | 0.7050 | 0.7500 | 0.5000 | 0.6000 | 5 |
| F-test | 0.7662 | 0.7050 | 0.7500 | 0.5000 | 0.6000 | 5 |
| RFE | 0.7532 | 0.6907 | 0.7222 | 0.4815 | 0.5778 | 5 |
| Feature Importance | 0.7468 | 0.6815 | 0.7143 | 0.4630 | 0.5618 | 6 |
| L1 Reg | 0.7662 | 0.7007 | 0.7647 | 0.4815 | 0.5909 | 8 |

### Key Takeaways

- **Subset features** and **F-test** both achieve the **best F1 Score (0.60)** and **ROC (0.705)** using only **5 features** — making them the most efficient methods here.
- Both methods selected the same 5 features: `Pregnancies`, `Glucose`, `SkinThickness`, `BMI`, `Age`.
- **L1 Regularization** kept all 8 features with no improvement over the baseline — suggesting the regularization strength (`C=1`) wasn't aggressive enough to zero out any coefficients for this dataset.
- **RFE** and **Feature Importance** slightly underperformed compared to the filter methods.

---

## How to Run

1. Open the notebook in **Google Colab** or any Jupyter environment.
2. Run all cells in order — the dataset is loaded directly from a URL, so **no local file is needed**.
3. All dependencies (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`) are pre-installed in Colab.

---

## Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```