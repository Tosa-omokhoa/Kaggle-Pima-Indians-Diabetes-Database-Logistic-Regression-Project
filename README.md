# 🩺 Diabetes Prediction with Logistic Regression
### Pima Indians Diabetes Database · TechCrush AI/ML Bootcamp

> A binary classification pipeline that predicts diabetes onset from diagnostic measurements using Logistic Regression — with full data cleaning, feature scaling, evaluation, and visualisation.

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
[![License](https://img.shields.io/badge/License-MIT-brightgreen)](LICENSE)

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Pipeline Summary](#-pipeline-summary)
- [Visualisations](#-visualisations)
- [Model Results](#-model-results)
- [Final Prediction](#-final-prediction)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Technologies Used](#-technologies-used)
- [Author](#-author)

---

## 🔍 Project Overview

This project builds a **Logistic Regression** classifier to predict whether a patient is diabetic based on eight clinical features. It was developed as part of the **TechCrush AI/ML Bootcamp** (Week assignment) and covers the full supervised learning pipeline: data cleaning, exploratory analysis, model training, evaluation, and interpretation.

**Key learning objectives:**
- Handle real-world data quality issues (zero/missing values in medical datasets)
- Apply feature scaling to improve gradient-based optimisation
- Evaluate a binary classifier using multiple metrics beyond accuracy
- Interpret model coefficients as feature importances

---

## 📦 Dataset

| Property | Detail |
|---|---|
| **Source** | [UCI ML Repository via Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) |
| **Population** | Female patients ≥ 21 years of Pima Indian heritage |
| **Samples** | 768 |
| **Features** | 8 numeric diagnostic measurements |
| **Target** | `Outcome` — 0 = No Diabetes, 1 = Diabetes |
| **Class split** | 500 non-diabetic (65.1%) · 268 diabetic (34.9%) |

**Features:**

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration (2-hour OGTT) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (μU/mL) |
| `BMI` | Body mass index (kg/m²) |
| `DiabetesPedigreeFunction` | Genetic risk score |
| `Age` | Age in years |

---

## ⚙️ Pipeline Summary

```
Raw CSV → Zero-value cleaning → Train/Test split (80/20, stratified)
       → StandardScaler → LogisticRegression (lbfgs) → Evaluation → Prediction
```

### Data Cleaning
Five features (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) contain zeros that are biologically impossible for living patients. These are treated as missing values and replaced with the **column median** (robust to skewed distributions).

| Column | Zeros replaced |
|---|---|
| Glucose | 5 |
| BloodPressure | 35 |
| SkinThickness | 227 |
| Insulin | 374 |
| BMI | 11 |

### Why Logistic Regression?
- Interpretable coefficients → directly quantify each feature's contribution to diabetes risk
- Efficient on small-to-medium tabular datasets
- Outputs calibrated probabilities alongside class predictions
- Strong baseline before exploring ensemble methods

---

## 📊 Visualisations

### Class Distribution
![Class Distribution](images/class_distribution.png)

*The dataset is moderately imbalanced — ~35% diabetic cases. Stratified splitting ensures both train and test sets preserve this ratio.*

---

### Feature Distributions by Outcome
![Feature Distributions](images/feature_distributions.png)

*Glucose and BMI show the clearest separation between diabetic and non-diabetic groups — consistent with their high model coefficients.*

---

### Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

*Glucose has the strongest correlation with Outcome (0.49). Age and Pregnancies show moderate co-linearity (0.54), expected given biological context.*

---

### Feature Importance (LR Coefficients)
![Feature Importance](images/feature_importance.png)

*Positive coefficients increase diabetes probability; negative ones decrease it. Glucose, BMI, and DiabetesPedigreeFunction are the top three risk-increasing features.*

---

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

*Out of 154 test samples: 82 True Negatives, 18 False Positives, 27 False Negatives, 27 True Positives.*

---

### ROC Curve
![ROC Curve](images/roc_curve.png)

*AUC = 0.813 — the model has good discriminating power, substantially better than random (AUC = 0.5).*

---

### Metrics Summary
![Metrics Summary](images/metrics_summary.png)

---

## 📈 Model Results

| Metric | Score |
|---|---|
| **Accuracy** | **70.78%** |
| **Precision** | 60.00% |
| **Recall** | 50.00% |
| **F1-Score** | 54.55% |
| **AUC** | **81.30%** |

**Full Classification Report:**

```
              precision    recall  f1-score   support

 No Diabetes       0.75      0.82      0.78       100
    Diabetes       0.60      0.50      0.55        54

    accuracy                           0.71       154
   macro avg       0.68      0.66      0.67       154
weighted avg       0.70      0.71      0.70       154
```

**Key Observations:**
- The model is better at identifying non-diabetic patients (recall = 82%) than diabetic ones (recall = 50%)
- In a clinical screening context, **recall is the most critical metric** — a false negative (missed diabetic patient) is far more costly than a false positive
- AUC of 0.813 indicates strong overall discriminating ability despite the moderate accuracy
- The precision-recall trade-off suggests room for threshold tuning to prioritise recall at the cost of some precision

---

## 🔮 Final Prediction

**Patient Profile:**

| Feature | Value |
|---|---|
| Glucose | 148 |
| BloodPressure | 72 |
| BMI | 33.6 |
| Age | 50 |
| Insulin | 0 → replaced with dataset median |
| Other features | Set to dataset medians |

**Result:**

```
Probability (No Diabetes) : 0.4172  (41.7%)
Probability (Diabetes)    : 0.5828  (58.3%)

PREDICTION: ⚠️  DIABETIC (1)
```

**Interpretation:** The model classifies this patient as likely diabetic. This aligns with clinical indicators: a fasting glucose of 148 mg/dL exceeds the ADA diagnostic threshold of ≥126 mg/dL, BMI 33.6 falls in the obese range (a significant diabetes risk factor), and age 50 is a higher-risk demographic. The moderate probability (58.3%) reflects uncertainty introduced by the imputed insulin and other median-filled features — a real clinical assessment would require complete diagnostic data.

> ⚠️ *This is a machine learning exercise. Clinical diagnosis must always be made by a licensed medical professional.*

---

## 🗂️ Project Structure

```
Kaggle-Pima-Indians-Diabetes-Database-Logistic-Regression-Project/
│
├── diabetes_logistic_regression.ipynb   # Main Jupyter notebook (full pipeline)
├── diabetes.csv                         # Dataset (Pima Indians Diabetes)
├── README.md                            # This file
│
└── images/                              # All visualisation assets
    ├── class_distribution.png
    ├── feature_distributions.png
    ├── correlation_heatmap.png
    ├── feature_importance.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── metrics_summary.png
```

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Run Locally
```bash
# Clone the repo
git clone https://github.com/Tosa9/Kaggle-Pima-Indians-Diabetes-Database-Logistic-Regression-Project.git
cd Kaggle-Pima-Indians-Diabetes-Database-Logistic-Regression-Project

# Launch Jupyter
jupyter notebook diabetes_logistic_regression.ipynb
```

### Run on Google Colab
1. Upload `diabetes.csv` to the Colab session using the Files panel
2. Open `diabetes_logistic_regression.ipynb` in Colab (File → Upload notebook)
3. Run All cells

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| Pandas & NumPy | Data loading, cleaning, manipulation |
| Scikit-learn | Model training, scaling, evaluation |
| Matplotlib & Seaborn | Visualisation |
| Jupyter Notebook | Interactive development environment |

---

## 👤 Author

**Omokhoa Oshose Tosayoname**  
Mechanical Engineering Student · University of Nigeria, Nsukka  
SPE Member · Data Science Intern @ Codveda Technologies

[![GitHub](https://img.shields.io/badge/GitHub-Tosa9-181717?logo=github)](https://github.com/Tosa9)
[![Twitter](https://img.shields.io/badge/Twitter-@Tosa__omokhoa-1DA1F2?logo=twitter)](https://twitter.com/Tosa_omokhoa)

---

*Built as part of the TechCrush AI/ML Bootcamp · 2026*
