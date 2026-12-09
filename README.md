# Water Quality Prediction and Analysis Using Machine Learning

**VOIS AICTE Batch 2 (2026-2027)**

A complete, reproducible Machine Learning project that predicts whether a water sample is
**Potable (1)** or **Non-Potable (0)** from nine physical and chemical water quality parameters.

> **Author:** **Anand Kumar Prajapati** · **AICTE Student ID:** _[AICTE Student ID]_ · **College:** **Rajarshi School of Management & Technology, Varanasi, Uttar Pradesh**

---

## 1. Project Overview

Access to safe drinking water is essential for public health. Water quality is described by several
measurable parameters (pH, hardness, dissolved solids, chloramines, sulfate, conductivity, organic
carbon, trihalomethanes and turbidity). This project builds a data-driven screening system that
analyzes these parameters with Machine Learning and predicts the potability of a sample.

The project demonstrates the **complete ML lifecycle**: data loading, exploration, cleaning,
visualization, preprocessing, model training, comparison, evaluation, feature-importance analysis,
sample prediction, model persistence and documentation.

## 2. Problem Statement

Water potability depends on many chemical and physical factors acting together, and raw spreadsheets
do not reveal how those measurements relate to potability. The dataset also contains **missing values**
and an **imbalanced class distribution** (~61% non-potable, ~39% potable). The task is to clean and
prepare the data correctly, train classification models, and evaluate how accurately they predict the
`Potability` label.

## 3. Objectives

- Inspect and understand the original dataset (rows, columns, types, missing values, duplicates).
- Perform thorough Exploratory Data Analysis (EDA) and create professional visualizations.
- Handle missing values with **median imputation inside a leak-free pipeline**.
- Train and compare **Logistic Regression**, **Decision Tree** and **Random Forest**.
- Evaluate with Accuracy, Precision, Recall, F1-score and Confusion Matrices.
- Identify the most influential features using Random Forest feature importance.
- Provide a working sample prediction and save the trained model for reuse.

## 4. Dataset Description

`water_potability.csv` — **3276 rows × 10 columns**, no duplicate records.

| # | Column | Description | Missing values |
|---|--------|-------------|----------------|
| 1 | ph | pH value of water | ✔ (491) |
| 2 | Hardness | Capacity to precipitate soap (mg/L) | — |
| 3 | Solids | Total dissolved solids (ppm) | — |
| 4 | Chloramines | Amount of chloramines (ppm) | — |
| 5 | Sulfate | Amount of sulfate (mg/L) | ✔ (781) |
| 6 | Conductivity | Electrical conductivity (µS/cm) | — |
| 7 | Organic_carbon | Organic carbon content (ppm) | — |
| 8 | Trihalomethanes | Amount of trihalomethanes (µg/L) | ✔ (162) |
| 9 | Turbidity | Measure of light emission (NTU) | — |
| 10 | **Potability** | **Target — 1 = Potable, 0 = Non-Potable** | — |

## 5. Technologies Used

| Category | Tools |
|----------|-------|
| Language | Python 3.11 |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Notebook | Jupyter Notebook |
| Model persistence | Joblib |
| Web application | Streamlit |
| Version control | Git / GitHub |

## 6. Machine Learning Algorithms

- **Logistic Regression** — a linear model that estimates class probability via a sigmoid function.
  Fast, interpretable and a solid baseline.
- **Decision Tree** — recursively splits data on the most informative feature thresholds. Interpretable
  but prone to overfitting (depth limited).
- **Random Forest** — an ensemble of decorrelated decision trees whose votes are averaged, reducing
  variance and generally improving generalisation.

All models share the **same stratified 80:20 train–test split** (`random_state=42`) and the **same
preprocessing pipeline** (median imputation + StandardScaler).

## 7. Project Architecture

```
Raw CSV ─▶ EDA & Visualization ─▶ Cleaning (median imputation, no row deletion)
        ─▶ Train/Test Split (stratified 80:20) ─▶ Preprocessing Pipeline
        ─▶ Model Training (LR / DT / RF) ─▶ Evaluation & Comparison
        ─▶ Feature Importance ─▶ Sample Prediction ─▶ Save Model (.pkl + .json)
        ─▶ Streamlit App
```

## 8. Installation

```bash
# 1. Clone / download the project
cd "Water Quality Prediction and Analysis"

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 9. Execution Instructions

**Run the notebook (primary deliverable):**

```bash
jupyter notebook Water_Quality_Prediction.ipynb
# then: Kernel ▸ Restart & Run All
```

Or execute it head-less from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace Water_Quality_Prediction.ipynb
```

**Run the Streamlit application:**

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## 10. Results and Model Comparison

Actual test-set results (656 held-out samples, positive class = Potable):

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.6098 | 0.0000 | 0.0000 | 0.0000 |
| Decision Tree | 0.6463 | 0.6429 | 0.2109 | 0.3176 |
| **Random Forest** | **0.6738** | **0.7386** | **0.2539** | **0.3779** |

**Best model: Random Forest** (highest F1-score and best accuracy).

> **Honest note:** Logistic Regression collapses to the majority class on this dataset with default
> settings (no `class_weight` balancing), so it predicts "Non-Potable" for every sample and scores
> 0 precision/recall on the potable class. This reflects the **weak signal** in the data rather than a
> coding error. The dataset's individual feature–target correlations are extremely small, which caps
> the achievable performance for all models. Accuracy alone is misleading here because of the class
> imbalance; F1-score and the confusion matrices are the more informative metrics.

### Top feature importances (Random Forest)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Sulfate | 0.160 |
| 2 | ph | 0.147 |
| 3 | Hardness | 0.127 |
| 4 | Chloramines | 0.116 |
| 5 | Solids | 0.111 |
| 6 | Conductivity | 0.091 |
| 7 | Turbidity | 0.083 |
| 8 | Trihalomethanes | 0.082 |
| 9 | Organic_carbon | 0.082 |

Importance is spread fairly evenly across all nine parameters — no single measurement dominates.
Feature importance describes **model behaviour, not scientific causation**.

## 11. Sample Prediction

Using the saved Random Forest model on a real held-out test sample:

```
Water Quality Parameter Input:
---------------------------------------------
                ph: NaN (imputed)
          Hardness: 188.7436
            Solids: 19037.4626
       Chloramines: 6.0342
           Sulfate: NaN (imputed)
      Conductivity: 388.0659
    Organic_carbon: 15.1491
   Trihalomethanes: 78.4994
         Turbidity: 2.7237
---------------------------------------------
Selected model      : Random Forest
Predicted class     : 0 (1 = Potable, 0 = Non-Potable)
Prediction probability [Non-Potable, Potable]: [0.7017, 0.2983]
Actual class (held-out): 1
```

In this example the model predicted *Non-Potable* while the true label was *Potable* — a false
negative. This is consistent with the low recall reported above and honestly illustrates the
limitations of the dataset.

> **Disclaimer:** This Machine Learning model provides an educational prediction based on the supplied
> dataset. It does not replace certified laboratory testing or official drinking water quality
> standards.

## 12. Folder Structure

```
Water Quality Prediction and Analysis/
├── Water_Quality_Prediction.ipynb          # Main deliverable (executed)
├── water_potability.csv                     # Original dataset
├── water_quality_model.pkl                  # Saved trained pipeline
├── model_metadata.json                      # Model metadata & metrics
├── README.md                                # This file
├── requirements.txt                         # Dependencies
├── .gitignore
├── app.py                                   # Streamlit application
└── results/
    ├── potability_distribution.png
    ├── missing_values_heatmap.png
    ├── correlation_heatmap.png
    ├── feature_distributions.png
    ├── feature_comparison_by_potability.png
    ├── outlier_inspection.png
    ├── model_comparison.png
    ├── confusion_matrix_logistic_regression.png
    ├── confusion_matrix_decision_tree.png
    ├── confusion_matrix_random_forest.png
    ├── feature_importance.png
    ├── model_comparison.csv
    └── feature_importance.csv
```

## 13. Limitations

- The dataset has a **weak signal**; individual feature–target correlations are very small, limiting
  maximum achievable accuracy.
- It is **imbalanced**, so models tend to favour the majority (non-potable) class.
- No location, time or source metadata — generalisation to other regions/seasons is uncertain.
- Missing values are imputed statistically (median), not measured.
- **The model is not a substitute for certified laboratory water testing.**

## 14. Future Scope

- Real-time water quality monitoring with **IoT sensors**.
- **Larger and more diverse** datasets for better generalisation.
- **Advanced models** (Gradient Boosting, XGBoost, LightGBM) with hyperparameter tuning.
- **Explainability** (SHAP) and anomaly detection for abnormal readings.
- Cloud deployment with **alerting** for unsafe readings.

## 15. Conclusion

This project delivered a complete, reproducible Machine Learning workflow for water potability
prediction, from data loading and cleaning through EDA, model training, comparison and deployment.
The results are reported honestly: the models form a useful **educational screening tool**, but the
weak signal in the dataset means predictions must never be treated as proof of drinking-water safety.

---

## Uploading to GitHub

```bash
git init
git add .
git commit -m "Water Quality Prediction and Analysis - VOIS AICTE Batch 2"
git branch -M main
git remote add origin https://github.com/<your-username>/Water-Quality-Prediction-and-Analysis.git
git push -u origin main
```

Replace `<your-username>` with your GitHub username. Do not commit secrets or personal credentials.
