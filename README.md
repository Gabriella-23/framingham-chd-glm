# 10-Year Coronary Heart Disease Risk Prediction (Framingham Heart Study)

A statistical modeling project using a **Binomial Generalized Linear Model (Logistic Regression)** to predict the 10-year risk of coronary heart disease (`TenYearCHD`) from clinical, demographic, and behavioral factors.

## Project Objective

Cardiovascular diseases are the leading cause of death worldwide (19.8M estimated deaths in 2022, WHO). This project investigates how well routine consultation measurements (blood pressure, glucose, cholesterol, smoking, age) can predict 10-year CHD onset while preserving full clinical interpretability via **Odds Ratios**.

## Dataset & Preprocessing

* **Source:** [Framingham Heart Study dataset (Kaggle)](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset)
* **Size:** **4,240** patients, **16** variables (**644** positive cases, i.e., **15.19%** prevalence).
* **Medical Consistency Checks:** verified zero duplicates, `sysBP > diaBP`, all patients on `BPMeds` flagged as hypertensive, and non-smokers reporting `0` cigarettes/day.
* **Domain-Aware Imputation (582 incomplete rows / 13.7%):**
  * `glucose` (388 NA): imputed with group-specific median (**78 mg/dL** for non-diabetics vs. **145 mg/dL** for diabetics).
  * `cigsPerDay` (29 NA, all active smokers): imputed with smokers' median (**20 cig/day**).
  * `BPMeds` (53 NA): mode (`0`). `education`, `totChol`, `BMI`, `heartRate`: overall medians.
* **Confounding Effect Discovery:** `currentSmoker` alone appears insignificant (*p* = 0.221) because smokers in the cohort are younger (*r* = −0.214 with `age`). Controlling for age reveals `cigsPerDay` as highly significant.

## Methodology

* **Model:** Binomial GLM (`statsmodels`) fitted via IRLS. Three link functions were compared (`logit`, `probit`, `cloglog`); **logit** achieved the lowest AIC/BIC and yields directly interpretable Odds Ratios.
* **Multicollinearity:** All Variance Inflation Factors (VIF) remained below 4 (max **3.77** for `sysBP`).
* **Feature Selection:** Backward elimination based on **AIC** reduced the model from 15 to **8 variables** (`male`, `age`, `cigsPerDay`, `prevalentStroke`, `prevalentHyp`, `totChol`, `sysBP`, `glucose`), lowering AIC from **3,241.73** to **3,229.87** (LRT: ΔD = **2.14**, df = 7, *p* = **0.9516**).
* **Validation:** 80/20 stratified train/test split + **10-fold stratified cross-validation**.

## Key Results

### Significant Odds Ratios (Final GLM)

| Variable | Variation | Odds Ratio | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| `prevalentStroke` | Yes vs. No | **2.76** | [1.17, 6.52] | 0.0203 |
| `age` | +10 years | **1.88** | [1.67, 2.11] | < 0.0001 |
| `male` | Male vs. Female | **1.66** | [1.37, 2.01] | < 0.0001 |
| `cigsPerDay` | +20 cig/day | **1.52** | [1.31, 1.77] | < 0.0001 |
| `sysBP` | +20 mmHg | **1.31** | [1.18, 1.45] | < 0.0001 |
| `glucose` | +20 mg/dL | **1.17** | [1.10, 1.25] | < 0.0001 |

*(Note: `prevalentHyp` and `totChol` are retained by AIC despite p-values slightly above 0.05.)*

### Model Diagnostics & Predictive Performance

* **Goodness-of-fit:** Pearson dispersion = **0.9996**; Hosmer-Lemeshow calibration *p* = **0.0623**; max Cook's distance = **0.020** (no influential outliers).
* **Discrimination:** Test **ROC-AUC = 0.703** | 10-fold CV **ROC-AUC = 0.727 ± 0.033**.
* **Calibration:** **Brier score = 0.121** (vs. 0.129 for a constant baseline predicting 15.19%).
* **Decision Threshold Optimization (Youden's J):**
  * Default threshold (`0.50`): **4.7%** sensitivity (misses >95% of cases).
  * Optimal Youden threshold (`0.163`): **60.5%** sensitivity and **71.1%** specificity — far more suited for medical screening.

## Repository Structure

* `glm_framingham.ipynb`: full analysis notebook (EDA, imputation, GLM fitting, backward AIC selection, diagnostics, ROC/Youden evaluation, and `age:cigsPerDay` interaction test).
* `glm_framingham.py`: standalone Python script reproducing the full pipeline and generating figures.
* `report/Memoire_GLM_Framingham.pdf`: detailed project report.
* `report/Projet_GLM_Framingham_Groupe5.pptx`: presentation slides.

## Tech Stack

Python, `statsmodels`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`.
