# Advanced Statistical Modeling in Python

This repository contains a collection of Python scripts that demonstrate key statistical methods using **Statsmodels**, **NumPy**, **Matplotlib**, **Seaborn**, and **Scikit-learn**.  
The code is structured around six main questions (Q1 – Q6) covering topics such as linear regression, logistic regression, bootstrapping, time series analysis, PCA, cross-validation, and two-stage least squares (2SLS).  

A **detailed PDF write-up** is included in the repository to accompany the code.

---

## Features

### Q1. Exploratory Data Analysis and Linear Regression
- Histograms, scatter plots, and violin plots using the **Duncan dataset**.
- OLS regression with education and income as predictors for prestige.
- Residual error analysis via histogram.

### Q2. Logistic Regression Modeling
- Logistic regression for predicting professional occupation.
- Individual regressions using income, education, and prestige.
- Coefficient significance via p-values.

### Q3. Bootstrapping for OLS Estimation
- Synthetic data generation with correlated predictors.
- Bootstrapped sampling to estimate regression coefficients.
- Histograms of coefficient distributions.

### Q4. Time Series Analysis on Nile River Flow
- Autocorrelation (ACF) and partial autocorrelation (PACF) plots.
- AR(p) model fitting and out-of-sample forecasting.
- RMSE calculation for forecast performance.

### Q5. Logistic Regression with Cross-validation and PCA
- ROC AUC evaluation on training/test splits.
- 5-fold cross-validation using logistic regression.
- Dimensionality reduction via PCA with varying components (20, 50, 100).
- Performance comparison using mean and standard deviation of AUC.

### Q6. Two-Stage Least Squares (2SLS)
- Assessing instrument strength via first-stage regression (F-statistic).
- Estimating X̂ = E[X|Z] and fitting second-stage regression.
- Deriving the reduced-form estimator for β₁.

---

## Technologies Used
- **Python 3**
- **Statsmodels**
- **NumPy / Pandas**
- **Matplotlib / Seaborn**
- **Scikit-learn**

---

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/statsmodels-advanced-analysis.git
   cd statsmodels-advanced-analysis
