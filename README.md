# Coefficient Stability in Ridge Regression

A computational study of coefficient and prediction stability in linear regression, with a focus on ill-conditioned systems, multicollinearity, and the effect of regularisation.

## Overview

Ordinary Least Squares (OLS) regression can become highly sensitive to small changes in the training data when features are strongly correlated. Ridge regression addresses this issue by introducing an L2 regularisation penalty, which can improve the stability of estimated coefficients.

This project investigates how ridge regularisation affects coefficient stability and prediction sensitivity under different data conditions.

## Objectives

- Study coefficient instability in ill-conditioned linear systems.
- Compare OLS and Ridge regression under perturbations in the response variable.
- Examine the relationship between regularisation strength and coefficient sensitivity.
- Compare prediction sensitivity across correlated and independent feature populations.
- Evaluate Ridge regression on the UCI Concrete Compressive Strength dataset.

## Experiments

### 1. Synthetic Data Setup and Ridge Traces
Constructs synthetic datasets with correlated features and examines coefficient paths across different regularisation strengths.

### 2. Coefficient and Prediction Sensitivity
Studies the effect of perturbations in the training response on estimated coefficients and predictions. Compares OLS and Ridge regression across a range of regularisation parameters.

### 3. Sensitivity Across Different Populations
Investigates prediction sensitivity on correlated and independent test populations to understand how data structure influences model behaviour.

### 4. Real-World Dataset Analysis
Applies Ridge regression to the UCI Concrete Compressive Strength dataset. Uses training-only standardisation, validation-based regularisation selection, and a separate test set to evaluate model performance and sensitivity.

## Repository Structure

```text
coefficient-stability-in-ridge-regression/
│
├── synthetic_data_setup.py
├── coefficient_prediction_sensitivity.py
├── population_sensitivity_analysis.py
├── concrete_ridge_analysis.py
│
├── concrete_data.csv
├── coefficient_sensitivity_summary.pdf
│
├── ridge_coefficient_traces.png
├── coefficient_prediction_sensitivity.png
├── concrete_dataset_results.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Requirements

- Python 3
- NumPy
- Matplotlib

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run the experiments in the following order:

```bash
python synthetic_data_setup.py
python coefficient_prediction_sensitivity.py
python population_sensitivity_analysis.py
python concrete_ridge_analysis.py
```

## Tools and Technologies

- Python
- NumPy
- Matplotlib
- Linear Algebra
- Statistical Modelling
- Ridge Regression
- Sensitivity Analysis

## Key Concepts

- Ordinary Least Squares (OLS)
- L2 Regularisation
- Multicollinearity
- Ill-conditioned Systems
- Coefficient Stability
- Prediction Sensitivity
- Model Validation

## Status

Project work and computational analysis.

---

**Author:** Daksh Bajpai  
**Institution:** Indian Institute of Technology Delhi
