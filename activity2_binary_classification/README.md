# Activity 2: Binary Classification Activity (Unit II)

**Course:** Regression and Classification Algorithms — CIE 2 Activity 2 (5 Marks)  
**Submission GitHub ID:** [https://github.com/complexiota](https://github.com/complexiota)

## Overview
This activity builds, validates, and interprets a **Logistic Regression** classifier for telecom customer churn prediction, highlighting probability calibration, class-imbalance awareness, and decision-threshold optimization.

## Dataset & Source
* **Name:** IBM Telco Customer Churn
* **Source:** Kaggle ([`blastchar/telco-customer-churn`](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)) / [IBM ICP4D Official Sample](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
* **File:** [`data/Telco-Customer-Churn.csv`](./data/Telco-Customer-Churn.csv) (`7,043` rows × `21` columns; `customerID` excluded from modeling)
* **Target ($y$):** `Churn` (`0 = No / Retained` [73.46%], `1 = Yes / Churned` [26.54%])

## Files Included
* [`Activity2_Binary_Classification.ipynb`](./Activity2_Binary_Classification.ipynb) — Fully executed Jupyter Notebook covering Steps 1–10 with confusion matrix, ROC & PR curves, threshold comparison, 1D/2D decision-behaviour plots, and Decision Log.

## Key Results (Unseen Stratified Test Set, $n = 1,409$)

| Model / Threshold | Predicted Positive | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority-Class Baseline | `0` | `0.7346` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | `0.5000` |
| Logistic Regression ($\tau = 0.70$) | `92` | `0.7658` | `0.7391` | `0.1818` | `0.9768` | `0.2918` | `0.8421` |
| Logistic Regression ($\tau = 0.50$) | `318` | `0.8055` | `0.6572` | `0.5588` | `0.8947` | `0.6040` | `0.8421` |
| **Logistic Regression ($\tau = 0.30$, Recommended)** | **`543`** | **`0.7495`** | **`0.5193`** | **`0.7540`** | **`0.7478`** | **`0.6150`** | **`0.8421`** |

* **Confusion Matrix ($\tau = 0.50$):** `TP = 209`, `FP = 109`, `FN = 165`, `TN = 926`.
* **Overfitting Check:** Training vs. Test Accuracy (`0.8055` vs `0.8055`) and ROC-AUC (`0.8492` vs `0.8421`) confirm zero overfitting.
* **Recommended Threshold ($\tau = 0.30$):** Captures `75.40%` of churning customers and achieves the highest F1 (`0.6150`), aligning with the higher business cost of a False Negative (lost customer lifetime value) relative to a False Positive (low-cost retention offer).
