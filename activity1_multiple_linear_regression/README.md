# Activity 1: Multiple Linear Regression Worksheet (Unit I)

**Course:** Regression and Classification Algorithms — CIE 2 Activity 1 (5 Marks)  
**Submission GitHub ID:** [https://github.com/complexiota](https://github.com/complexiota)

## Overview
This activity builds and diagnoses an end-to-end **Multiple Linear Regression** model from the perspective of a real-estate market analyst estimating district-level median house values in California.

## Dataset & Source
* **Name:** California Housing Dataset (1990 U.S. Census Block Groups)
* **Source:** Pace & Barry (1997), StatLib / Kaggle mirror ([`camnugent/california-housing-prices`](https://www.kaggle.com/datasets/camnugent/california-housing-prices))
* **File:** [`data/california_housing.csv`](./data/california_housing.csv) (`20,640` rows × `9` numerical columns; no PII or ID columns)
* **Target ($y$):** `MedHouseVal` (Median House Value in `$100,000` USD)
* **Inputs ($X_1 \dots X_8$):** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`

## Files Included
* [`Activity1_Multiple_Linear_Regression.ipynb`](./Activity1_Multiple_Linear_Regression.ipynb) — Fully executed Jupyter Notebook covering Steps 1–10 with inline plots and Decision Log.
* [`manual_calculation_worksheet.md`](./manual_calculation_worksheet.md) — Complete step-by-step Normal Equations worksheet for the 6-observation, 2-feature sample (`MedInc`, `HouseAge`), verified against `scikit-learn` to `< 1e-15`.

## Key Results (Unseen Test Set, $n = 4,128$)

| Model | Test MAE | Test RMSE | Test $R^2$ | Test Adjusted $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| Naive Mean Baseline ($p=0$) | \$90,607 | \$114,486 | `-0.0002` | `-0.0002` |
| Single-Feature OLS (`MedInc`, $p=1$) | \$62,991 | \$84,209 | `0.4589` | `0.4587` |
| **Multiple Linear Regression ($p=8$)** | **\$53,320** | **\$74,558** | **`0.5758`** | **`0.5750`** |

* **Multicollinearity (VIF):** `Latitude` (`9.206`), `Longitude` (`8.876`), `AveRooms` (`7.917`), and `AveBedrms` (`6.609`) show strong collinearity; dropping `AveBedrms` in an ablation check yields `Test R² = 0.5823`, `Adjusted R² = 0.5816`, `RMSE = 0.7398`.
* **New In-Range District Prediction:** `2.3260` (`$232,597` USD).
