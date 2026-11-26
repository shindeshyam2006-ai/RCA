# CIE 2: Regression and Classification Algorithms (Unit I & Unit II)

**Institution:** Zeal Education Society's Zeal College of Engineering and Research, Narhe, Pune  
**Department:** Artificial Intelligence & Data Science (T.Y. B.Tech, Semester V, AY 2026–27)  
**Course:** Regression and Classification Algorithms (CIE 2 Activities 1 & 2)  
**Submission GitHub ID:** [https://github.com/complexiota](https://github.com/complexiota)

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── activity1_multiple_linear_regression/
│   ├── Activity1_Multiple_Linear_Regression.ipynb   # Executed notebook with plots & full analysis
│   ├── manual_calculation_worksheet.md              # Step-by-step Normal Equations worksheet
│   ├── README.md                                    # Activity 1 summary & key results
│   └── data/
│       └── california_housing.csv                   # 20,640 rows × 9 numerical features
└── activity2_binary_classification/
    ├── Activity2_Binary_Classification.ipynb        # Executed notebook with plots & full analysis
    ├── README.md                                    # Activity 2 summary & key results
    └── data/
        └── Telco-Customer-Churn.csv                 # 7,043 rows × 21 features
```

---

## Activities Completed & Verified Key Results

### 1. Activity 1 — Multiple Linear Regression Worksheet (Unit I)
* **Folder:** [`activity1_multiple_linear_regression/`](./activity1_multiple_linear_regression/)
* **Dataset:** California Housing (1990 U.S. Census Block Groups; Pace & Barry, 1997 / Kaggle `camnugent/california-housing-prices`), `20,640` rows × `9` numerical columns, zero PII.
* **Work Completed:**
  * Full exploratory analysis, 8-panel scatter grid with OLS trendlines, $9 \times 9$ correlation heatmap, and multicollinearity screening (`Latitude`/`Longitude` $r = -0.9247$, `AveRooms`/`AveBedrms` $r = +0.8476$).
  * Complete hand-calculated **Normal Equations** $(\mathbf{X}^T\mathbf{X})\mathbf{b} = \mathbf{X}^T\mathbf{y}$ on a 6-observation, 2-feature sample (`MedInc`, `HouseAge`), verified to $< 10^{-15}$ against `scikit-learn`.
  * 80:20 train/test split (`16,512` train / `4,128` test) comparing Naive Mean Baseline, Single-Feature OLS (`MedInc`), and 8-Feature Multiple Linear Regression.
  * Standardized $\beta$ interpretation, residual diagnostics (Residuals vs. Predicted, Histogram, Q-Q plot, 45° Predicted vs. Actual), VIF analysis (`Latitude = 9.206`, `Longitude = 8.876`, `AveRooms = 7.917`, `AveBedrms = 6.609`) with ablation check, OLS assumption audit, Decision Log, and in-range new prediction.
* **Key Test Results ($n = 4,128$):**
  * **Naive Mean Baseline:** `RMSE = $114,486`, `R² = -0.0002`
  * **Single-Feature OLS (`MedInc`):** `RMSE = $84,209`, `MAE = $62,991`, `R² = 0.4589`, `Adjusted R² = 0.4587`
  * **Multiple Linear Regression (8 features):** **`RMSE = $74,558`**, **`MAE = $53,320`**, **`R² = 0.5758`**, **`Adjusted R² = 0.5750`**

### 2. Activity 2 — Binary Classification Activity (Unit II)
* **Folder:** [`activity2_binary_classification/`](./activity2_binary_classification/)
* **Dataset:** IBM Telco Customer Churn (Kaggle `blastchar/telco-customer-churn` / IBM official mirror), `7,043` rows × `21` columns (`73.46%` Retained / `26.54%` Churned), `customerID` dropped.
* **Work Completed:**
  * Data quality audit uncovering 11 whitespace missing `TotalCharges` rows (`tenure == 0`) and quantifying moderate class imbalance.
  * **80:20 stratified split** (`5,634` train / `1,409` test) **before** fitting median imputation, `OneHotEncoder(drop="first")`, and `StandardScaler` inside a leak-free `ColumnTransformer`.
  * Sigmoid function explanation & plot, L2-regularized Logistic Regression training (`30` encoded features), log-odds & odds-ratio interpretation.
  * Confusion matrix (`TP=209, FP=109, FN=165, TN=926` at $\tau=0.5$), full classification report, majority-class baseline comparison, **ROC curve**, **Precision–Recall curve**, **Threshold Comparison (`0.3, 0.5, 0.7`)**, train-vs-test overfitting check, 1D/2D decision-behaviour visualizations, Decision Log, and new customer scoring.
* **Key Test Results ($n = 1,409$):**
  * **Majority-Class Baseline:** `Accuracy = 0.7346`, `Recall = 0.0000`, `F1 = 0.0000`, `ROC-AUC = 0.5000`
  * **Logistic Regression ($\tau = 0.50$):** **`Accuracy = 0.8055`**, **`Precision = 0.6572`**, **`Recall = 0.5588`**, **`Specificity = 0.8947`**, **`F1 = 0.6040`**, **`ROC-AUC = 0.8421`**
  * **Recommended Threshold ($\tau = 0.30$):** **`Recall = 0.7540`**, **`F1 = 0.6150`**, `Precision = 0.5193`, `Accuracy = 0.7495` (justified by asymmetric False Negative CLV loss vs. False Positive retention-offer cost).

---

## How to Reproduce Locally

```bash
pip install -r requirements.txt
jupyter notebook
```
All random seeds are fixed (`RANDOM_STATE = 42`), and every notebook executes cleanly top-to-bottom with zero external secrets or API keys required.
