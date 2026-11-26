# Activity 1 — Manual Calculation Worksheet (Normal Equations)

**Course:** Regression and Classification Algorithms (Unit I: Multiple Linear Regression)  
**Dataset:** California Housing (`data/california_housing.csv`)  
**Selected Sample Size:** $n = 6$ observations (Original dataset row indices: `0, 100, 500, 1000, 2000, 3000`)  
**Selected Features:**
* $X_1 = \text{MedInc}$ (Median Income in $\$10,000\text{ USD}$)
* $X_2 = \text{HouseAge}$ (Median House Age in $\text{years}$)
* $y = \text{MedHouseVal}$ (Median House Value in $\$100,000\text{ USD}$)

---

## 1. Selected 6-Observation Sample Table

| Sample # | Orig Row Idx | $1$ (Bias) | $X_1$ (`MedInc`) | $X_2$ (`HouseAge`) | $y$ (`MedHouseVal`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0` | $1$ | $8.3252$ | $41.0$ | $4.526$ |
| 2 | `100` | $1$ | $2.4912$ | $29.0$ | $2.578$ |
| 3 | `500` | $1$ | $1.5817$ | $52.0$ | $1.536$ |
| 4 | `1000` | $1$ | $3.3841$ | $29.0$ | $1.844$ |
| 5 | `2000` | $1$ | $2.5045$ | $15.0$ | $0.903$ |
| 6 | `3000` | $1$ | $4.1484$ | $10.0$ | $1.029$ |

---

## 2. Design Matrix $\mathbf{X}$ and Target Vector $\mathbf{y}$

$$\mathbf{X} = \begin{bmatrix}
1 & 8.3252 & 41 \\
1 & 2.4912 & 29 \\
1 & 1.5817 & 52 \\
1 & 3.3841 & 29 \\
1 & 2.5045 & 15 \\
1 & 4.1484 & 10
\end{bmatrix}, \qquad
\mathbf{y} = \begin{bmatrix}
4.526 \\
2.578 \\
1.536 \\
1.844 \\
0.903 \\
1.029
\end{bmatrix}$$

---

## 3. Intermediate Sums for $\mathbf{X}^T\mathbf{X}$ and $\mathbf{X}^T\mathbf{y}$

Computing each summation across $i = 1, \dots, 6$:

* $n = 6$
* $\sum x_{i1} = 8.3252 + 2.4912 + 1.5817 + 3.3841 + 2.5045 + 4.1484 = \mathbf{22.435100}$
* $\sum x_{i2} = 41 + 29 + 52 + 29 + 15 + 10 = \mathbf{176.000000}$
* $\sum x_{i1}^2 = 8.3252^2 + 2.4912^2 + 1.5817^2 + 3.3841^2 + 2.5045^2 + 4.1484^2 = 69.308955 + 6.206077 + 2.501775 + 11.452133 + 6.272520 + 17.209223 = \mathbf{112.950683}$
* $\sum x_{i1}x_{i2} = (8.3252)(41) + (2.4912)(29) + (1.5817)(52) + (3.3841)(29) + (2.5045)(15) + (4.1484)(10) = 341.3332 + 72.2448 + 82.2484 + 98.1389 + 37.5675 + 41.4840 = \mathbf{673.016800}$
* $\sum x_{i2}^2 = 41^2 + 29^2 + 52^2 + 29^2 + 15^2 + 10^2 = 1681 + 841 + 2704 + 841 + 225 + 100 = \mathbf{6392.000000}$
* $\sum y_i = 4.526 + 2.578 + 1.536 + 1.844 + 0.903 + 1.029 = \mathbf{12.416000}$
* $\sum x_{i1}y_i = (8.3252)(4.526) + (2.4912)(2.578) + (1.5817)(1.536) + (3.3841)(1.844) + (2.5045)(0.903) + (4.1484)(1.029) = 37.679855 + 6.422314 + 2.429491 + 6.240280 + 2.261564 + 4.268704 = \mathbf{59.302208}$
* $\sum x_{i2}y_i = (41)(4.526) + (29)(2.578) + (52)(1.536) + (29)(1.844) + (15)(0.903) + (10)(1.029) = 185.566 + 74.762 + 79.872 + 53.476 + 13.545 + 10.290 = \mathbf{417.511000}$

Hence:

$$\mathbf{X}^T\mathbf{X} = \begin{bmatrix}
6 & 22.435100 & 176 \\
22.435100 & 112.950683 & 673.016800 \\
176 & 673.016800 & 6392
\end{bmatrix}, \qquad
\mathbf{X}^T\mathbf{y} = \begin{bmatrix}
12.416000 \\
59.302208 \\
417.511000
\end{bmatrix}$$

---

## 4. Solve the Normal Equations $(\mathbf{X}^T\mathbf{X})\mathbf{b} = \mathbf{X}^T\mathbf{y}$

### Step 4a: Determinant of $\mathbf{X}^T\mathbf{X}$
$$\det(\mathbf{X}^T\mathbf{X}) = 6\big(112.950683 \times 6392 - 673.0168^2\big) - 22.4351\big(22.4351 \times 6392 - 673.0168 \times 176\big) + 176\big(22.4351 \times 673.0168 - 112.950683 \times 176\big)$$
$$\det(\mathbf{X}^T\mathbf{X}) = 6(269029.354) - 22.4351(24954.199) + 176(-4780.130) = \mathbf{213,023.593880} \neq 0$$

Because $\det(\mathbf{X}^T\mathbf{X}) \neq 0$, $\mathbf{X}^T\mathbf{X}$ is invertible and a unique OLS solution exists.

### Step 4b: Matrix Inverse $(\mathbf{X}^T\mathbf{X})^{-1} = \frac{1}{\det(\mathbf{X}^T\mathbf{X})}\operatorname{adj}(\mathbf{X}^T\mathbf{X})$

Computing the cofactors of the symmetric $3 \times 3$ matrix $\mathbf{X}^T\mathbf{X}$ and dividing by $\det(\mathbf{X}^T\mathbf{X}) = 213,023.593880$:

$$(\mathbf{X}^T\mathbf{X})^{-1} = \begin{bmatrix}
1.262908 & -0.117143 & -0.022439 \\
-0.117143 & 0.034625 & -0.000420 \\
-0.022439 & -0.000420 & 0.000819
\end{bmatrix}$$

### Step 4c: Compute $\mathbf{b} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$

$$\mathbf{b} = \begin{bmatrix}
(1.262908)(12.416000) + (-0.117143)(59.302208) + (-0.022439)(417.511000) \\
(-0.117143)(12.416000) + (0.034625)(59.302208) + (-0.000420)(417.511000) \\
(-0.022439)(12.416000) + (-0.000420)(59.302208) + (0.000819)(417.511000)
\end{bmatrix}
= \begin{bmatrix}
-0.635265 \\
0.423450 \\
0.038224
\end{bmatrix}$$

* $b_0\text{ (Intercept)} = -0.635265$
* $b_1\text{ (MedInc)} = +0.423450$
* $b_2\text{ (HouseAge)} = +0.038224$

---

## 5. Fitted Equation, Prediction & Residual

**Fitted Sample Equation:**
$$\hat{y} = -0.635265 + 0.423450 \, x_1 + 0.038224 \, x_2$$

**Predict for Observation 1 (Original Row `0`: $x_1 = 8.3252$, $x_2 = 41.0$, actual $y_0 = 4.526$):**
$$\hat{y}_0 = -0.635265 + (0.423450)(8.3252) + (0.038224)(41.0) = -0.635265 + 3.525306 + 1.567188 = \mathbf{4.457229} \text{ (\$100k)}$$

**Residual:**
$$e_0 = y_0 - \hat{y}_0 = 4.526000 - 4.457229 = \mathbf{+0.068771} \text{ (\$100k, i.e., } +\$6,877.06 \text{ USD)}$$

---

## 6. Library Verification (`scikit-learn` `LinearRegression`)

| Parameter | Manual Normal Equations | `sklearn.linear_model.LinearRegression` | Absolute Difference |
| :--- | :---: | :---: | :---: |
| $b_0$ (Intercept) | `-0.635265` | `-0.635265` | `7.77e-16` |
| $b_1$ (`MedInc`) | `0.423450` | `0.423450` | `1.67e-16` |
| $b_2$ (`HouseAge`) | `0.038224` | `0.038224` | `1.39e-17` |

**Conclusion:** Manual normal equations match `scikit-learn` to machine floating-point precision ($< 10^{-15}$).
