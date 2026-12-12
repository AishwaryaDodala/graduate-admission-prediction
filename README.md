# Predicting Admission into UCLA


## Project Definition

This project builds a regression pipeline in Python to estimate an applicant's probability of graduate admission into UCLA (`Probability` / `Chance of Admit`) based on academic scores, application components, and research background[cite: 1]. It compares multiple regression algorithms using cross-validation and hyperparameter tuning to select an interpretable baseline model for admission probability estimation[cite: 1].

---

## Dataset Overview

The project uses `admission_predict.csv`, containing **500 applicant records** and **9 columns** with no missing (`NaN`) values[cite: 1].

* **Target Variable:** `Probability` (renamed from `Chance of Admit `, ranging from `0.34` to `0.97`, mean `0.72`)[cite: 1]
* **Features:**
  * `GRE` (from `GRE Score`): mean `316.47`, range `290`–`340`[cite: 1]
  * `TOEFL` (from `TOEFL Score`): mean `107.19`, range `92`–`120`[cite: 1]
  * `University Rating`: mean `3.11`, scale `1`–`5`[cite: 1]
  * `SOP` (Statement of Purpose strength): mean `3.37`, scale `1.0`–`5.0`[cite: 1]
  * `LOR` (Letter of Recommendation strength, from `LOR `): mean `3.48`, scale `1.0`–`5.0`[cite: 1]
  * `CGPA`: mean `8.58`, range `6.80`–`9.92`[cite: 1]
  * `Research`: binary indicator (`0` or `1`), with `56%` of records having research experience (`1`)[cite: 1]
* **Identifier Column:** `Serial No.` (dropped prior to model training)[cite: 1]

---

## Methodology

1. **Exploratory Data Analysis (EDA):** Inspected dataset shape, column names, data types, null values, summary statistics, and plotted histograms for `GRE`, `TOEFL`, `University Rating`, `SOP`, `LOR`, `CGPA`, and `Research`[cite: 1].
2. **Data Cleaning & Preprocessing:** Standardized column names (`GRE`, `TOEFL`, `LOR`, `Probability`), removed `Serial No.`, created a deep copy (`df_copy`), checked for zero values across feature columns (none converted to `NaN`), and separated features (`X`) from the target (`y`)[cite: 1].
3. **Model Selection (`GridSearchCV`):** Evaluated six regressors using 5-fold cross-validation (`cv=5`):
   * `LinearRegression` (`{'normalize': True}`): `~0.8108`[cite: 1]
   * `RandomForestRegressor` (`{'n_estimators': 15}`): `~0.7688`[cite: 1]
   * `KNeighborsRegressor` (`{'n_neighbors': 20}`): `~0.7230`[cite: 1]
   * `SVR` (`{'gamma': 'scale'}`): `~0.6541`[cite: 1]
   * `DecisionTreeRegressor` (`{'criterion': 'mse', 'splitter': 'random'}`): `~0.5868`[cite: 1]
   * `Lasso` (`{'alpha': 1, 'selection': 'random'}`): `~0.2151`[cite: 1]
4. **Training, Evaluation & Inference:** Split the dataset into **400 training** (`80%`) and **100 testing** (`20%`) samples (`random_state=5`), verified 5-fold cross-validation accuracy (`81.0%`), evaluated test performance (`~0.8215`), and ran sample predictions[cite: 1].

---

## Technology Used

* **Language & Environment:** Python 3, Jupyter Notebook[cite: 1]
* **Data Manipulation & Visualization:** `pandas`, `numpy`, `matplotlib`[cite: 1]
* **Machine Learning:** `scikit-learn` (`GridSearchCV`, `cross_val_score`, `train_test_split`, `LinearRegression`, `Lasso`, `SVR`, `DecisionTreeRegressor`, `RandomForestRegressor`, `KNeighborsRegressor`)[cite: 1]

---

## Key Insights

* **Linear Regression Outperformed Other Tested Models:** In `GridSearchCV` (`cv=5`), `LinearRegression` achieved the highest mean score (`~0.8108`), ahead of `RandomForestRegressor` (`~0.7688`) and `KNeighborsRegressor` (`~0.7230`)[cite: 1].
* **Strong Generalization on Holdout Data:** The trained `LinearRegression(normalize=True)` model achieved an `R²` score of approximately `0.8215` on the 100-row test set and `81.0%` in 5-fold cross-validation[cite: 1].
* **Sample Prediction Examples:**
  * Profile `[337, 118, 4, 4.5, 4.5, 9.65, 0]` predicted a `92.855%` chance of admission[cite: 1].
  * Profile `[320, 113, 2, 2.0, 2.5, 8.64, 1]` predicted a `73.627%` chance of admission[cite: 1].

---

## Conclusion
![Conclusion Header](./assets/conclusion.png)

`LinearRegression` provides a strong, straightforward baseline for predicting UCLA admission probability on this 500-row dataset, achieving ~82.15% test performance and ~81.0% cross-validated accuracy[cite: 1]. Future iterations can explore feature scaling/pipelines without deprecated parameters, feature importance analysis, and additional nonlinear or regularized models.
