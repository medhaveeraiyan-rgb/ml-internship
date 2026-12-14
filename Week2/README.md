# Week 2: Data Preparation & Preprocessing (Titanic Dataset)

Cleaned, encoded, split, and scaled the Titanic dataset to prepare it for supervised machine learning models.

## Key Steps Completed
- **Missing Values & Feature Pruning:** Dropped `deck` (77% missing), duplicate/derived columns (`embark_town`, `class`, `who`, `adult_male`, `alone`), and `alive` (target leakage). Imputed missing `age` values with the median and `embarked` with the mode.
- **Encoding:** Applied one-hot encoding (`pd.get_dummies(..., drop_first=True)`) to categorical columns (`sex`, `embarked`).
- **Train-Test Split:** Performed a stratified 80/20 split (`712` training rows, `179` test rows) prior to scaling to prevent data leakage.
- **Feature Scaling:** Standardized numerical features (`age`, `fare`, `sibsp`, `parch`) using `StandardScaler` fitted strictly on the training set.
- **Feature Selection:** Identified top 5 predictors (`sex`, `pclass`, `fare`, `age`, and family size) backed by survival statistics.

## Files
- `Week2_Prepare_Data.ipynb` — Google Colab notebook with full preprocessing pipeline and outputs
- `Week2_Report.docx` — 2-page internship report with code, screenshots, and explanations
