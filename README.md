# Workspace Rental Price Tier Prediction

![Task](https://img.shields.io/badge/Task-Multiclass%20Classification-2f81f7?style=for-the-badge)
![Metric](https://img.shields.io/badge/Metric-Macro%20F1-f0883e?style=for-the-badge)
![Kaggle Score](https://img.shields.io/badge/Kaggle%20Score-0.701-2da44e?style=for-the-badge)

A machine learning project for predicting the **price tier of workspace rental listings** using listing information such as location, operator profile, workspace capacity, booking conditions, availability, facilities, and customer reviews.

The project was completed as part of the IIT Madras BS Data Science and Applications MLP project (Term 2026 T3) and submitted to the Kaggle competition.

## Problem Statement

Each row represents one workspace listing. The objective is to predict its `price_tier` using the information available for that listing.

- **Problem type:** Supervised multiclass classification
- **Target variable:** `price_tier`
- **Target classes:** 1, 2, 3, and 4
- **Competition evaluation metric:** Macro F1-score
- **Kaggle score:** 0.701
- **Assignment marks:** 70/100

Macro F1 calculates the F1-score separately for each class and averages the four scores equally. This gives each price tier equal importance in the evaluation.

## Repository Structure

```text
workspace-rental-price-tier-prediction/
│
├── README.md
│
├── Notebook/
│   └── 23f2002752-notebook-2026t3.ipynb
│
└── Dataset/
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

## Dataset Overview

The project uses three supplied competition files:

| File | Shape | Description |
|---|---:|---|
| `train.csv` | 279,746 × 60 | Labeled workspace listings, including `price_tier` |
| `test.csv` | 114,538 × 59 | Workspace listings for which price tiers must be predicted |
| `sample_submission.csv` | 114,538 × 2 | Required submission structure and ID order |

The input features describe several aspects of each workspace:

- **Operator profile:** operator age, verification, certification, and portfolio information
- **Location:** zone, borough, metro, and geographic coordinates
- **Workspace and capacity:** workspace class, access type, seats, workstations, and facilities
- **Booking and availability:** booking terms, open slots, and booked load
- **Reviews and ratings:** review counts, review dates, and rating dimensions
- **Snapshot information:** listing snapshot start and end dates

`space_id` is retained for matching predictions to the submission IDs and is excluded from the model features.

## Workflow

### 1. Exploratory Data Analysis

- Inspected data types, unique-value counts, missingness, and target-class distribution.
- Examined numerical distributions, extreme values, and relationships between features and `price_tier`.
- Checked repeated operators and compared random and operator-grouped validation strategies.
- Investigated location, review history, facilities, and workspace characteristics.

### 2. Data Cleaning

- Removed exact duplicate columns (`min_term_floor` and `max_term_ceiling`).
- Treated implausible booking-term values above 10,000 days as missing values.
- Retained unusual coordinate values when their patterns were consistent with the dataset's metro groups rather than applying generic geographic clipping.
- Kept fractional `utility_rooms` values instead of rounding them without evidence.
- Retained all rows; no complete listing rows were deleted during the documented cleaning stage.

### 3. Feature Engineering

Created additional features from the original columns, including:

- Facility counts and indicators for frequently occurring facility codes
- Snapshot duration and review-recency/history features
- Operator age in months and portfolio-composition ratios
- Availability summaries such as mean, maximum, minimum, range, and standard deviation
- Capacity ratios such as workstations per seat, zones per seat, and utility rooms per seat

The engineered modelling dataset contains 85 input columns before preprocessing.

### 4. Preprocessing

A reusable scikit-learn `Pipeline` and `ColumnTransformer` were used to keep preprocessing consistent and reduce data leakage.

| Feature group | Preprocessing |
|---|---|
| Numerical features | Median imputation, missingness indicators, and `StandardScaler` |
| Ordinary categorical features | Missing-category imputation and one-hot encoding |
| High-cardinality features (`operator_ref`, `zone`) | Frequency encoding |

Rare one-hot categories are grouped using `min_frequency=20`. Preprocessing is fitted on training data only and then applied to validation/test data. During cross-validation, each fold learns its own preprocessing parameters from that fold's training portion.

The preprocessor expands the 85 modelling columns into **249 transformed features**, stored as a sparse matrix. The notebook checks that the transformed training, validation, and test data contain matching feature counts and no missing or infinite values.

### 5. Model Training and Hyperparameter Tuning

The notebook compares these classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- LightGBM Classifier

A `DummyClassifier` using the most-frequent class is included as a baseline. Hyperparameter search uses a 40,000-row stratified tuning sample and three-fold `StratifiedKFold` cross-validation. Grid search and randomized search are used for the model experiments.

### 6. Evaluation and Error Analysis

- Models are evaluated using macro F1-score.
- A held-out stratified validation split is used for model comparison.
- An operator-grouped split is also examined as a cold-start diagnostic.
- The notebook compares validation performance with an approximate operator mix matching the competition test set.
- Additional analysis includes class-wise precision, recall and F1, a confusion matrix, prediction-tier distance, group-wise error rates, and feature importance.

### 7. Final Predictions

The selected pipeline is refitted using all labeled training rows. It predicts probabilities for the test listings, applies the validation-selected class-probability adjustments, and creates a submission using the original sample-submission columns and ID order.

## Technologies and Libraries

- Python
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- LightGBM

## How to Run

1. Clone this repository.
2. Install the required packages.
3. Make sure the three CSV files are inside the `Dataset/` directory.
4. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab.
5. Update the `DATA_DIR` variable in the notebook to point to the local `Dataset` directory if running outside Kaggle.
6. Run the notebook cells in order.

Install the main dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm kagglehub jupyter
```

For a local run from the repository root, the data path can be set as:

```python
DATA_DIR = "Dataset"

TRAIN_FILE = f"{DATA_DIR}/train.csv"
TEST_FILE = f"{DATA_DIR}/test.csv"
SAMPLE_FILE = f"{DATA_DIR}/sample_submission.csv"
```

## Results

| Item | Result |
|---|---:|
| Kaggle score | **0.701** |
| Project Grade | ** - ** |
| Evaluation metric | Macro F1-score |

The Kaggle score shown above is the submitted public leaderboard score provided for this project. It is distinct from the notebook's local cross-validation and validation scores.

## Author

**Shrijal Gupta**  

