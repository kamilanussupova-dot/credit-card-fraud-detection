# Credit Card Fraud Detection

## Project Overview

This project compares Logistic Regression, Decision Tree, and Random Forest for credit card fraud detection under severe class imbalance.

The analysis examines the trade-off between detecting fraudulent transactions and generating false alarms, including a simplified comparison of error costs.

## Research Question

How do logistic regression, decision trees and random forests trade off false positives against false negatives under severe class imbalance at the evaluated classification thresholds, and at what relative cost ratio does one model become preferable to another?

## Dataset

- **Source:** Credit Card Transactions Fraud Detection Dataset on Kaggle
- **File used:** `fraudTest.csv`
- **Total transactions:** 555,719
- **Legitimate transactions:** 553,574
- **Fraudulent transactions:** 2,145
- **Fraud rate:** 0.39%
- **Data type:** Simulated transactions

[Download the dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

## Methodology

- Exploratory data analysis
- Removal of identifiers and unused columns
- Feature engineering: transaction hour, customer age, and Haversine distance
- One-hot encoding of categorical features
- Standardization of numerical features for Logistic Regression
- Stratified 80/20 train/test split with `random_state=104`
- Class weighting using `class_weight="balanced"`
- Model evaluation and feature importance analysis
- Simplified financial cost comparison

The final eight features were:

`amt`, `category`, `city_pop`, `state`, `gender`, `hour`, `age`, and `distance_km`.

## Models

| Model | Main Settings |
|---|---|
| Logistic Regression | `max_iter=1000`, `class_weight="balanced"` |
| Decision Tree | `max_depth=7`, `class_weight="balanced"` |
| Random Forest | `n_estimators=100`, `class_weight="balanced"`, `n_jobs=-1` |

All three models used `random_state=104`.

## Results

All models were evaluated on the same test set of **111,144 transactions**, including **429 fraudulent transactions**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8828 | 0.0251 | 0.7762 | 0.0486 | 0.9165 |
| Decision Tree | 0.9673 | 0.1018 | 0.9557 | 0.1840 | 0.9735 |
| Random Forest | 0.9988 | 0.9656 | 0.7203 | 0.8251 | 0.9859 |

| Model | Detected Fraud | False Positives | Missed Fraud |
|---|---:|---:|---:|
| Logistic Regression | 333 | 12,935 | 96 |
| Decision Tree | 410 | 3,618 | 19 |
| Random Forest | 309 | 11 | 120 |

### Key Findings

- **Decision Tree achieved the highest recall**, detecting 410 of 429 fraudulent transactions, but generated 3,618 false positives.
- **Random Forest achieved the highest precision, F1, and ROC-AUC**, generating only 11 false positives but missing 120 fraudulent transactions.
- At the evaluated settings, Decision Tree detected more fraud and generated fewer false positives than Logistic Regression.
- Transaction amount and transaction hour were the two most important Random Forest features.

## Financial Trade-Off

Compared with Random Forest, Decision Tree detected **101 additional fraudulent transactions** but generated **3,607 additional false positives**.

The relative error-cost break-even ratio was:

```text
3,607 / 101 ≈ 35.71
```

Assuming an equal cost per missed fraud and a fixed cost per false positive, Decision Tree becomes more cost-effective than Random Forest when the cost of one missed fraud exceeds **35.71 times** the cost of one false positive.

This is a simplified cost comparison, not an estimate of actual bank losses. The findings apply to the evaluated model settings and classification thresholds.

## Limitations

- The dataset contains simulated rather than real banking transactions.
- Random transaction splitting may place transactions from the same customer in both training and test sets.
- Tree depth was selected using test recall, so the test set was not a fully independent final evaluation.
- Classification thresholds were not optimized separately for each model.
- Financial costs were compared using simplified assumptions rather than actual bank cost data.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## How to Run

1. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Download `fraudTest.csv` from Kaggle.
3. Rename it to `fraud.csv` and place it in the same folder as the notebook. Adjust the path in `pd.read_csv()` if necessary.
4. Open `fraud_detection.ipynb` in Jupyter Notebook and run the cells in order.

The dataset is not included in this repository.

## Project Files

- [Jupyter Notebook](fraud_detection.ipynb)
- [Research Paper](research_paper.pdf)
- [Figures](images/)
- [Required Libraries](requirements.txt)

## Author

Kamila Nussupova
