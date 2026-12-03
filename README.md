# Credit Card Fraud Detection

[Read the final report (PDF)](RMC_Fraud_Detection_Report.pdf)

A notebook-based analysis of simulated credit card transactions. The project compares logistic regression with histogram gradient boosting, explores fraud rates by transaction category and hour, and compares random with chronological validation.

## Notebooks

Run in order from this directory:

1. `01_data_exploration.ipynb` — data quality, class balance, and descriptive plots.
2. `02_model_comparison.ipynb` — feature engineering, model training, threshold selection, and exploratory test evaluation.
3. `03_temporal_validation.ipynb` — random and chronological validation using training data only.
4. `04_findings.ipynb` — summary tables from the generated results.
5. `05_project_report.ipynb` — generate the submission PDF using the recorded figures and metrics.

Download the [transaction dataset](https://www.kaggle.com/datasets/kaushalnandania/credit-card-fraud-detection). Place `train.csv` and `test.csv` in this directory. They are excluded from Git because of their size. The project uses Python 3.13; install dependencies with `python -m pip install -r requirements.txt`. The data and model fitting can require substantial memory.

## Evaluation notes

The supplied test file has been examined during development, so its metrics are exploratory rather than an untouched final estimate. Thresholds are selected using validation F1, which may not match the costs or review capacity of a real fraud team. The data are simulated and provide no evidence of production readiness.
