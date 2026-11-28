# Credit Card Fraud Detection

A comparative machine learning study using the Kaggle Credit Card Fraud Detection dataset by Kaushal Nandania. Place `train.csv` and `test.csv` in this directory, install numpy, pandas, matplotlib, seaborn, scikit-learn and reportlab, and run `python analysis.py` followed by `python report.py`. The data files are excluded from Git because of their size.

The supplied test set is held out throughout model development. Random seed: 42. Results are generated locally in `results/`.

## Evaluation

The provided training set is split into fitting and stratified validation subsets. Each threshold maximizes validation F1 over 0.01 through 0.99. The provided test set is used for comparison, and its results have been inspected during development; treat them as exploratory. A separate future dataset is needed for an independent final assessment. The dataset is simulated and should not be used as evidence of production readiness.

`results/metrics.json` contains scores and confusion matrices in `[[TN, FP], [FN, TP]]` order. The plots summarize class imbalance, transaction amounts, threshold-specific performance and precision-recall curves. Generated outputs may vary slightly with library versions. Install dependencies with `pip install -r requirements.txt`.
