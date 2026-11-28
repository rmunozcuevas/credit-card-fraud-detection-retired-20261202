# Credit Card Fraud Detection

This project compares logistic regression and histogram gradient boosting on simulated credit card transactions. The [dataset by Kaushal Nandaniya](https://www.kaggle.com/datasets/kaushalnandania/credit-card-fraud-detection) contains `train.csv` and `test.csv`. Download both files into this directory; they are excluded from Git because of their size.

## Reproduce

Use Python 3.13 and install dependencies with `python -m pip install -r requirements.txt`. Run these commands from this directory:

```sh
python explore.py
python analysis.py
python temporal.py
python report.py
```

The analysis was run with Python 3.13.9, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2 and Matplotlib 3.10.6. Report generation also requires ReportLab. Results may differ with other versions. The data and processing require substantial memory.

## Evaluation

The primary experiment uses a stratified 80/20 split of the provided training data. Thresholds maximize validation F1 on a grid from 0.01 to 0.99. The separately supplied test file is evaluated for comparison; its results were inspected during development and are exploratory. A separate future dataset is needed for an independent final assessment. `temporal.py` compares random and chronological validation on training data only, using the same gradient boosting settings. The dataset is simulated and is not evidence of production readiness.

`results/metrics.json` contains scores and confusion matrices in `[[TN, FP], [FN, TP]]` order. Grouped summaries, figures and the validation comparison are also in `results/`. The PDF includes the interpretation, limitations and references.
