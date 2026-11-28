"""Explore training data only; output grouped rates and labeled plots."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('results'); out.mkdir(exist_ok=True)
df = pd.read_csv('train.csv', usecols=['trans_date_trans_time', 'category', 'is_fraud'])
df['hour'] = pd.to_datetime(df.trans_date_trans_time).dt.hour
category = df.groupby('category').is_fraud.agg(['size', 'sum', 'mean']).sort_values('mean')
hour = df.groupby('hour').is_fraud.agg(['size', 'sum', 'mean'])
category.to_csv(out / 'fraud_by_category.csv')
hour.to_csv(out / 'fraud_by_hour.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].barh(category.index, 100 * category['mean'], color='steelblue')
axes[0].set(xlabel='Fraud rate (%)', title='Training transactions by category')
axes[1].plot(hour.index, 100 * hour['mean'], marker='o', color='darkorange')
axes[1].set(xlabel='Transaction hour', ylabel='Fraud rate (%)', title='Training transactions by hour', xticks=range(0,24,3))
fig.tight_layout(); fig.savefig(out / 'fraud_patterns.png', dpi=170)
