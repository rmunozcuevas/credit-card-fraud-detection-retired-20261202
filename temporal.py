"""Compare random and chronological validation using training data only."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

cols=['trans_date_trans_time','category','amt','gender','city_pop','dob','lat','long','merch_lat','merch_long','is_fraud']
df=pd.read_csv('train.csv',usecols=cols).sort_values('trans_date_trans_time').reset_index(drop=True)
dt=pd.to_datetime(df.trans_date_trans_time); dob=pd.to_datetime(df.dob)
X=pd.DataFrame({'amount':df.amt,'log_amount':np.log1p(df.amt),'hour':dt.dt.hour,'day_of_week':dt.dt.dayofweek,'age':(dt-dob).dt.days/365.25,'log_city_pop':np.log1p(df.city_pop),'lat_diff':df.lat-df.merch_lat,'long_diff':df['long']-df.merch_long,'category':df.category,'gender':df.gender})
y=df.is_fraud
idx=np.arange(len(df)); train_idx,val_idx=train_test_split(idx,test_size=.2,random_state=42,stratify=y)
cut=int(.8*len(df)); splits={'random':(train_idx,val_idx),'chronological':(idx[:cut],idx[cut:])}
results={}
for name,(fit,valid) in splits.items():
    numeric=list(X.select_dtypes(include='number').columns)
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),('cat',OneHotEncoder(handle_unknown='ignore'),['category','gender'])],sparse_threshold=0)
    model=Pipeline([('prep',prep),('model',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=31,learning_rate=.1,random_state=42))])
    model.fit(X.iloc[fit],y.iloc[fit]); prob=model.predict_proba(X.iloc[valid])[:,1]
    results[name]={'fit_count':len(fit),'validation_count':len(valid),'validation_fraud_rate':float(y.iloc[valid].mean()),'average_precision':float(average_precision_score(y.iloc[valid],prob)),'roc_auc':float(roc_auc_score(y.iloc[valid],prob)), 'fit_start':str(dt.iloc[fit].min()),'fit_end':str(dt.iloc[fit].max()),'validation_start':str(dt.iloc[valid].min()),'validation_end':str(dt.iloc[valid].max())}
    print(name,results[name],flush=True)
open('results/validation_comparison.json','w').write(json.dumps(results,indent=2)+'\n')
