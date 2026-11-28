from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=['#17121c', '#7b2cbf', '#ad75d4'])
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split

OUT = Path('results'); OUT.mkdir(exist_ok=True)
cols = ['trans_date_trans_time','category','amt','gender','city_pop','dob','lat','long','merch_lat','merch_long','is_fraud']
train = pd.read_csv('train.csv', usecols=cols)
test = pd.read_csv('test.csv', usecols=cols)
def features(df):
    dt = pd.to_datetime(df.trans_date_trans_time)
    dob = pd.to_datetime(df.dob)
    return pd.DataFrame({'amount': df.amt, 'log_amount': np.log1p(df.amt), 'hour': dt.dt.hour,
        'day_of_week': dt.dt.dayofweek, 'age': (dt-dob).dt.days / 365.25,
        'log_city_pop': np.log1p(df.city_pop), 'lat_diff': df.lat-df.merch_lat,
        'long_diff': df['long']-df.merch_long, 'category': df.category, 'gender': df.gender})
X=features(train); y=train.is_fraud
Xt=features(test); yt=test.is_fraud
Xtr,Xval,ytr,yval=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
num=list(X.select_dtypes(include='number').columns); cat=['category','gender']
prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)], sparse_threshold=0)
models={'Logistic regression':LogisticRegression(max_iter=300, class_weight='balanced',random_state=42), 'Gradient boosting':HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, learning_rate=.1, random_state=42)}
results={}
curves={}
for name,model in models.items():
    pipe=Pipeline([('preprocess',prep),('model',model)])
    pipe.fit(Xtr,ytr)
    pv=pipe.predict_proba(Xval)[:,1]
    # Select a threshold using validation F1, without looking at the held-out test set.
    thresholds=np.linspace(.01,.99,99)
    f1=[precision_recall_fscore_support(yval,pv>=t,average='binary',zero_division=0)[2] for t in thresholds]
    threshold=float(thresholds[np.argmax(f1)])
    p=pipe.predict_proba(Xt)[:,1]; pred=p>=threshold
    pr, rc, _ = precision_recall_curve(yt, p)
    curves[name] = (rc, pr)
    precision,recall,fscore,_=precision_recall_fscore_support(yt,pred,average='binary',zero_division=0)
    results[name]={'threshold':threshold,'precision':precision,'recall':recall,'f1':fscore,'average_precision':average_precision_score(yt,p),'roc_auc':roc_auc_score(yt,p),'confusion_matrix':confusion_matrix(yt,pred).tolist()}
    print(name,results[name],flush=True)
summary={'train_rows':len(train),'test_rows':len(test),'train_fraud':int(y.sum()),'test_fraud':int(yt.sum()),'train_rate':float(y.mean()),'test_rate':float(yt.mean()),'missing_train':int(train.isna().sum().sum()),'results':results}
(OUT/'metrics.json').write_text(json.dumps(summary,indent=2))
fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].bar(['Legitimate','Fraud'],[len(y)-y.sum(),y.sum()],color=['#17121c','#7b2cbf']); ax[0].set_yscale('log'); ax[0].set_title('Training class counts (log scale)'); ax[0].set_ylabel('Transactions')
for label,mask in [('Legitimate',y==0),('Fraud',y==1)]: ax[1].hist(np.log1p(train.loc[mask,'amt']),bins=40,density=True,alpha=.5,label=label)
ax[1].set_xlabel('log(1 + amount)'); ax[1].set_ylabel('Density'); ax[1].set_title('Amount distribution'); ax[1].legend(); fig.tight_layout(); fig.savefig(OUT/'exploration.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); names=list(results); x=np.arange(len(names)); width=.24
for j,m in enumerate(['precision','recall','f1']): ax.bar(x+(j-1)*width,[results[n][m] for n in names],width,label=m.title())
ax.set_xticks(x,names); ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('Held-out test performance'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=160)

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, (recall, precision) in curves.items():
    ax.plot(recall, precision, label=f"{name} (AP={results[name]['average_precision']:.3f})")
ax.axhline(yt.mean(), color='#777078', linestyle='--', label=f'Random ranking ({yt.mean():.4f})')
ax.set(xlabel='Recall', ylabel='Precision', title='Precision-recall curves on the provided test set', xlim=(0,1), ylim=(0,1))
ax.legend(); fig.tight_layout(); fig.savefig(OUT/'precision_recall.png', dpi=160); plt.close(fig)
