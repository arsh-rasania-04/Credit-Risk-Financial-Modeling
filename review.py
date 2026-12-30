"""Run from the folder containing loan_filtered.csv or pass the CSV path."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
num='loan_amnt annual_inc dti delinq_2yrs fico_range_low inq_last_6mths open_acc pub_rec revol_bal revol_util total_acc'.split()
cat='emp_length home_ownership verification_status purpose'.split()
extra='id issue_year target grade int_rate funded_amnt total_pymnt total_rec_prncp total_rec_int total_rec_late_fee recoveries collection_recovery_fee term loan_status issue_d last_pymnt_d'.split()
d=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'loan_filtered.csv',usecols=num+cat+extra,low_memory=False)
for col in ['revol_util','int_rate']:
    d[col]=pd.to_numeric(d[col].astype('string').str.rstrip('%')).astype(float)
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
from xgboost import XGBClassifier
from scipy.special import logit
assert d.id.is_unique and d.term.str.strip().eq('36 months').all()
assert d.target.eq(d.loan_status.eq('Charged Off')).all()
assert (d.total_pymnt-d.total_rec_prncp-d.total_rec_int-d.total_rec_late_fee-d.recoveries).abs().max()<.011
date=pd.to_datetime(d.issue_d,format='%b-%Y')
assert date.dt.year.eq(d.issue_year).all()
train=d[date.dt.year==2013]
cal=d[(date.dt.year==2014)&(date.dt.month<=6)]
val=d[(date.dt.year==2014)&(date.dt.month>6)]
test=d[date.dt.year==2015]
print('split sizes',*[len(a) for a in (train,cal,val,test)])
pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
                      ('cat',OneHotEncoder(handle_unknown='ignore'),cat)])
X=pre.fit_transform(train)
lr=LogisticRegression(max_iter=1000).fit(X,train.target)
xgb=XGBClassifier(max_depth=4,learning_rate=.1,n_estimators=100,random_state=42,n_jobs=3,
    scale_pos_weight=(1/train.target.mean()-1)).fit(X,train.target)
def raw(a):
    return xgb.predict_proba(pre.transform(a))[:,1].astype(float)
def logits(a):
    return logit(np.clip(raw(a),1e-7,1-1e-7)).reshape(-1,1)
platt=LogisticRegression(C=1e4).fit(logits(cal),cal.target)
def score(a):
    return platt.predict_proba(logits(a))[:,1]
def cash(a,lgd=None):
    # Income less unrecovered capital and collection fees. No discounting.
    if lgd is None:
        return (a.total_pymnt-a.funded_amnt-a.collection_recovery_fee).to_numpy()
    # Replace observed net principal loss with a fixed fraction of initial funding.
    return (a.total_rec_int+a.total_rec_late_fee-a.target*lgd*a.funded_amnt).to_numpy()
v=score(val)
order=v.argsort()
grid=np.arange(1001)/1000
def choose(lgd):
    values=np.r_[0.,cash(val,lgd)[order].cumsum()][np.searchsorted(v[order],grid,side='right')]
    return grid[values.argmax()]
cuts={k:choose(k) for k in (None,.5,.6,.7)}
print('Frozen cutoffs',cuts)
p=score(test)
preds={'Logistic':lr.predict_proba(pre.transform(test))[:,1],'Weighted XGB':raw(test),'Calibrated XGB':p}
metrics=[]
for name,scores in preds.items():
    metrics.append(dict(model=name,auc=roc_auc_score(test.target,scores),brier=brier_score_loss(test.target,scores),mean_score=scores.mean()))
m=pd.DataFrame(metrics)
print(m.to_string(index=False))
m.to_csv('metrics.csv',index=False)
g=test.grade.isin(list('ABCD')).to_numpy()
amt=test.funded_amnt.to_numpy()
y=test.target.to_numpy()
rows=[]
for lgd,threshold in cuts.items():
    flow=cash(test,lgd)
    for policy,flag in [('All',np.ones(len(test),bool)),('Grade A-D',g),('XGB',p<=threshold)]:
        capital=amt[flag].sum()
        rows.append(dict(loss='observed' if lgd is None else lgd,policy=policy,cutoff=threshold if policy=='XGB' else None,
            loans=flag.sum(),approval=flag.mean(),charged_off=y[flag].mean() if flag.any() else None,
            funded=capital,net=flow[flag].sum(),net_per_dollar=flow[flag].sum()/capital if capital else None))
r=pd.DataFrame(rows)
print(r.to_string(index=False))
r.to_csv('policies.csv',index=False)
# Rank within each issue month and match the A-D principal budget exactly.
# Fractional funding of the final loan assumes proportional cash flows.
month=date.loc[test.index].to_numpy()
def match(scores):
    w=np.zeros(len(test))
    for dt in np.unique(month):
        ids=np.flatnonzero(month==dt)
        idx=ids[np.argsort(scores[ids],kind='stable')]
        budget=amt[ids][g[ids]].sum()
        w[idx]=np.clip((budget-amt[idx].cumsum()+amt[idx])/amt[idx],0,1)
        assert abs(w[idx]@amt[idx]-budget)<.01
    return w
rows=[]
for policy,w in [('Grade A-D',g.astype(float)),('XGB',match(p)),('Logistic',match(preds['Logistic']))]:
    rows.append(dict(policy=policy,funded=w@amt,net=w@cash(test),net_per_dollar=(w@cash(test))/(w@amt),
                     share_principal_charged_off=(w@(amt*y))/(w@amt)))
matched=pd.DataFrame(rows)
print(matched.to_string(index=False))
matched.to_csv('matched.csv',index=False)
