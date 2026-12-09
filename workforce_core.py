from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, classification_report)

ROOT = Path(__file__).resolve().parent
TARGET = 'LeaveOrNot'
CATEGORIES = {'Education': ['Bachelors','Masters','PHD'], 'City':['Bangalore','New Delhi','Pune'], 'Gender':['Female','Male'], 'EverBenched':['No','Yes'], 'Training Participation':['Completed','In Progress','Not Started'], 'Survey Response':['Negative','Neutral','Positive']}
BASE = {'Education':'Bachelors','JoiningYear':2015,'City':'Bangalore','PaymentTier':3,'Age':30,'Gender':'Female','EverBenched':'No','ExperienceInCurrentDomain':3,'WorkloadIndex':0.43,'EngagementScore':65.0,'SatisfactionLevel':2.5,'PerformanceRating':4,'Ethical Conduct Rating':3,'Incident Frequency':2,'Training Participation':'In Progress','Peer Review Score':50,'Manager Review Score':50,'Survey Response':'Neutral'}
FACTORS = ['WorkloadIndex','EngagementScore','SatisfactionLevel','Training Participation','Survey Response']
NAMES = {'WorkloadIndex':'Workload index','EngagementScore':'Engagement score','SatisfactionLevel':'Satisfaction level','Training Participation':'Training participation','Survey Response':'Survey response','JoiningYear':'Joining year','PaymentTier':'Payment tier','ExperienceInCurrentDomain':'Experience in domain'}

def load_assets(root=ROOT):
    d = pd.read_csv(root/'data'/'Employee.csv')
    m = joblib.load(root/'models'/'best_random_forest.pkl')
    s = joblib.load(root/'models'/'scaler.pkl')
    if set(d.columns) != set(BASE)|{TARGET} or list(m.classes_) != [0,1] or m.n_features_in_ != len(s.feature_names_in_):
        raise ValueError('Unexpected dataset or model schema.')
    return d,m,s

def encode(frame, scaler):
    frame = frame.loc[:,list(BASE)].copy()
    for c, cats in CATEGORIES.items():
        if not frame[c].isin(cats).all(): raise ValueError(f'Unknown category for {c}')
        frame[c] = pd.Categorical(frame[c],categories=cats)
    x = pd.get_dummies(frame,drop_first=True)
    if set(x.columns) != set(scaler.feature_names_in_): raise ValueError('Encoded features do not match saved scaler.')
    return scaler.transform(x.loc[:,scaler.feature_names_in_])

def scores(frame, model, scaler):
    return model.predict_proba(encode(frame,scaler))[:,1]

def evaluate(d,m,s):
    _,xt,_,yt = train_test_split(d.drop(columns=TARGET),d[TARGET],test_size=.3,stratify=d[TARGET],random_state=42)
    x=encode(xt,s); p=m.predict(x); pr=m.predict_proba(x)[:,1]; fpr,tpr,_=roc_curve(yt,pr)
    return {'accuracy':accuracy_score(yt,p),'balanced':balanced_accuracy_score(yt,p),'precision':precision_score(yt,p),'recall':recall_score(yt,p),'f1':f1_score(yt,p),'auc':roc_auc_score(yt,pr),'matrix':confusion_matrix(yt,p,labels=[0,1]),'roc':pd.DataFrame({'False positive rate':fpr,'True positive rate':tpr}),'report':pd.DataFrame(classification_report(yt,p,labels=[0,1],target_names=['Stay','Leave'],output_dict=True,zero_division=0)).T,'n':len(yt),'baseline':(yt==0).mean()}

def importance(m,s):
    v=pd.Series(m.feature_importances_,index=s.feature_names_in_)
    grouped={}
    for k,val in v.items():
        name=next((c for c in CATEGORIES if k.startswith(c+'_')),k)
        grouped[name]=grouped.get(name,0)+val
    return pd.Series(grouped).sort_values(ascending=False).rename_axis('Feature').reset_index(name='Importance')

def scenario(a,b,m,s):
    pa,pb=scores(pd.DataFrame([a,b]),m,s)
    rows=[]
    for c in FACTORS:
        changed={**a,c:b[c]}
        v=scores(pd.DataFrame([changed]),m,s)[0]
        rows.append({'Factor':NAMES.get(c,c),'Change (pp)':(v-pa)*100})
    return pa,pb,pd.DataFrame(rows)
