"""Predefined scene-level pilot. One window per video. No identity features."""
import hashlib
import json
from pathlib import Path
import numpy as np

rows=[json.loads(p.read_text()) for p in sorted(Path('observations').glob('*.json'))]
def split(r):
    return int(hashlib.sha256(('holdout-01/'+r['name']).encode()).hexdigest(),16)%3==0

train=[r for r in rows if not split(r)]
test=[r for r in rows if split(r)]
def xy(records):
    return np.array([r['features'] for r in records]),np.array([int(r['category']!='Normal') for r in records])
x,y=xy(train)
u,v=xy(test)
mean=x.mean(0)
std=x.std(0).clip(.001)
def norm(a):
    return np.c_[np.ones(len(a)),(a-mean)/std]
def sigmoid(a):
    return 1/(1+np.exp(-a))
X=norm(x)
w=np.zeros(X.shape[1])
for _ in range(800):
    w-=.08*(X.T@(sigmoid(X@w)-y)/len(y)+.05*np.r_[0,w[1:]])
p=sigmoid(norm(u)@w)
def auc(a,b):
    d=a[b==1,None]-a[b==0]
    return float((d>0).mean()+.5*(d==0).mean())
def stats(a,b):
    rng=np.random.default_rng(47)
    boot=[]
    for _ in range(2000):
        i=rng.integers(len(a),size=len(a))
        if 0<b[i].sum()<len(i):
            boot.append(auc(a[i],b[i]))
    print('n, positives',len(b),b.sum(),'auc',auc(a,b),'95% bootstrap',np.percentile(boot,[2.5,97.5]),
          'correlation',np.corrcoef(a,b)[0,1],'brier',np.mean((a-b)**2),'constant',np.mean((y.mean()-b)**2))
    print('at 0.5 TP FP TN FN',*[int(((a>=.5)==flag)[b==label].sum()) for flag,label in [(1,1),(1,0),(0,0),(0,1)]])
print('training',len(y),y.sum())
stats(p,v)
for mask in [p<.4,(p>=.4)&(p<.6),p>=.6]:
    if mask.any():print('calibration n, mean score, observed',mask.sum(),p[mask].mean(),v[mask].mean())
target=np.array([r['category'] in ['Robbery','Burglary','Stealing','Shoplifting','Normal'] for r in test])
print('theft-related versus ordinary, same fitted model')
stats(p[target],v[target])
# Paired diagnostic only. Never refit on earlier clips or held-out videos.
diff=[]
for r,score in zip(test,p):
    path=Path('earlier')/(r['name']+'.json')
    if path.exists():
        prior=json.loads(path.read_text())
        assert prior['end']<r['start']
        diff.append(score-sigmoid(norm(np.array([prior['features']]))@w)[0])
if diff:
    print('paired n, near scores higher, mean delta, median',len(diff),sum(d>0 for d in diff),np.mean(diff),np.median(diff))
