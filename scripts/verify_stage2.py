"""Check descriptive tables and training-only preprocessing behaviour."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.preprocessing import load_data,make_preprocessor,assert_group_disjoint,schema
X,y,g,ids=load_data();freq=pd.read_csv(R/'results/eda/class_conditional_frequencies.csv')
assert len(X)==11055 and X.shape[1]==30 and not set(['Result','is_phishing','feature_group','row_id'])&set(X)
assert freq.groupby(['attribute','is_phishing'])['within_class_proportion'].sum().sub(1).abs().max()<1e-12
for r in freq.itertuples():assert r.count==int(((X[r.attribute]==r.code)&(y==r.is_phishing)).sum())
# Independent TV identity: maximum difference over subsets of the category set.
for row in pd.read_csv(R/'results/eda/distribution_separation.csv').itertuples():
 codes=sorted(X[row.attribute].unique());maximum=0
 for mask in range(1<<len(codes)):
  subset=[c for j,c in enumerate(codes) if mask&(1<<j)]
  delta=abs(X.loc[y==0,row.attribute].isin(subset).mean()-X.loc[y==1,row.attribute].isin(subset).mean());maximum=max(maximum,delta)
 assert np.isclose(maximum,row.total_variation)
# This synthetic partition is a software check ONLY, not a saved evaluation split.
train=np.flatnonzero(g.to_numpy()%2==0);test=np.flatnonzero(g.to_numpy()%2!=0)
assert_group_disjoint(g,train,test)
pre=make_preprocessor();a=pre.fit_transform(X.iloc[train]);b=pre.transform(X.iloc[test]);assert a.shape[1]==b.shape[1]==68
assert (a.sum(axis=1)==30).all() and (b.sum(axis=1)==30).all()
assert set(np.unique(a))<={0.,1.};assert set(np.unique(b))<={0.,1.}
assert len(pre.get_feature_names_out())==68
single=make_preprocessor(['SSLfinal_State']);assert single.fit_transform(X.iloc[train]).shape[1]==3
try:
 assert_group_disjoint(g,[0],[0]);raise AssertionError('Overlap check did not fail')
except ValueError:pass
bad=X.iloc[:1].copy();bad.iloc[0,0]=99
try:
 pre.transform(bad);raise AssertionError('Invalid code accepted')
except ValueError:pass
try:
 make_preprocessor(['Result']);raise AssertionError('Target accepted')
except ValueError:pass
manifest=json.loads((R/'results/provenance.json').read_text())
for name,sha in manifest['sha256'].items():assert hashlib.sha256((R/'data/raw'/name).read_bytes()).hexdigest()==sha
out={'status':'PASS','checks':['all class-conditional frequencies reconciled','TV checked via category subsets','raw files unchanged','metadata excluded from predictors','train-only encoder transforms disjoint groups into 68 binary columns','single-attribute encoder supported','overlap, target selection and invalid-category guards work'],'note':'Synthetic partition is for software testing, not model evaluation.'}
(R/'results/eda/verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
