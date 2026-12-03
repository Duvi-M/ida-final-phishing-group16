"""Stage 1 only: validate original data, retain every row, document duplicates."""
from pathlib import Path
import hashlib,json,platform,zipfile,xml.etree.ElementTree as ET
import numpy as np,pandas as pd,scipy
from scipy.io import arff
R=Path(__file__).resolve().parents[1]
raw=R/'data/raw';out=R/'results';out.mkdir(exist_ok=True)
records,meta=arff.loadarff(raw/'Training Dataset.arff')
d=pd.DataFrame(records).apply(lambda col: col.map(lambda v: v.decode() if isinstance(v,bytes) else v))
missing=int(d.isna().sum().sum()+d.eq('?').sum().sum());assert missing==0
d=d.astype('int64');assert d.shape==(11055,31)
X=d.drop(columns='Result');assert set(d.Result)=={-1,1}
rows=[]
for col in d:
 allowed=sorted(int(v) for v in meta[col][1]);actual=sorted(int(v) for v in d[col].unique());assert set(actual)<=set(allowed)
 rows.append({'attribute':col,'role':'target' if col=='Result' else 'predictor','allowed_codes':allowed,'observed_codes':actual,'n_unique':len(actual),'missing':0,'counts':{str(k):int(v) for k,v in d[col].value_counts().sort_index().items()}})
# Group by full predictor tuple, never include the target in grouping.
groups=X.groupby(list(X.columns),sort=True).ngroup()
g=pd.DataFrame({'feature_group':groups,'target_original':d.Result}).groupby('feature_group').agg(rows=('target_original','size'),n_labels=('target_original','nunique'),phishing=('target_original',lambda s:int((s==-1).sum())))
g['legitimate']=g.rows-g.phishing
conflict=g[g.n_labels>1]
processed=d.copy();processed.insert(0,'row_id',np.arange(1,len(d)+1));processed['is_phishing']=(d.Result==-1).astype(int);processed['feature_group']=groups
processed.to_csv(R/'data/processed/phishing_audited.csv',index=False)
g[g.rows>1].to_csv(out/'duplicate_groups.csv');conflict.to_csv(out/'conflicting_groups.csv')
(out/'attribute_dictionary.json').write_text(json.dumps(rows,indent=2))
summary={'n_rows':len(d),'n_predictors':X.shape[1],'missing_cells':missing,'constant_predictors':X.columns[X.nunique()==1].tolist(),'class_counts_original':{str(k):int(v) for k,v in d.Result.value_counts().sort_index().items()},'target_mapping':{'-1':'phishing; is_phishing=1','1':'legitimate; is_phishing=0'},'unique_feature_vectors':len(g),'duplicate_full_rows_beyond_first':int(d.duplicated().sum()),'duplicate_feature_rows_beyond_first':int(X.duplicated().sum()),'rows_in_repeated_feature_groups':int(g.loc[g.rows>1,'rows'].sum()),'conflicting_feature_groups':len(conflict),'rows_in_conflicting_groups':int(conflict.rows.sum()),'majority_baseline_accuracy':float(d.Result.value_counts(normalize=True).max()),'binary_predictors':int((X.nunique()==2).sum()),'ternary_predictors':int((X.nunique()==3).sum()),'data_changed':'No predictor values changed; all rows retained; metadata and explicit target mapping added.'}
(out/'audit_summary.json').write_text(json.dumps(summary,indent=2))
manifest={'source':'https://archive.ics.uci.edu/dataset/327/phishing+websites','download':'https://archive.ics.uci.edu/static/public/327/phishing+websites.zip','retrieved':'2026-12-03','dataset_doi':'10.24432/C51W2X','license':'CC BY 4.0','selected_file':'Training Dataset.arff','excluded_file':'.old.arff (legacy variant; not combined)','sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.iterdir()) if p.is_file()},'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}}
(out/'provenance.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(raw/'Phishing Websites Features.docx') as z:
 root=ET.fromstring(z.read('word/document.xml')); ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
 text='\n'.join(''.join(n.text or '' for n in p.iter() if n.tag.endswith('}t')) for p in root.findall('.//w:p',ns))
 (R/'docs/features_official_extracted.txt').write_text(text)
# Round trip: values and row order must survive serialization.
back=pd.read_csv(R/'data/processed/phishing_audited.csv');pd.testing.assert_frame_equal(back[d.columns],d)
assert back.groupby('feature_group').apply(lambda part:len(part[X.columns].drop_duplicates()),include_groups=False).eq(1).all()
print(json.dumps(summary,indent=2))
