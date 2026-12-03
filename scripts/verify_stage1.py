"""Independent checks of audit artifacts and all preserved raw-file hashes."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,csv
R=Path(__file__).resolve().parents[1]
a=json.loads((R/'results/audit_summary.json').read_text());m=json.loads((R/'results/provenance.json').read_text())
for name,expected in m['sha256'].items():assert hashlib.sha256((R/'data/raw'/name).read_bytes()).hexdigest()==expected
with (R/'data/processed/phishing_audited.csv').open() as f:
 reader=csv.DictReader(f); rows=list(reader);features=[c for c in reader.fieldnames if c not in ['row_id','Result','is_phishing','feature_group']]
assert len(features)==30 and len(rows)==11055
vectors=Counter();full=Counter();labels=defaultdict(set);group_vectors={};classes=Counter()
for i,r in enumerate(rows,1):
 assert int(r['row_id'])==i
 target=int(r['Result']);assert int(r['is_phishing'])==int(target==-1)
 x=tuple(int(r[c]) for c in features);vectors[x]+=1;full[(x,target)]+=1;labels[x].add(target);classes[str(target)]+=1
 group=r['feature_group'];assert group_vectors.setdefault(group,x)==x
assert len(vectors)==a['unique_feature_vectors']
assert sum(n-1 for n in full.values())==a['duplicate_full_rows_beyond_first']
assert sum(n-1 for n in vectors.values())==a['duplicate_feature_rows_beyond_first']
assert sum(len(v)>1 for v in labels.values())==a['conflicting_feature_groups']
assert sum(vectors[x] for x,v in labels.items() if len(v)>1)==a['rows_in_conflicting_groups']
assert dict(classes)==a['class_counts_original']
print('PASS: all raw hashes, 11,055 row IDs, 30 predictors, label mapping, duplicates and conflicts.')
