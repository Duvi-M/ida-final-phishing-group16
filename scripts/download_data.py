"""Download only official UCI files; never fetch URLs mentioned in feature examples."""
from pathlib import Path
import urllib.request,zipfile,hashlib,json
R=Path(__file__).resolve().parents[1]; raw=R/'data/raw';raw.mkdir(parents=True,exist_ok=True)
manifest=R/'results/provenance.json'
expected=json.loads(manifest.read_text())['sha256'] if manifest.exists() else {}
for filename,url in [('phishing_websites.zip','https://archive.ics.uci.edu/static/public/327/phishing+websites.zip'),('uci_metadata.json','https://archive.ics.uci.edu/api/dataset?id=327')]:
 p=raw/filename
 if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=60).read())
 if filename in expected and filename.endswith('.zip'):
  assert hashlib.sha256(p.read_bytes()).hexdigest()==expected[filename], 'Source archive changed; inspect before proceeding'
with zipfile.ZipFile(raw/'phishing_websites.zip') as z:
 for name in ['Training Dataset.arff','.old.arff','Phishing Websites Features.docx']:
  p=raw/name;data=z.read(name)
  if p.exists():assert p.read_bytes()==data, f'Existing raw file differs: {name}'
  else:p.write_bytes(data)
print('Official archive and metadata available. Run scripts/audit_data.py next.')
