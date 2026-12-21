from pathlib import Path
import hashlib,tarfile,zipfile,os,pandas as pd
os.chdir(Path(__file__).resolve().parents[2])
out=Path('final_claim4_analysis/tables')
d=Path('dqn-minatarFork')
rows=[]
def add(name,h):
 dig=hashlib.file_digest(h,'sha256').hexdigest()
 rows.append([name,h.tell() if not '!' in name else None,dig])
for root in [Path('claim4_backups'),Path('claim4_extended_20261216')]+[d/n for n in 'MODELS action_probe_results claim_c_recovery RenkuData atari_runs claim_c audit claim_b src'.split()]:
 for f in sorted(root.rglob('*')):
  if not f.is_file() or '__pycache__' in str(f) or '.venv' in f.parts:continue
  with f.open('rb') as h:add(f.as_posix(),h)
  if f.name.endswith('.tar.gz') and len(f.parts)<=3:
   with tarfile.open(f,'r|gz') as t:
    for m in t:
     if m.isfile():add(f.as_posix()+'!'+m.name,t.extractfile(m));rows[-1][1]=m.size
  if f.suffix=='.zip':
   with zipfile.ZipFile(f) as z:
    for m in z.infolist():
     if not m.is_dir():add(f.as_posix()+'!'+m.filename,z.open(m));rows[-1][1]=m.file_size
x=pd.DataFrame(rows,columns=['path','bytes','sha256'])
x['copies']=x.groupby('sha256').path.transform('size')
x.to_csv(out/'inventory.csv',index=False)
x[x.copies>1].sort_values(['sha256','path']).to_csv(out/'duplicates.csv',index=False)
for f in Path('claim4_backups').rglob('*.sha256'):
 if len(f.parts)<=3:print(f,f.read_text().split()[0] in set(x.sha256))

