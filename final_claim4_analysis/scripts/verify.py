"""Check archived SHA-256 values, analytical denominators and local links."""
from pathlib import Path
import pandas as pd, numpy as np, os, re
os.chdir(Path(__file__).resolve().parents[2])
o=Path('final_claim4_analysis')
def table(n):return pd.read_csv(o/'tables'/(n+'.csv'))
x=table('inventory').set_index('path')
for f in [*Path('claim4_backups').rglob('*.sha256'),Path('dqn-minatarFork/action_probe_results/asterix-action-probe-full.zip.sha256')]:
 h,n=f.read_text().split()[:2]
 assert x.loc[(f.parent/n).as_posix(),'sha256']==h
assert table('manifest_checks').match.all()
assert table('continuity').prefix.sum()==27
r=table('minatar_runs')
assert len(r.query("measure=='last' and study=='baseline'"))==60
assert len(r.query("measure=='window' and study=='extended'"))==30
assert np.allclose(r.bias,r.Q-r.G)
p=table('probe_states')
assert p.groupby(['env','seed','source']).size().eq(32).all()
assert p.groupby('env').disagree.sum().to_dict()=={'ALE game':48,'ALE life':48,'MinAtar':253}
assert np.allclose(p.gap,p.gain+p.loss)
assert (p[p.disagree==0].gap==0).all()
a=table('atari_evaluations')
assert len(a)==42 and np.allclose(a.Q-a.G,a.bias,atol=1e-5)
assert np.allclose(table('atari_differences').query("phase=='final' and policy=='paper'").score,[164.5,1109,-422])
assert len(list(o.glob('*.md')))==6
for f in o.glob('*.md'):
 s=f.read_text(encoding='utf-8-sig')
 assert '{{' not in s
 for link in re.findall(r'\]\((.*?)\)',s):assert (o/link).exists(),link
print('Verified archive identities, measurements, sample counts and document links.')
