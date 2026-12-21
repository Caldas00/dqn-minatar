from pathlib import Path
import os,json,gzip,hashlib
import numpy as np,pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.chdir(Path(__file__).resolve().parents[2])
o=Path('final_claim4_analysis')
d=Path('dqn-minatarFork')
a=Path('claim4_backups/recovered_20261217/claim4_atari_h1')
p=d/'action_probe_results/production'
m=Path('claim4_backups/minatar_final_25m/claim4_extended_20261216/production_renku')
w=Path('claim4_extended_20261216/production_windows')
alg=['dqn','double']
def save(df,n):df.to_csv(o/'tables'/(n+'.csv'),index=False)
def read(f):return json.loads(f.read_bytes())
def ci(x):
 x=np.asarray(x)
 v=x.mean()
 h=stats.t.ppf(.975,len(x)-1)*stats.sem(x) if len(x)>1 else np.nan
 return v,v-h,v+h
checks=[]
def check(f,target):checks.append([str(f),target,hashlib.sha256(f.read_bytes()).hexdigest()==target])
for f,h in read(p/'manifest.json')['hashes'].items():check(d/f,h)
am=read(a/'action_probe_5m/manifest.json')
check(a/'action_probe_atari.py',am['script_sha256'])
for k,h in am['checkpoint_hashes'].items():check(a/'production'/('Asterix_'+k+'_paper_s0')/'q_step_005000000.pt',h)
for f,h in read(next(a.glob('production_15m/*/config.json')))['initial_launch']['source_sha256'].items():check(a/'src'/f,h)
save(pd.DataFrame(checks,columns=['file','expected','match']),'manifest_checks')
logs=[]
def prefix(x,y):
 first=x.read_text().splitlines()
 logs.append([str(x),str(y),len(first)-1,first==y.read_text().splitlines()[:len(first)]])
rows=[]
for root in [*sorted(d.glob('MODELS/runs_paper_*')),m,w]:
 for f in sorted(root.glob('*/config.json')):
  c=read(f)['args']
  q=f.parent
  b=root not in [m,w]
  z=pd.read_csv(q/'eval.csv')
  assert np.array_equal(z.step,np.arange(50000,c['total_steps']+1-50000*int(q.name=='minatar_breakout_double_s4'),50000)) and (z.n_episodes==np.where(z.step==c['total_steps'],100,10)).all()
  assert np.allclose(z.mean_maxq-z.mean_return,z.bias)
  if root==m:prefix(a.parent/'claim4_extended_20261216/production_renku'/q.name/'eval.csv',q/'eval.csv')
  def record(label,t,r,sd=np.nan,drop=np.nan):
   rows.append(['baseline' if b else 'extended',c['game'],c['seed'],c['algo'],label,t,r['mean_score'],r['bias'],r['mean_maxq'],r['mean_return'],sd,drop,str(q)])
  for t in range(5,c['total_steps']//1000000+1,5):
   v=z[z.step<t*1e6].tail(20)
   record('window',t,v.mean(),v.mean_score.std(),v.mean_score.iloc[10:].mean()-v.mean_score.iloc[:10].mean())
   if not b and t<25:record('point',t,z[z.step==t*1e6].iloc[0])
  record('last',t,read(q/'final.json')['last'])
  if b:record('greedy',t,read(q/'eval_greedy.json'))
u=pd.DataFrame(rows,columns='study game seed algo measure M score bias Q G SD drift run'.split())
save(u,'minatar_runs')
idx=['study','game','measure','M','seed']
U=u.set_index(idx+['algo']).drop(columns='run').unstack()
D=U.xs('dqn',level=1,axis=1)
B=U.xs('double',level=1,axis=1)
assert len(U)==90+30 and not U.score.isna().any().any()
diff=B-D
save(diff.reset_index(),'minatar_pairs')
summ=[]
for key,g in diff.groupby(level=idx[:-1]):
 for k in g:
  if g[k].isna().all():continue
  summ.append([*key,k,len(g),D.loc[g.index,k].mean(),B.loc[g.index,k].mean(),*ci(g[k]),(g[k]>0).sum()])
ms=pd.DataFrame(summ,columns='study game measure M metric n DQN Double delta low high positive'.split())
save(ms,'minatar_summary')
v=diff.loc['extended','asterix','window']
changes=[]
for t in [10,15,20,25]:
 for k in ['score','bias','SD']:
  changes.append([t,k,*ci(v.loc[t,k]-v.loc[5,k])])
ch=pd.DataFrame(changes,columns='M metric change low high'.split())
save(ch,'change_from_5M')
at=[];ep=[]
for k in alg:
 q=a/'production_15m'/('Asterix_'+k+'_paper_s0')
 for root in ['production','production_10m','backups/atari_10m']:
  for name in ['eval.csv','eval_episodes.csv','train.csv','episodes.csv']:prefix(a/root/q.name/name,q/name)
 z=pd.read_csv(q/'eval.csv')
 e=pd.read_csv(q/'eval_episodes.csv')
 for _,r in z[z.phase!='final_best'].iterrows():
  t=r.decisions//1000000
  l=e[(e.phase==r.phase)&(e.policy==r.policy)&(e.decisions==r.decisions)&(e.scored==1)]
  assert len(l)==100 and np.isclose(l.score.mean(),r.mean_score)
  ep.append(l.assign(algo=k))
  s=z[(z.phase=='periodic')&(z.decisions<=r.decisions)].tail(5).mean_score
  at.append([t,r.phase,r.policy,k,r.mean_score,r.mean_maxq,r.mean_return_life,r.bias_life,r.bias_game,s.mean() if len(s)==5 else None,s.std() if len(s)==5 else None])
at=pd.DataFrame(at,columns='M phase policy algo score Q G bias game_bias block_score block_SD'.split())
save(at,'atari_evaluations')
ee=pd.concat(ep).pivot(index=['decisions','phase','policy','episode','env_seed'],columns='algo',values='score')
assert not ee.isna().any().any()
aa=[]
for (t,l,j),g in ee.groupby(level=[0,1,2]):
 x=at[(at.M==t//1000000)&(at.phase==l)&(at.policy==j)].set_index('algo')
 aa.append([t//1000000,l,j,*ci(g.double-g.dqn),*(x.loc['double','Q':]-x.loc['dqn','Q':])])
aa=pd.DataFrame(aa,columns='M phase policy score low high Q G bias game_bias block_score block_SD'.split())
save(aa,'atari_differences')
save(pd.DataFrame(logs,columns=['earlier','latest','rows','prefix']),'continuity')
print('done')
states=[]
def state(env,seed,source,i,acts,q,R):
 # rows are continuations, columns are first actions, last axis is future
 gaps=R[:,1]-R[:,0]
 g=gaps.mean(axis=0)
 ret=R[[0,1],[0,1]].mean(axis=1)
 bias=np.array(q)-ret
 states.append([env,seed,source,i,int(acts[0]!=acts[1]),int(set(acts)=={0,5} and env=='MinAtar'),*bias,*abs(bias),*ret,*gaps.mean(axis=1),g.mean(),abs(g.mean()),max(g.mean(),0),min(g.mean(),0),g[:8].mean(),g[-8:].mean()])
for f in sorted(p.glob('*.json.gz')):
 r=json.load(gzip.open(f))
 _,s,b,i=r['key']
 acts=r['proposed']
 R=np.array([[[next(h['discounted'] for h in c if h['first']==j and h['seed']==seed) for seed in r['futures']] for j in acts] for c in r['branches']])
 state('MinAtar',s,alg[b],i,acts,np.max(r['q'],axis=1),R)
for line in open(a/'action_probe_5m/states.jsonl'):
 r=json.loads(line)
 for mode in ['life','game']:
  acts=[r['proposed'][j] for j in alg]
  R=np.array([[[r['branches'][c][str(j)][mode+'_return']] for j in acts] for c in alg])
  state('ALE '+mode,0,r['source'],r['index'],acts,[max(r['q_values'][j]) for j in alg],R)
st=pd.DataFrame(states,columns='env seed source index disagree noop_fire D_bias B_bias D_abs B_abs D_return B_return cont_D cont_B gap absolute gain loss half1 half2'.split())
st['bias_delta']=st.B_bias-st.D_bias
st['abs_bias_delta']=st.B_abs-st.D_abs
save(st,'probe_states')
def measures(x):
 z=x.iloc[:,4:].mean().to_dict()
 z['conditional']=x.loc[x.disagree==1,'gap'].mean()
 z['source_D']=x.loc[x.source=='dqn','gap'].mean()
 z['source_B']=x.loc[x.source=='double','gap'].mean()
 z['large_gain']=(x.gap>=.1).mean()
 z['large_loss']=(x.gap<=-.1).mean()
 z['relative']=z['gap']/((z['D_return']+z['B_return'])/2)
 if x.env.iloc[0]=='MinAtar':
  z['split']=((np.sign(x.half1)*x.half2+np.sign(x.half2)*x.half1)/2).mean()
 return z
ps=pd.DataFrame([dict(env=k,seed=s,**measures(x)) for (k,s),x in st.groupby(['env','seed'])])
save(ps,'probe_pairs')
assert np.allclose(ps[ps.env=='MinAtar'].gap,[r['advantage'] for r in read(p/'summary.json')['pairs']])
pr=[]
for k,x in ps.groupby('env'):
 z=st[st.env==k]
 if k!='MinAtar':
  assert np.isclose(x.gap.iloc[0],read(a/'action_probe_5m/summary.json')[k.split()[1]]['mean_advantage'])
  rng=np.random.default_rng(20261218)
  ix=np.hstack([rng.choice(np.where(z.source==j)[0],(20000,32)) for j in alg])
 for col in x.columns[2:]:
  if col in ['half1','half2'] or x[col].isna().all():continue
  if k=='MinAtar':v0,lo,hi=ci(x[col])
  else:
   v0=x[col].iloc[0]
   if col=='conditional':boot=np.nanmean(z.gap.where(z.disagree==1).values[ix],axis=1)
   elif col=='relative':boot=z.gap.values[ix].mean(1)/((z.D_return+z.B_return).values[ix].mean(1)/2)
   elif col in ['source_D','source_B']:boot=z.gap.values[ix[:, :32] if col=='source_D' else ix[:,32:]].mean(1)
   else:
    vals={'large_gain':z.gap>=.1,'large_loss':z.gap<=-.1}.get(col,z.get(col))
    boot=vals.values[ix].mean(1)
   lo,hi=np.quantile(boot,[.025,.975])
  pr.append([k,col,v0,lo,hi])
pr=pd.DataFrame(pr,columns='env metric mean low high'.split())
save(pr,'probe_summary')
print(pr.pivot(index='metric',columns='env',values='mean').round(5))
print(st.groupby('env').gap.agg(['min','max',lambda x:(x>0).sum(),lambda x:(x<0).sum()]))
# Terminal rows from the periodic seed stream are separate from final.json.
term=[]
for r in u[u.measure=='last'].itertuples():
 z=pd.read_csv(Path(r.run)/'eval.csv').iloc[-1]
 if z.n_episodes==100:term.append([r.study,r.game,r.seed,r.algo,z.step,z.mean_score,z.bias])
save(pd.DataFrame(term,columns='study game seed algo step score bias'.split()),'terminal_stream')
h=d/'claim_c_recovery'
hp=pd.read_csv(h/'periodic_recovered.csv')
hf=pd.read_csv(h/'final_recovered.csv').query("phase=='final'")
hist=[]
for j in ['paper','greedy']:
 g=hf[hf.policy==j].set_index('algorithm')
 for k in ['mean_score','score_std','bias_life','bias_game']:
  hist.append([j,k,g.loc['dqn',k],g.loc['double',k]])
for t in [18,19,21]:
 g=hp[hp.decisions>=t*1e6].groupby('algorithm').mean_score
 for k,b in [('score',g.mean()),('SD',g.std())]:hist.append([str(t)+'–25M',k,b.dqn,b.double])
hist=pd.DataFrame(hist,columns=['transcription','metric','DQN','Double'])
hist['delta']=hist.Double-hist.DQN
save(hist,'historical_transcriptions_only')
# Plot differences with individual seed paths and conditional episode intervals.
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.titlelocation':'left'})
def finish(fig,name):
 for typ in ['pdf','png']:fig.savefig(o/'figures'/(name+'.'+typ),dpi=320,bbox_inches='tight',facecolor='white')
 plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(10.2,5.9),layout='constrained')
for row in range(2):
 for col,k in enumerate(['bias','score','SD']):
  ax=axes[row,col]
  ax.axhline(0,color='#67727c',ls='--',lw=.9)
  ax.grid(axis='y',alpha=.15)
  ax.set_title(['Signed bias','Raw score','Temporal score SD'][col],fontweight='bold')
  if not row:
   for i,g in v.groupby(level='seed'):
    ax.plot([5,10,15,20,25],g[k],color='#8fa5bb',lw=1,marker='.',alpha=.9)
   ax.plot([5,10,15,20,25],v.groupby(level='M')[k].mean(),color='#006b69',marker='o',lw=2.2)
   ax.set_xticks([5,10,15,20,25])
  else:
   g=aa.query("phase=='final' and policy=='paper'")
   ax.errorbar(g.M,g['block_SD' if col==2 else k],yerr=g.high-g.score if col==1 else None,fmt='o-',capsize=4,color='#ad4923',lw=2)
   ax.set_xticks([5,10,15])
   ax.set_xlabel('Million agent decisions')
  if not col:ax.set_ylabel(['MinAtar  ·  3 pairs','Atari  ·  1 pair'][row],fontweight='bold')
fig.suptitle('Asterix   /   Double DQN minus DQN',fontweight='bold',fontsize=14)
fig.supxlabel('MinAtar shows pre-milestone means and individual pairs. Atari uses final evaluations and five-checkpoint SD.\nAtari score bars show 95% intervals over matched evaluation episodes only.',fontsize=9)
finish(fig,'duration')
fig,axs=plt.subplots(1,3,figsize=(10,3.65),layout='constrained',sharey=True)
for ax,k in zip(axs,['MinAtar','ALE life','ALE game']):
 x=np.sort(st[st.env==k].gap.values)
 ax.fill_between(np.linspace(0,100,len(x)),0,x,where=x<0,color='#b84c28')
 ax.fill_between(np.linspace(0,100,len(x)),0,x,where=x>=0,color='#00756b')
 ax.plot(np.linspace(0,100,len(x)),x,lw=1,color='#283f54')
 ax.axhline(0,color='gray',lw=.65)
 ax.set_title(k+'   ·   n = '+str(len(x)),fontweight='bold')
 ax.set_xlabel('State percentile')
 ax.set_xticks([0,25,50,75,100])
 ax.text(.06,.91,f'Mean  {x.mean():+.4f}\nMean |gap|  {abs(x).mean():.4f}',transform=ax.transAxes,va='top')
axs[0].set_ylabel('Discounted return difference')
fig.suptitle('Changing only the first action   /   Double DQN minus DQN',fontsize=13,fontweight='bold')
finish(fig,'actions')
print(hist.round(4))
print(pd.DataFrame(term).query('index>=59'))
print(diff.loc['baseline'].groupby(level='measure').agg(lambda x:(x<0).sum()))
