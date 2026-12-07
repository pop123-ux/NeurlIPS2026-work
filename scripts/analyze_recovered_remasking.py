"""Read-only analysis of restored measurements; never runs inference."""
from pathlib import Path
import json, hashlib, csv, importlib.util, math, subprocess
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
S=ROOT/'runs/campaign_remasking_gsm8k_sweep64_seed10'; O=ROOT/'outputs/remasking_analysis'; O.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('gsm',ROOT/'vendor/remasking-dllm/src/dataset_utils/gsm8k.py');gsm=importlib.util.module_from_spec(spec);spec.loader.exec_module(gsm)
gold=pq.read_table(ROOT/'inputs/gsm8k_740312_test.parquet').to_pylist()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=json.loads((S/'protocol.json').read_text());commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/remasking-dllm'),'rev-parse','HEAD'],text=True).strip();assert commit==protocol['source_git_commit']
rows=[]; data={}; manifest={}; cases=[]
for p in sorted(S.glob('*/condition.json')):
 c=json.loads(p.read_text()); run=json.loads((p.parent/'run.json').read_text());assert run['returncode']==0
 records=[]
 for rel,h in c['files'].items():
  f=S/rel;assert sha(f)==h;manifest[str(f.relative_to(ROOT))]=h;records.extend(json.loads(l) for l in f.read_text().splitlines())
 records.sort(key=lambda r:r['index']);assert [r['index'] for r in records]==list(range(64))
 for r in records:
  pred=gsm.gsm8k_extract_answer(r['full_response']);assert pred==r['prediction'];assert gsm.gsm8k_is_correct(pred,gold[r['index']]['answer'])==r['is_correct']
  if not r['is_correct']:cases.append(dict(method=c['method'],threshold=c['unmasking_threshold'],index=r['index'],prediction=pred,gold=gsm.gsm8k_extract_answer(gold[r['index']]['answer']),question=gold[r['index']]['question'],response=r['full_response']))
 a=np.array([r['is_correct'] for r in records],dtype=int);steps=np.array([r['steps'] for r in records]); n=len(a);acc=a.mean();z=1.95996398454;den=1+z*z/n;center=(acc+z*z/(2*n))/den;half=z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/den
 row=dict(method=c['method'],threshold=c['unmasking_threshold'],n=n,correct=int(a.sum()),accuracy=acc,ci_low=center-half,ci_high=center+half,mean_nfe=steps.mean(),wall_seconds=c['elapsed_seconds'])
 rows.append(row);data[(c['method'],c['unmasking_threshold'])]=(a,steps,records)
for r in rows:r['pareto_nfe']=not any(q['mean_nfe']<=r['mean_nfe'] and q['accuracy']>=r['accuracy'] and (q['mean_nfe']<r['mean_nfe'] or q['accuracy']>r['accuracy']) for q in rows)
rng=np.random.default_rng(20261207);idx=rng.integers(0,64,(20000,64));pairs=[]
for t in [.5,.6,.7]:
 a,sa,ra=data['fastdllm',t];b,sb,rb=data['wino',t];d=b-a;wins=int(((a==0)&(b==1)).sum());loss=int(((a==1)&(b==0)).sum());lo,hi=np.quantile(d[idx].mean(1),[.025,.975]);pairs.append(dict(threshold=t,wino_only=wins,fast_only=loss,both_correct=int(((a==1)&(b==1)).sum()),both_wrong=int(((a==0)&(b==0)).sum()),delta_pp=100*d.mean(),ci_low_pp=100*lo,ci_high_pp=100*hi,p_exact=binomtest(wins,wins+loss).pvalue if wins+loss else 1,extra_nfe=float((sb-sa).mean())))
order=sorted(range(3),key=lambda i:pairs[i]['p_exact']);prev=0
for rank,i in enumerate(order):prev=max(prev,min(1,(3-rank)*pairs[i]['p_exact']));pairs[i]['p_holm']=prev
for name,rr in [('conditions',rows),('paired',pairs)]:
 with (O/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
(O/'failure_cases.json').write_text(json.dumps(cases,indent=2)+'\n')
(O/'verification.json').write_text(json.dumps(dict(source_commit=commit,dataset_sha256=sha(ROOT/'inputs/gsm8k_740312_test.parquet'),verified_files=manifest,verified_predictions=384,verified_labels=384,bootstrap_seed=20261207,bootstrap_replicates=20000),indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for method,color,marker in [('fastdllm','#0072B2','o'),('wino','#D55E00','s')]:
 rr=[r for r in rows if r['method']==method]
 for ax,xkey in zip(axs,['mean_nfe','wall_seconds']):
  x=[r[xkey] for r in rr];y=np.array([r['accuracy']*100 for r in rr]);err=np.array([[100*(r['accuracy']-r['ci_low']) for r in rr],[100*(r['ci_high']-r['accuracy']) for r in rr]])
  ax.errorbar(x,y,yerr=err,fmt=marker+'-',color=color,capsize=3,label=method)
  for xx,yy,r in zip(x,y,rr):ax.annotate(str(r['threshold']),(xx,yy),xytext=(4,6),textcoords='offset points')
  ax.set_ylabel('Accuracy (%)');ax.grid(alpha=.2)
axs[0].set_xlabel('Mean generation NFE / question');axs[1].set_xlabel('Total condition wall time (s; includes setup)');axs[0].legend();fig.suptitle('LLaDA · GSM8K first 64 · seed 10 · block 32\n95% Wilson intervals; lines join measured settings only')
for ext in ['pdf','svg','png']:fig.savefig(O/('pareto.'+ext),dpi=300)
plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3.8),layout='constrained');y=np.arange(3);delta=np.array([p['delta_pp'] for p in pairs]);ax.errorbar(delta,y,xerr=[delta-np.array([p['ci_low_pp'] for p in pairs]),np.array([p['ci_high_pp'] for p in pairs])-delta],fmt='o',color='#D55E00',capsize=4);ax.axvline(0,color='gray',linestyle='--');ax.set_yticks(y,[f"λ₁ = {p['threshold']} ({p['wino_only']} wins / {p['fast_only']} losses)" for p in pairs]);ax.set_xlabel('WINO − Fast-dLLM accuracy (percentage points)');ax.set_title('Paired question bootstrap: 95% intervals\nSame threshold, unequal compute; one inference seed')
for ext in ['pdf','svg','png']:fig.savefig(O/('paired.'+ext),dpi=300)
print(json.dumps({'conditions':rows,'paired':pairs},indent=2))
