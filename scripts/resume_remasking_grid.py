"""Resume the registered grid sequentially. Dry-run unless --execute."""
import argparse,fcntl,itertools,json,os,shutil,subprocess,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.evidence import run,freeze,sha256
S=ROOT/'runs/campaign_remasking_gsm8k_sweep64_seed10';SETUP=ROOT/'runs/resume_sweep_setup';V=ROOT/'vendor/remasking-dllm'
def save(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def verify(folder,protocol):
 p=folder/'condition.json'
 if not p.exists():return None
 c=json.loads(p.read_text());rs=[]
 for rel,h in c['files'].items():
  f=S/rel
  assert f.is_file() and sha256(f)==h,f'Hash mismatch {f}'
  rs.extend(json.loads(l) for l in f.read_text().splitlines())
 assert len(rs)==protocol['num_samples'] and [r['index'] for r in rs]==list(range(len(rs)))
 assert all(isinstance(r['is_correct'],bool) and isinstance(r['steps'],int) and r['steps']>0 and 'full_response' in r for r in rs)
 assert json.loads((folder/'run.json').read_text())['returncode']==0
 return c

def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args();SETUP.mkdir(exist_ok=True)
 lock=(SETUP/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 protocol=json.loads((S/'protocol.json').read_text());commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=V,text=True).strip();assert commit==protocol['source_git_commit']
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=V,text=True).strip(),'Dirty upstream source'
 grid=list(itertools.product(protocol['seeds'],protocol['block_lengths'],protocol['unmasking_thresholds'],protocol['methods']))
 def folder(cell):
  seed,block,t,m=cell;return S/f'llada_gsm8k_{m}_block{block}_seed{seed}_threshold{t}'
 def scan():
  cs=[]
  for cell in grid:
   c=verify(folder(cell),protocol)
   if c:
    seed,block,t,m=cell
    assert (c['seed'],c['block_length'],c['unmasking_threshold'],c['method'])==(seed,block,t,m)
    cs.append(c)
  return cs
 completed=scan();print(f'{len(completed)}/{len(grid)} verified',flush=True)
 for cell in grid:print('SKIP' if (folder(cell)/'condition.json').exists() else 'PENDING',cell,flush=True)
 if not a.execute:return
 os.environ['HF_HUB_ENABLE_HF_TRANSFER']='0'
 from huggingface_hub import snapshot_download
 model=protocol['local_snapshots']['model_path'];dataset=protocol['local_snapshots']['dataset_config.load_dataset_args.path']
 mp=snapshot_download('GSAI-ML/LLaDA-8B-Instruct',revision=model['revision'],allow_patterns=['*.json','*.safetensors','*.py','*.model'],max_workers=4)
 dp=snapshot_download('openai/gsm8k',repo_type='dataset',revision=dataset['revision'],allow_patterns=['README.md','main/*'],max_workers=2)
 manifest=json.loads((ROOT/'runs/campaign/setup/llada_weights_manifest.json').read_text())
 for name,entry in manifest['weights'].items():assert sha256(Path(mp)/name)==entry['sha256'],name
 os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONUNBUFFERED='1')
 import importlib.util
 spec=importlib.util.spec_from_file_location('gsm',V/'src/dataset_utils/gsm8k.py');gsm=importlib.util.module_from_spec(spec);spec.loader.exec_module(gsm)
 import pyarrow.parquet as pq
 gold=pq.read_table(next((Path(dp)/'main').glob('test*.parquet'))).to_pylist()
 freeze(SETUP)
 save(SETUP/'provenance.json',{'source_commit':commit,'model_snapshot':mp,'dataset_snapshot':dp,'weights_verified':manifest,'script_sha256':sha256(Path(__file__)),'hardware_change':'Restored six cells used Blackwell/torch2.15; resumed cells use current A40 environment; do not pool wall times.'})
 for cell in grid:
  dest=folder(cell)
  if verify(dest,protocol):continue
  seed,block,t,m=cell
  attempts=SETUP/'attempts'/dest.name;attempts.mkdir(parents=True,exist_ok=True)
  successful=[p for p in attempts.iterdir() if (p/'run.json').is_file() and json.loads((p/'run.json').read_text()).get('returncode')==0]
  attempt=sorted(successful)[-1] if successful else attempts/str(time.time_ns())
  attempt.mkdir(exist_ok=True)
  cmd=[sys.executable,'src/eval.py','--config',f'configs/llada/gsm8k/{m}.yaml','--seed',str(seed),'--set',f'generation_args.block_length={block}',f'model_path={mp}',f'dataset_config.load_dataset_args.path={dp}',f'method_args.wino.threshold={t}',f'num_samples={protocol["num_samples"]}']
  save(SETUP/'status.json',{'status':'running','completed':len(scan()),'total':len(grid),'active':dest.name,'attempt':str(attempt)})
  before={str(f):sha256(f) for f in (V/'results').rglob('*.jsonl')}
  try:
   if successful:
    meta=json.loads((attempt/'run.json').read_text());assert meta['command']==cmd
    import re
    names=re.findall(r'Results saved to (.+)',(attempt/'full.log').read_text())
    assert len(names)==1
    files=[V/names[0].strip()]
   else:
    meta=run(cmd,attempt,cwd=V)
    files=[f for f in (V/'results').rglob('*.jsonl') if before.get(str(f))!=sha256(f) and not f.name.endswith('_ff.jsonl')]
   assert len(files)==1,f'Expected one result, got {len(files)}'
   rows=[json.loads(l) for l in files[0].read_text().splitlines()];assert [r['index'] for r in rows]==list(range(protocol['num_samples']))
   for r in rows:
    assert gsm.gsm8k_extract_answer(r['full_response'])==r['prediction']
    assert gsm.gsm8k_is_correct(r['prediction'],gold[r['index']]['answer'])==r['is_correct']
   if dest.exists():
    assert not (dest/'condition.json').exists()
    shutil.move(str(dest),str(attempt/('prior_uncommitted_'+str(time.time_ns()))))
   staged=attempt/'validated';staged.mkdir();target=staged/'upstream_results/results.jsonl';target.parent.mkdir();shutil.copy2(files[0],target)
   for name in ['run.json','full.log']:shutil.copy2(attempt/name,staged/name)
   c={'seed':seed,'block_length':block,'method':m,'sample_count':len(rows),'elapsed_seconds':meta['elapsed_s'],'files':{str((dest/'upstream_results/results.jsonl').relative_to(S)):sha256(target)},'unmasking_threshold':t,'remasking_threshold':.8 if m=='wino' else 0,'resume_provenance':str((SETUP/'provenance.json').relative_to(ROOT))}
   save(staged/'condition.json',c);shutil.move(str(staged),str(dest));completed=scan()
   save(SETUP/'status.json',{'status':'completed' if len(completed)==len(grid) else 'running','completed':len(completed),'total':len(grid),'last_completed':dest.name})
   statefile=ROOT/'runs/campaign/state.json';state=json.loads(statefile.read_text());state['remasking_recovered_grid']={'task':'remasking','status':'completed' if len(completed)==len(grid) else 'running','completed_conditions':len(completed),'total_conditions':len(grid),'output':str((S/'summary.json').relative_to(ROOT))};save(statefile,state)
   print(f'VERIFIED {len(completed)}/{len(grid)}',flush=True)
  except Exception as e:
   save(SETUP/'status.json',{'status':'failed','completed':len(scan()),'total':len(grid),'active':dest.name,'error':str(e),'attempt':str(attempt)});raise
 save(S/'summary.json',{'conditions':scan(),'status':'completed','warning':'Mixed hardware/runtime; accuracy comparison requires sensitivity checks; wall times not pooled.'})
if __name__=='__main__':main()
