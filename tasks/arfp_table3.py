#!/usr/bin/env python3
"""Exact evaluation *structure* for official Table 3 claim (not model inference).

Consumes privacy-reviewed per-image correctness booleans from genuine FR
predictions after the named restorers. Unlike cosine-threshold proxies, this
reports paper's PSR=1-FR accuracy. No synthetic measurements or verdict guesses.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random
from collections import defaultdict
from pathlib import Path

PAPER_ID = '2605.01217'
REFERENCE = {
    'DiffPure': {'ARFP': 93.4, 'Chameleon': 70.0, 'Fawkes': 23.1},
    'CycleGAN': {'ARFP': 86.5, 'Chameleon': 32.0, 'Fawkes': 18.4},
    'BINN': {'ARFP': 91.2, 'Chameleon': 22.0, 'Fawkes': 10.1},
}
REQUIRED = {'sample_id','identity_id','method','restorer','correct_after','evaluation_id'}

def check(rows):
    if not rows: raise ValueError('No measurements')
    seen=set()
    for i,r in enumerate(rows):
        if set(r)!=REQUIRED:
            raise ValueError(f'Row {i}: expected only {sorted(REQUIRED)}, got {sorted(r)}')
        if r['method'] not in {'ARFP','Chameleon','Fawkes'}: raise ValueError('Unknown method')
        if r['restorer'] not in REFERENCE: raise ValueError('Unknown restoration family')
        for fld in ('sample_id','identity_id','evaluation_id'):
            if not isinstance(r[fld],str) or not r[fld] or len(r[fld])>150:
                raise ValueError(f'Bad {fld}')
        if type(r['correct_after']) is not bool: raise ValueError('correct_after must be JSON boolean')
        key=(r['sample_id'],r['evaluation_id'],r['method'],r['restorer'])
        if key in seen: raise ValueError('Duplicate evaluated pair')
        seen.add(key)

def psr(rows):
    return 100 * sum(not r['correct_after'] for r in rows) / len(rows)

def interval(rows, n_boot=2000):
    by_identity=defaultdict(list)
    for r in rows: by_identity[r['identity_id']].append(r)
    ids=sorted(by_identity)
    if len(ids)<2: return None
    rng=random.Random(260501217)
    estimates=[]
    for _ in range(n_boot):
        sample=[r for _ in ids for r in by_identity[rng.choice(ids)]]
        estimates.append(psr(sample))
    estimates.sort()
    return [estimates[int(0.025*(n_boot-1))],estimates[int(0.975*(n_boot-1))]]

def audit(rows):
    check(rows)
    by_condition=defaultdict(list)
    by_eval=defaultdict(set)
    for r in rows:
        by_condition[(r['restorer'],r['method'])].append(r)
        by_eval[(r['restorer'],r['method'])].add((r['sample_id'],r['evaluation_id']))
    records=[]
    for (restorer,method),chunk in sorted(by_condition.items()):
        value=psr(chunk)
        records.append({'restorer':restorer,'method':method,'n_images':len(chunk),
              'n_identities':len({r['identity_id'] for r in chunk}),
              'psr_pct':round(value,6),'psr_ci95_subject_bootstrap':interval(chunk),
              'paper_psr_pct':REFERENCE[restorer][method],
              'delta_pct_points':round(value-REFERENCE[restorer][method],6)})
    comparisons=[]
    for restorer in REFERENCE:
        pair=[by_eval.get((restorer,method)) for method in ('ARFP','Chameleon','Fawkes')]
        if all(x is not None for x in pair):
            same = pair[0] == pair[1] == pair[2]
            comparisons.append({'restorer':restorer,'sample_and_evaluator_parity':same,
                                'paired_samples':len(pair[0]) if same else None})
    return records,comparisons

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--observations',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(argv)
    if a.out.exists(): ap.error('Output directory exists: immutable research runs only')
    meta=json.loads(a.protocol.read_text())
    for field in ('claim_source','model_provenance','dataset_provenance','preprocessing',
                  'recognizer_and_gallery','metric_protocol','attacker_config'):
        if not isinstance(meta.get(field),str) or not meta[field].strip():
            ap.error('Missing mandatory protocol field '+field)
    if not meta.get('genuine_measured_outputs') or not meta.get('consent_or_data_license_verified'):
        ap.error('Requires genuine model measurements and verified data permission')
    if not meta.get('frozen_split_and_threshold'):
        ap.error('Specify frozen identity splits and FR decision/evaluator settings')
    rows=[json.loads(line) for line in a.observations.read_text().splitlines() if line.strip()]
    result,parity=audit(rows)
    a.out.mkdir(parents=True)
    payload={'paper_id':PAPER_ID,'claim_table':'Table 3','status':'measured_not_independently_reviewed',
        'comparison_verified':all(c['sample_and_evaluator_parity'] for c in parity) and len(parity)==3,
        'reported_values_source':'https://arxiv.org/html/2605.01217v1 Table 3',
        'definition':'PSR=100*(1-mean(correct_after)) for the declared face-recognition protocol',
        'verdict':'inconclusive_pending_manual_parity_and_statistical_review',
        'protocol':meta,'conditions':result,'comparisons':parity,
        'sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest()
                  for k,v in {'observations':a.observations,'protocol':a.protocol}.items()}}
    (a.out/'table3_summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    with (a.out/'table3_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=result[0].keys()); writer.writeheader();writer.writerows(result)
    print(json.dumps({'conditions':len(result),'comparisons':parity,'verdict':payload['verdict']},indent=2))
if __name__=='__main__': main()