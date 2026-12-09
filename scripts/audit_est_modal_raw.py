#!/usr/bin/env python3
"""Conservative, read-only audit of a claimed EST Modal ZIP.

Does not trust a memo, claimed metrics or filenames as proof of execution.
Absent raw files => status UNVERIFIED, never SUCCESS by inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

EXPECTED_ARCHIVE_SHA256='4c236bf6c30f91c34746ca286d606432a257c5810f09d35fdca0ada484df37e1'
EXPECTED_AUTHOR_SHA256='39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2'

def sha256(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def inspect(archive,author=None):
    report={'source':'raw_ARCHIVE_not_audit_memo','archive':str(archive),
            'checks':{},'unverified':[],'errors':[]}
    if not archive.is_file():
        report['errors'].append('Raw Modal archive not provided')
        report['overall']='NOT_AUDITED'
        return report
    actual=sha256(archive)
    report['archive_sha256']=actual
    report['checks']['audit_claimed_archive_sha256_matches']=(actual==EXPECTED_ARCHIVE_SHA256)
    if not report['checks']['audit_claimed_archive_sha256_matches']:
        report['errors'].append('Archive differs from memo SHA256: may be another run or altered')
    try:
        with zipfile.ZipFile(archive) as z:
            bad=z.testzip()
            report['checks']['zip_crc_ok']=bad is None
            if bad:report['errors'].append('CRC failure: '+bad)
            names=[n for n in z.namelist() if not n.endswith('/')]
            report['member_count']=len(names)
            report['checkpoints']=[n for n in names if n.lower().endswith('.pt')]
            report['checks']['checkpoint_count_15']=len(report['checkpoints'])==15
            if len(report['checkpoints'])!=15:report['unverified'].append('Cannot verify claim of 15 checkpoints')
            jsons=[n for n in names if n.endswith('raw_results.json')]
            if len(jsons)!=1:
                report['unverified'].append('Expected unique raw_results.json not found')
            else:
                data=json.loads(z.read(jsons[0]))
                records=data.get('records')
                report['checks']['raw_results_count_15']=isinstance(records,list) and len(records)==15
                if not report['checks']['raw_results_count_15']:
                    report['unverified'].append('15 independent result records not directly verified')
                else:
                    report['raw_record_count']=len(records)
                    report['raw_keys_preview']=[sorted(x.keys()) if isinstance(x,dict) else type(x).__name__
                                                for x in records[:2]]
                    # No inference from paper; only check data that actually exists.
                    successes=[]
                    for record in records:
                        if not isinstance(record,dict):continue
                        value=record.get('final')
                        if isinstance(value,dict) and 'accuracy_pct' in value:
                            successes.append(value['accuracy_pct']==100.0)
                    report['checks']['all_explicit_final_training_accuracies_100']=(
                        len(successes)==15 and all(successes))
                    if len(successes)!=15:report['unverified'].append('No 15 explicit final train accuracies in records')
            for label,needle in [('numerical_tests','numerical_tests'),('benchmark','benchmark')]:
                matching=[n for n in names if needle in n and (n.endswith('.json') or n.endswith('.log') or n.endswith('.txt'))]
                report[f'{label}_log_paths']=matching
                if not matching:report['unverified'].append(f'{label} original logs absent')
                else:report['unverified'].append(f'{label} exit codes require manual parsing from raw logs')
            report['unverified'].append('1,500-epoch histories and 5/5 numeric tests require raw per-run log/history check')
    except (zipfile.BadZipFile,ValueError,KeyError,json.JSONDecodeError) as e:
        report['errors'].append('Archive parsing failed: '+str(e))
    if author is None:
        report['unverified'].append('Original private author ZIP unavailable to verify source SHA256')
    elif not author.is_file():
        report['errors'].append('Author ZIP path does not exist')
    else:
        report['checks']['author_private_source_sha256_matches']=(sha256(author)==EXPECTED_AUTHOR_SHA256)
        if not report['checks']['author_private_source_sha256_matches']:
            report['errors'].append('Private author source hash mismatch')
    report['overall']='FAILED' if report['errors'] else 'PARTIALLY_VERIFIED'
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--private-author-source',type=Path,default=None)
    ap.add_argument('--output',type=Path,default=None)
    a=ap.parse_args()
    r=inspect(a.archive,a.private_author_source)
    if a.output:
        if a.output.exists():ap.error('Output exists; never overwrite an audit')
        a.output.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
    raise SystemExit(2 if r['overall']!='PARTIALLY_VERIFIED' else 0)
if __name__=='__main__':main()