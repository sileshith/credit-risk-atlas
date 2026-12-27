"""Compare aggregate reruns without treating runtime metadata as scientific results."""
import argparse,json,math
from pathlib import Path
import pandas as pd

def equal(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items() if k not in {'model_lock_sha256','elapsed_seconds','fit_seconds'})
    if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if type(a) is float and type(b) is float:return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    return a==b

def run(reference,repeat):
    checks={}
    for p in sorted(repeat.iterdir()):
        q=reference/p.name
        if not q.is_file() or p.name.endswith('reproduction_check.json'):continue
        try:
            if p.suffix=='.csv':
                a,b=pd.read_csv(q),pd.read_csv(p)
                try: pd.testing.assert_frame_equal(a,b,check_exact=True);state='exact'
                except AssertionError:
                    pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-12,atol=1e-12);state='within tolerance'
            elif p.suffix=='.json':
                a,b=json.loads(q.read_text()),json.loads(p.read_text())
                if a==b:state='exact'
                else:
                    assert equal(a,b);state='within tolerance / runtime metadata'
            else:continue
        except (AssertionError,ValueError):state='different'
        checks[p.name]=state
    return {'scope':'Separate working directory, original gzip through original locked research pipeline, same installed direct dependencies',
            'exit_status':0,'matched_exact':sum(v=='exact' for v in checks.values()),'matched_tolerance_or_metadata':sum(v.startswith('within') for v in checks.values()),
            'mismatches':[k for k,v in checks.items() if v=='different'],'numeric_rtol':1e-12,'numeric_atol':1e-12,
            'ignored_metadata_keys':['model_lock_sha256','elapsed_seconds','fit_seconds'],'checks':checks,
            'fresh_dependency_install':False,'hosted_ci_run':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('repeat',type=Path);args=p.parse_args()
    out=run(args.reference,args.repeat);print(json.dumps(out,indent=2))
    if out['mismatches']:raise SystemExit(1)
