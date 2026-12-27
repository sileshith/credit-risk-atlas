"""Conservative artifact-policy check for a sanitized release tree (not a private work tree)."""
import csv, hashlib, json, re, sys, zipfile
from pathlib import Path
from io import BytesIO
ROOT_NAMES={'.gitignore','Makefile','README.md','CITATION.cff','pyproject.toml','requirements-lock.txt'}
ALLOWED={'configs':{'.json','.csv'},'docs':{'.md'},'src':{'.py'},'scripts':{'.py','.mjs'},'tests':{'.py'},'notebooks':{'.ipynb'},'.github':{'.yml','.yaml'},'reports/public/figures':{'.png'},'reports/public/tables':{'.csv','.json'},'reports/public/presentation':{'.pptx','.json'}}
TEXT={'.py','.mjs','.md','.csv','.json','.ipynb','.html','.yml','.yaml','.toml','.cff','.txt'}
PATHS=re.compile(rb'(?:/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/|[A-Za-z]:\\Users\\|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')
IDS={'loan_id','member_id','id','zip_code','addr_state','emp_title','url','desc','title','row_id','borrower_id'}
SKIP={'.git','.pytest_cache','__pycache__','.venv'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def allowed(p):
    s=p.as_posix()
    if s in ROOT_NAMES or s in {'reports/public/CreditRisk_Atlas_Research_Report.html','release_manifest.json'}:return True
    return any(s.startswith(k+'/') and p.suffix in v for k,v in ALLOWED.items())
def inspect(root):
    problems=[];files=[]
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if any(part in SKIP for part in rel.parts) or p.is_dir():continue
        if p.is_symlink() or not allowed(rel):problems.append('not allowlisted: '+str(rel));continue
        if p.suffix in TEXT and PATHS.search(p.read_bytes()) and rel.as_posix()!='scripts/verify_public_release.py':problems.append('private path or secret-shaped string: '+str(rel))
        if str(rel).startswith('reports/public/tables/') and p.suffix=='.csv':
            with p.open(encoding='utf-8',newline='') as f:
                reader=csv.reader(f);headers=next(reader,[]);bad=IDS&set(headers)
                if bad:problems.append('potential individual fields: '+str(rel)+' '+str(bad))
                if sum(1 for _ in reader)>10000:problems.append('unexpectedly large aggregate table: '+str(rel))
        if p.suffix=='.pptx':
            with zipfile.ZipFile(p) as z:
                if z.testzip():problems.append('PPTX corrupt: '+str(rel))
                for n in z.namelist():
                    if n.endswith('.xml') and PATHS.search(z.read(n)):problems.append('private path in presentation XML: '+n)
        if p.suffix=='.ipynb':
            nb=json.loads(p.read_text())
            for c in nb['cells']:
                if c['cell_type']=='code' and (c['execution_count'] is None or any(o['output_type']=='error' for o in c['outputs'])):problems.append('notebook cell not successfully executed')
        if rel.as_posix()!='release_manifest.json':files.append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    return files,problems
def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();files,problems=inspect(root)
    if problems:
        print('\n'.join(problems),file=sys.stderr);raise SystemExit(1)
    manifest=root/'release_manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text())
        if m['files']!=files:raise SystemExit('Release manifest differs from files; review or regenerate for new release.')
    else:manifest.write_text(json.dumps({'version':'1.1.0','scope':'sanitized aggregate research artifact','files':files},indent=2)+'\n')
    print(f'Public release policy passed: {len(files)} files plus manifest.')
if __name__=='__main__':main()
