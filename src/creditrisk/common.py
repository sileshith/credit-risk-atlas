from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def load_json(p):
    return json.loads(Path(p).read_text())

def dump_json(p, data):
    def default(x):
        if isinstance(x,(np.integer,np.floating,np.bool_)): return x.item()
        if hasattr(x,"isoformat"): return x.isoformat()
        raise TypeError(type(x).__name__)
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,allow_nan=False,default=default)+"\n")

def context(root):
    root=Path(root).resolve()
    return root,load_json(root/"configs/research_protocol.json")

def table_dir(root):
    p=Path(root)/"reports/public/tables";p.mkdir(parents=True,exist_ok=True);return p

def safe_float(x):
    return float(x) if np.isfinite(x) else None
