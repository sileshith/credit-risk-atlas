"""Explicit research commands. Locked runs are never automatically overwritten."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
from .common import load_json, sha256

def verify(root):
    protocol=load_json(root/"configs/research_protocol.json")
    stage=root/"data/processed/accepted_loans_staging.parquet"
    if sha256(stage)!=protocol["staging_sha256"]: raise RuntimeError("Staging hash mismatch")
    priv=root/"artifacts/private"
    split=load_json(priv/"split_manifest.json")
    lock=load_json(priv/"model_lock.json")
    evaluation=load_json(priv/"evaluation_complete.json")
    assert lock["protocol_sha256"]==sha256(root/"configs/research_protocol.json")
    assert lock["split_manifest_sha256"]==sha256(priv/"split_manifest.json")
    for name,item in split["splits"].items():
        if sha256(root/"data/processed/splits"/(name+".parquet"))!=item["private_split_sha256"]:raise RuntimeError(f"Partition changed: {name}")
    for item in lock["models"]:
        if sha256(priv/(item["model"]+".joblib"))!=item["sha256"]:raise RuntimeError("Model changed: "+item["model"])
    if evaluation["model_lock_sha256"]!=sha256(priv/"model_lock.json"):raise RuntimeError("Evaluation/model lock mismatch")
    if evaluation["result_sha256"]!=sha256(root/"reports/public/tables/holdout_metrics.csv"):raise RuntimeError("Metric table changed")
    print("Verified staging, protocol, five partitions, ten models, and locked evaluation table.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["stage","prepare","train","evaluate","eda","sensitivity","figures","report","verify"])
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--source",type=Path)
    a=p.parse_args();root=a.root.resolve()
    if not (root/"configs/research_protocol.json").is_file():p.error("Use --root pointing to the project root.")
    if a.command=="stage":
        if a.source is None:p.error("stage needs --source")
        c=load_json(root/"configs/research_protocol.json")
        subprocess.run([sys.executable,str(root/"scripts/prepare_lendingclub.py"),"--source",str(a.source.expanduser()),
                        "--project",str(root),"--expected-sha256",c["source_sha256"]],check=True)
    elif a.command=="prepare":
        if (root/"artifacts/private/split_manifest.json").exists() or (root/"data/processed/splits").exists():
            raise FileExistsError("Existing split run; reproduce in a fresh copy.")
        from .cohort import prepare
        prepare(root)
    elif a.command=="train":
        from .models import train
        train(root)
    elif a.command=="evaluate":
        from .evaluate import evaluate
        evaluate(root)
    elif a.command=="eda":
        from .eda import generate
        generate(root)
    elif a.command=="sensitivity":
        from .sensitivity import run
        run(root)
    elif a.command=="figures":
        from .figures import make
        make(root)
    elif a.command=="report":
        subprocess.run([sys.executable,str(root/"scripts/build_notebook.py"),"--root",str(root)],check=True)
    else:verify(root)

if __name__=="__main__":main()
