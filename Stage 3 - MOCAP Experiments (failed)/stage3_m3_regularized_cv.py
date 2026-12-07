"""Run the predeclared M3-R1...R4 ladder, preserving a cache for each candidate."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

from mocap_regularized import VARIANTS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("4256_dataset_split"))
    p.add_argument("--features-dir",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--variants",nargs="+",choices=list(VARIANTS)[1:],default=list(VARIANTS)[1:])
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--seed",type=int,default=4256)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or len(set(a.variants))!=len(a.variants):
        p.error("Positive epochs/batch size and unique variants required.")
    out=a.output or a.root/"stage3_m3_regularized"
    if any((out/v).exists() for v in a.variants):
        p.error("One or more requested variant directories already exist. Choose a new --output or run only missing variants.")
    out.mkdir(parents=True,exist_ok=True)
    script=Path(__file__).with_name("stage3_m3_retrain.py")
    for v in a.variants:
        cmd=[sys.executable,str(script),"--root",str(a.root),"--variant",v,"--output",str(out/v),
             "--epochs",str(a.epochs),"--batch-size",str(a.batch_size),"--seed",str(a.seed),"--device",a.device]
        if a.features_dir is not None:
            cmd += ["--features-dir",str(a.features_dir)]
        print(f"\n===== {v} =====",flush=True)
        subprocess.run(cmd,check=True)
    # Collect completed candidates (allows running one variant at a time).
    rows=[]
    for v in list(VARIANTS)[1:]:
        candidate=out/v
        if (candidate/"cv_summary.json").is_file():
            config=json.loads((candidate/"config.json").read_text(encoding="utf-8"))
            if (config["epochs"], config["batch_size"], config["base_seed"]) != (a.epochs,a.batch_size,a.seed):
                print(f"Skipping {v}: incompatible settings"); continue
            rows.append(json.loads((candidate/"cv_summary.json").read_text(encoding="utf-8")))
    # Include actual baseline if the previous retraining cache exists and matches.
    baseline=a.root/"stage3_m3_cache"
    if (baseline/"cv_summary.json").is_file() and (baseline/"config.json").is_file():
        config=json.loads((baseline/"config.json").read_text(encoding="utf-8"))
        if (config["epochs"],config["batch_size"],config["base_seed"]) == (a.epochs,a.batch_size,a.seed):
            r=json.loads((baseline/"cv_summary.json").read_text(encoding="utf-8"))
            metrics=pd.read_csv(baseline/"fold_metrics.csv")
            r.update(model="M3",trainable_coefficients=10248,
                     mean_train_accuracy=float(metrics.train_accuracy.mean()),
                     mean_validation_accuracy=float(metrics.accuracy.mean()),
                     mean_generalization_gap=float((metrics.train_accuracy-metrics.accuracy).mean()))
            rows.insert(0,r)
    df=pd.DataFrame(rows).sort_values("mean_macro_f1",ascending=False)
    df.to_csv(out/"comparison.csv",index=False)
    print(df.to_string(index=False))
    print(f"Results: {out/'comparison.csv'}; held-out test data not accessed.")

if __name__=="__main__":
    main()
