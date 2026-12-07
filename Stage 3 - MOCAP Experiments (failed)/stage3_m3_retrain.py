"""Retrain the selected M3 encoder on each original participant fold and cache its outputs.

Run beside the existing stage3_mocap_cv.py and mocap_neural.py.
The held-out test directory is never read.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from stage3_mocap_cv import load_data, CLASSES, FOLDS
from hashlib import sha256
from mocap_regularized import VARIANTS, AUGMENTATION, build_model, fit_point_scaler, scale_points, augment_clip


def fit_scalers(clips, tr):
    """Identical scaling to the original M3 experiment."""
    frame_rows = np.concatenate([clips[i]["global_features"] for i in tr])
    weights = np.concatenate([np.full(len(clips[i]["points"]),
                                      1 / len(clips[i]["points"])) for i in tr])
    gs = StandardScaler().fit(frame_rows, sample_weight=weights)
    ds = StandardScaler().fit(np.asarray([clips[i]["duration"] for i in tr]).reshape(-1, 1))
    return gs, ds


def restore_scalers(path):
    """Restore numeric scaler parameters without loading a pickled sklearn object."""
    with np.load(path, allow_pickle=False) as z:
        out = []
        for key in ("global", "duration"):
            s = StandardScaler()
            s.mean_ = z[key + "_mean"]
            s.scale_ = z[key + "_scale"]
            s.var_ = z[key + "_var"]
            s.n_features_in_ = len(s.mean_)
            out.append(s)
    return tuple(out)


def restore_point_scaler(path):
    """Return None for baseline/R1; XYZ mean/scale/var for R2-R4."""
    with np.load(path, allow_pickle=False) as z:
        if "point_mean" not in z:
            return None
        s = StandardScaler()
        s.mean_, s.scale_, s.var_ = z["point_mean"], z["point_scale"], z["point_var"]
        s.n_features_in_ = 3
        return s


def transform_clip(clip, label, gs, ds, ps=None):
    return dict(points=scale_points(clip["points"], ps),
                global_features=gs.transform(clip["global_features"]).astype(np.float32),
                duration=ds.transform([[clip["duration"]]])[0,0],
                label=int(label))


def transformed_items(clips, labels, indices, gs, ds, ps=None):
    return [transform_clip(clips[i], labels[i], gs, ds, ps) for i in indices]


def collect(model, loader, device):
    """Inference mode disables dropout; same encoder for both train and validation."""
    import torch
    model.eval()
    embeddings, probs = [], []
    with torch.no_grad():
        for batch in loader:
            *inputs, _ = [v.to(device) for v in batch]
            h = model.encode(*inputs)
            embeddings.append(h.cpu().numpy())
            probs.append(model.classifier(h).softmax(dim=1).cpu().numpy())
    h, p = np.concatenate(embeddings), np.concatenate(probs)
    if h.shape != (len(loader.dataset), 32) or p.shape != (len(loader.dataset), 8):
        raise ValueError("Unexpected embedding/probability shape.")
    if not np.isfinite(h).all() or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid embeddings or probabilities.")
    return h, p


def save_split(path, manifest, indices, h, p, fold):
    np.savez_compressed(path,
        clip_ids=manifest.clip_id.to_numpy(dtype=str)[indices],
        labels=manifest.label.to_numpy(dtype=int)[indices],
        participants=manifest.participant.to_numpy(dtype=str)[indices],
        embeddings=h.astype(np.float32), probabilities=p.astype(np.float32),
        fold=np.array(fold, dtype=int))


def run_fold(k, tr, va, clips, y, manifest, args, out, device):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from mocap_neural import collate

    seed = args.seed + k  # exact original fold-seed rule
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(),4))
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    variant = VARIANTS[args.variant]
    gs, ds = fit_scalers(clips, tr)
    ps = fit_point_scaler(clips, tr) if variant["point_scaler"] else None
    train_items = transformed_items(clips, y, tr, gs, ds, ps)
    val_items = transformed_items(clips, y, va, gs, ds, ps)
    train_source, train_collate = train_items, collate
    if variant["augment"]:
        # Only the shuffled training loader augments; train_eval/valid are clean.
        rng = np.random.default_rng(seed + 100000)
        train_source = [(clips[i], y[i]) for i in tr]
        def train_collate(batch):
            return collate([transform_clip(augment_clip(c, rng), label, gs, ds, ps)
                            for c,label in batch])
    train = DataLoader(train_source, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=train_collate, num_workers=0)
    # Sequential loaders preserve manifest order and clip-ID alignment.
    train_eval = DataLoader(train_items, batch_size=args.batch_size,
        shuffle=False, collate_fn=collate, num_workers=0)
    valid = DataLoader(val_items, batch_size=args.batch_size,
        shuffle=False, collate_fn=collate, num_workers=0)

    model = build_model(args.variant).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params != variant["params"]:
        raise ValueError(f"{args.variant}: expected {variant['params']} parameters, got {n_params}")
    counts = np.bincount(y[tr], minlength=8)
    weights = torch.tensor(len(tr)/(8*counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=variant["smoothing"], reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=variant["weight_decay"])
    history = []
    print(f"Fold {k}: train={len(tr)}, validation={len(va)}, seed={seed}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train:
            *inputs, labels = [a.to(device) for a in batch]
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(*inputs), labels).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()*len(labels)
        history.append({"epoch":epoch+1,"train_loss":total/len(tr)})
        if (epoch+1)%10 == 0 or epoch+1 == args.epochs:
            print(f"  epoch {epoch+1}/{args.epochs}: train loss {total/len(tr):.4f}", flush=True)

    # No validation-driven early stopping: use epoch 50 (default) as before.
    hv, pv = collect(model, valid, device)
    ht, pt = collect(model, train_eval, device)
    fold_dir = out / f"fold_{k}"
    fold_dir.mkdir()
    scaler_data = dict(global_mean=gs.mean_, global_scale=gs.scale_, global_var=gs.var_,
        duration_mean=ds.mean_, duration_scale=ds.scale_, duration_var=ds.var_)
    if ps is not None:
        scaler_data.update(point_mean=ps.mean_, point_scale=ps.scale_, point_var=ps.var_)
    np.savez_compressed(fold_dir/"scalers.npz", **scaler_data)
    # Save only CPU state_dict tensors. Load with weights_only=True in PyTorch.
    torch.save({name:value.detach().cpu() for name,value in model.state_dict().items()},
               fold_dir/"m3_checkpoint.pt")
    save_split(fold_dir/"train_embeddings.npz", manifest, tr, ht, pt, k)
    save_split(fold_dir/"val_embeddings.npz", manifest, va, hv, pv, k)
    pd.DataFrame(history).to_csv(fold_dir/"training_history.csv", index=False)
    # Verify that persisted checkpoint + scaler statistics reproduce saved embeddings.
    gs2, ds2 = restore_scalers(fold_dir/"scalers.npz")
    ps2 = restore_point_scaler(fold_dir/"scalers.npz")
    reloaded = build_model(args.variant).to(device)
    reloaded.load_state_dict(torch.load(fold_dir/"m3_checkpoint.pt", map_location="cpu", weights_only=True))
    check = DataLoader(transformed_items(clips,y,va,gs2,ds2,ps2),batch_size=args.batch_size,
                       shuffle=False,collate_fn=collate,num_workers=0)
    hc, pc = collect(reloaded,check,device)
    np.testing.assert_allclose(hv,hc,atol=1e-5,rtol=1e-5)
    np.testing.assert_allclose(pv,pc,atol=1e-5,rtol=1e-5)
    row = dict(model=args.variant, fold=k, n_train=len(tr), n_validation=len(va), seed=seed,
               macro_f1=f1_score(y[va],pv.argmax(1),labels=CLASSES,average="macro",zero_division=0),
               accuracy=accuracy_score(y[va],pv.argmax(1)),
               train_accuracy=accuracy_score(y[tr],pt.argmax(1)),
               train_macro_f1=f1_score(y[tr],pt.argmax(1),labels=CLASSES,average="macro",zero_division=0),
               trainable_coefficients=n_params)
    metadata = {**row, "train_participants":sorted(set(manifest.participant.iloc[tr])),
                "validation_participants":sorted(set(manifest.participant.iloc[va])),
                "epoch":args.epochs, "embedding_dim":32, "model":args.variant,
                "classes":CLASSES.tolist(),
                "checkpoint_sha256":sha256((fold_dir/"m3_checkpoint.pt").read_bytes()).hexdigest(),
                "reload_verified":True}
    (fold_dir/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"  VALIDATION: Macro F1={row['macro_f1']:.4f}, accuracy={row['accuracy']:.4f}; "
          f"train accuracy={row['train_accuracy']:.4f}; cache verified.",flush=True)
    return row, pv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("4256_dataset_split"))
    p.add_argument("--features-dir",type=Path,help="Override Stage 1 train feature directory")
    p.add_argument("--output",type=Path,help="New result directory (must not exist)")
    p.add_argument("--variant",choices=list(VARIANTS),default="M3")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--seed",type=int,default=4256)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args()
    if a.epochs < 1 or a.batch_size < 1:
        p.error("epochs and batch size must be positive")
    src=a.features_dir or a.root/"stage1_outputs"/"train"
    out=a.output or a.root/("stage3_m3_cache" if a.variant=="M3" else "stage3_m3_cache_"+a.variant)
    if out.exists():
        p.error(f"Output already exists: {out}. Specify a new --output to preserve previous results.")
    manifest,y,splits,clips,_=load_data(src,True)
    if len(y) != 208 or [len(va) for _,va in splits] != [33,44,36,53,42]:
        raise ValueError("Expected the original 208 training clips and fixed fold sizes.")
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    out.mkdir(parents=True)
    config=dict(model=a.variant,embedding_dim=32,folds=FOLDS,epochs=a.epochs,
                batch_size=a.batch_size,base_seed=a.seed,device=device,torch_version=str(torch.__version__),
                learning_rate=0.001,weight_decay=VARIANTS[a.variant]["weight_decay"],dropout=0.35,gradient_clip=5.0,
                variant_settings=VARIANTS[a.variant],augmentation_settings=AUGMENTATION if VARIANTS[a.variant]["augment"] else None,
                checkpoint_selection="fixed final epoch",test_used=False,
                manifest_sha256=sha256((src/"manifest.csv").read_bytes()).hexdigest(),
                class_names=manifest[["label","action"]].drop_duplicates().sort_values("label").action.tolist())
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    oof=np.zeros((len(y),8),dtype=np.float32)
    assign=np.zeros(len(y),dtype=int)
    rows=[]
    for k,(tr,va) in enumerate(splits,1):
        row,pv=run_fold(k,tr,va,clips,y,manifest,a,out,device)
        rows.append(row)
        if assign[va].any():
            raise RuntimeError("Duplicate validation clip")
        assign[va]=k
        oof[va]=pv
        pd.DataFrame(rows).to_csv(out/"fold_metrics.csv",index=False)
    assert (assign>0).all()
    pred=oof.argmax(1)
    df=manifest[["clip_id","participant","label"]].copy()
    df["fold"]=assign
    df["predicted_label"]=pred
    for i in CLASSES:
        df[f"p_{i}"]=oof[:,i]
    df.to_csv(out/"oof_predictions.csv",index=False)
    summary=dict(model=a.variant,trainable_coefficients=VARIANTS[a.variant]["params"],
                 mean_train_accuracy=float(np.mean([r["train_accuracy"] for r in rows])),
                 mean_validation_accuracy=float(np.mean([r["accuracy"] for r in rows])),
                 mean_generalization_gap=float(np.mean([r["train_accuracy"]-r["accuracy"] for r in rows])),
                 mean_macro_f1=float(np.mean([r["macro_f1"] for r in rows])),
                 std_macro_f1=float(np.std([r["macro_f1"] for r in rows],ddof=1)),
                 pooled_accuracy=float(accuracy_score(y,pred)),
                 pooled_macro_f1=float(f1_score(y,pred,labels=CLASSES,average="macro",zero_division=0)),
                 folds_completed=5)
    (out/"cv_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    pd.DataFrame([summary]).to_csv(out/"cv_summary.csv",index=False)
    print(json.dumps(summary,indent=2))
    print(f"Saved five independent fold caches to {out}. No test clips accessed.")

if __name__=="__main__":
    main()
