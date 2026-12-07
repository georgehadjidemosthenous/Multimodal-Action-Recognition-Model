"""Five-fold participant-grouped CV of F1/F2/F3 concatenation fusion."""
import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from fusion_data import load_train,prepare_fold,save_scalers,restore_scalers,FOLDS,CLASSES

MODELS=("F1","F2","F3")
MODALITIES=("exo","mocap","text")

def evaluate(model,loader,device):
    import torch
    model.eval()
    probs=[]
    with torch.no_grad():
        for batch in loader:
            *inputs,_=[v.to(device) for v in batch]
            probs.append(model(*inputs).softmax(dim=1).cpu().numpy())
    arr=np.concatenate(probs)
    if arr.shape!=(len(loader.dataset),8) or not np.isfinite(arr).all() or not np.allclose(arr.sum(1),1,atol=1e-5):
        raise RuntimeError("Invalid fusion probabilities.")
    return arr

def fit_fold(a,variant,fold,train_items,val_items,es,ts,y,out,device):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from fusion_model import FusionNet,collate
    k=fold["fold"]; tr,va=fold["tr"],fold["va"]
    seed=a.seed+k
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if device=="cpu": torch.set_num_threads(min(torch.get_num_threads(),4))
    else:
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    loader=DataLoader(train_items,batch_size=a.batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(seed),collate_fn=collate,num_workers=0)
    train_eval=DataLoader(train_items,batch_size=a.batch_size,shuffle=False,collate_fn=collate,num_workers=0)
    val=DataLoader(val_items,batch_size=a.batch_size,shuffle=False,collate_fn=collate,num_workers=0)
    model=FusionNet(variant,a.modalities).to(device)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if len(a.modalities)==3:
        expected={"F1":34440,"F2":35464,"F3":38216}[variant]
        if params!=expected: raise RuntimeError(f"Parameter count mismatch: {params} != {expected}")
    weights=torch.tensor(len(tr)/(8*np.bincount(y[tr],minlength=8)),dtype=torch.float32,device=device)
    loss_fn=nn.CrossEntropyLoss(weight=weights,reduction="none")
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    history=[]
    for epoch in range(a.epochs):
        model.train(); total=0.; correct=0
        for batch in loader:
            *inputs,labels=[v.to(device) for v in batch]
            optimizer.zero_grad(set_to_none=True)
            logits=model(*inputs)
            loss=loss_fn(logits,labels).mean()
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite fusion loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            total+=loss.item()*len(labels); correct+=int((logits.argmax(1)==labels).sum().item())
        history.append(dict(epoch=epoch+1,train_loss=total/len(tr),train_accuracy_dropout_on=correct/len(tr)))
        if (epoch+1)%10==0 or epoch+1==a.epochs:
            print(f"{variant} fold {k} epoch {epoch+1}/{a.epochs}: loss {total/len(tr):.4f} train acc {correct/len(tr):.4f}",flush=True)
    # Fixed checkpoint epoch. Outer validation only evaluated after training.
    p=evaluate(model,val,device); pt=evaluate(model,train_eval,device)
    d=out/variant/f"fold_{k}"; d.mkdir(parents=True)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},d/"fusion_checkpoint.pt")
    save_scalers(d/"scalers.npz",es,ts)
    es2,ts2=restore_scalers(d/"scalers.npz")
    np.testing.assert_array_equal(es.mean_,es2.mean_); np.testing.assert_array_equal(ts.scale_,ts2.scale_)
    check=FusionNet(variant,a.modalities).to(device)
    check.load_state_dict(torch.load(d/"fusion_checkpoint.pt",map_location="cpu",weights_only=True))
    np.testing.assert_allclose(p,evaluate(check,val,device),atol=1e-5,rtol=1e-5)
    pd.DataFrame(history).to_csv(d/"training_history.csv",index=False)
    row=dict(model=variant,fold=k,macro_f1=f1_score(y[va],p.argmax(1),labels=CLASSES,average="macro",zero_division=0),
             accuracy=accuracy_score(y[va],p.argmax(1)),train_accuracy=accuracy_score(y[tr],pt.argmax(1)),
             n_train=len(tr),n_validation=len(va),trainable_coefficients=params)
    meta={**row,"epoch":a.epochs,"seed":seed,"modalities":list(a.modalities),
          "m3_checkpoint_sha256":fold["m3_sha256"],
          "fusion_checkpoint_sha256":sha256((d/"fusion_checkpoint.pt").read_bytes()).hexdigest(),
          "validation_participants":list(FOLDS[k-1]),"reload_verified":True}
    (d/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"{variant} fold {k}: F1={row['macro_f1']:.4f}, acc={row['accuracy']:.4f}, train acc={row['train_accuracy']:.4f}",flush=True)
    return row,p

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("4256_dataset_split"))
    p.add_argument("--features-dir",type=Path)
    p.add_argument("--m3-cache",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--modalities",nargs="+",choices=MODALITIES,default=list(MODALITIES))
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--seed",type=int,default=4256)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or len(set(a.models))!=len(a.models) or len(set(a.modalities))!=len(a.modalities):
        p.error("Positive epochs/batch size and unique models/modalities required")
    a.modalities=tuple(m for m in MODALITIES if m in a.modalities)
    src=a.features_dir or a.root/"stage1_outputs"/"train"
    cache=a.m3_cache or a.root/"stage3_m3_cache"
    out=a.output or a.root/("stage3_fusion_outputs" if len(a.modalities)==3 else "stage3_fusion_ablation_"+"_".join(a.modalities))
    if out.exists():
        p.error(f"Output already exists: {out}; choose a new --output to preserve old results.")
    manifest,exo,text,splits=load_train(src,cache)
    y=manifest.label.to_numpy(dtype=int)
    classes=manifest[["label","action"]].drop_duplicates().sort_values("label").action.tolist()
    if len(classes)!=8: raise ValueError("Invalid class names")
    import torch
    device=("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not available")
    out.mkdir(parents=True)
    config=dict(models=a.models,modalities=a.modalities,embedding_dim=32,hidden_dim=32,
                epochs=a.epochs,batch_size=a.batch_size,seed=a.seed,device=device,
                torch_version=str(torch.__version__),lr=.001,weight_decay=.001,dropout=.35,
                class_names=classes,folds=FOLDS,checkpoint_selection="fixed final epoch",
                text_key="text_without_title",m3_cache=str(cache.resolve()),
                manifest_sha256=sha256((src/"manifest.csv").read_bytes()).hexdigest(),test_used=False)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    prepared=[prepare_fold(exo,text,f["mocap"],y,f["tr"],f["va"]) for f in splits]
    rows=[];summary=[];preds=[]
    for variant in a.models:
        oof=np.zeros((len(y),8),dtype=np.float32);assign=np.zeros(len(y),dtype=int); current=[]
        for f,prep in zip(splits,prepared):
            row,prob=fit_fold(a,variant,f,*prep,y,out,device)
            va=f["va"]; assert not assign[va].any()
            oof[va]=prob; assign[va]=f["fold"]; current.append(row)
        assert (assign>0).all()
        pred=oof.argmax(1); rows.extend(current)
        summary.append(dict(model=variant,modalities="+".join(a.modalities),
            mean_macro_f1=np.mean([r["macro_f1"] for r in current]),
            std_macro_f1=np.std([r["macro_f1"] for r in current],ddof=1),
            pooled_accuracy=accuracy_score(y,pred),
            pooled_macro_f1=f1_score(y,pred,labels=CLASSES,average="macro",zero_division=0),
            mean_train_accuracy=np.mean([r["train_accuracy"] for r in current]),
            mean_validation_accuracy=np.mean([r["accuracy"] for r in current]),
            mean_generalization_gap=np.mean([r["train_accuracy"]-r["accuracy"] for r in current]),
            trainable_coefficients=current[0]["trainable_coefficients"]))
        df=manifest[["clip_id","participant","label"]].copy()
        df["model"]=variant;df["fold"]=assign;df["predicted_label"]=pred
        for c in CLASSES: df[f"p_{c}"]=oof[:,c]
        preds.append(df)
        cm=confusion_matrix(y,pred,labels=CLASSES)
        pd.DataFrame(cm,index=classes,columns=classes).to_csv(out/variant/"oof_confusion.csv",index_label="true_action")
        pd.DataFrame(classification_report(y,pred,labels=CLASSES,target_names=classes,output_dict=True,zero_division=0)).T.to_csv(out/variant/"per_class_metrics.csv")
        pd.DataFrame(summary).to_csv(out/"cv_summary.csv",index=False)
        pd.DataFrame(rows).to_csv(out/"fold_metrics.csv",index=False)
        pd.concat(preds,ignore_index=True).to_csv(out/"oof_predictions.csv",index=False)
    print(pd.DataFrame(summary).sort_values("mean_macro_f1",ascending=False).to_string(index=False))
    print(f"Saved checkpoints and CV results to {out}. No held-out test accessed.")

if __name__=="__main__": main()
