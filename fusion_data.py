"""Train-only aligned Stage 1 features and fold-specific M3 caches."""
import json
import pickletools
import zipfile
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FOLDS = [("aanya","yeongbin"),("adrianna","arthur"),("chenghao","zhiqing"),
         ("nikolaos","richa"),("shuang","yuma")]
CLASSES = np.arange(8)
def read_ids(path):
    """Read Unicode IDs; support legacy NumPy object-string IDs without executing pickle."""
    with np.load(path, allow_pickle=False) as data:
        try:
            return data["clip_ids"].astype(str)
        except ValueError:
            pass
    with zipfile.ZipFile(path) as archive, archive.open("clip_ids.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("Unsupported legacy ID-array header; regenerate unicode clip_ids.")
        if len(shape) != 1 or not dtype.hasobject:
            raise ValueError("Expected a 1-D object string array.")
        ops = list(pickletools.genops(stream.read()))
        starts = [i for i, (op, _, _) in enumerate(ops) if op.name == "EMPTY_LIST"]
        if len(starts) != 1:
            raise ValueError("Unexpected ID encoding; regenerate unicode clip_ids.")
        i = starts[0] + 1
        ids = []
        for op, val, _ in ops[i:]:
            if op.name == "APPENDS":
                break
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
                ids.append(val)
            elif op.name not in ("MEMOIZE", "MARK", "FRAME", "BINPUT", "LONG_BINPUT"):
                raise ValueError("Unexpected object-ID opcode: " + op.name)
        if len(ids) != shape[0] or len(set(ids)) != len(ids):
            raise ValueError("Invalid legacy clip IDs.")
        return np.asarray(ids, dtype=str)


def aligned_arrays(path, ids, names):
    src_ids = read_ids(path)
    if len(set(src_ids)) != len(src_ids) or set(src_ids) != set(ids):
        raise ValueError(f"Clip ID mismatch: {path}")
    lookup = {clip_id: i for i, clip_id in enumerate(src_ids)}
    order = [lookup[x] for x in ids]
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name][order] for name in names}


def load_train(src, cache):
    manifest = pd.read_csv(src/"manifest.csv")
    if len(manifest)!=208 or set(manifest.split)!={"train"} or not manifest.clip_id.is_unique:
        raise ValueError("Expected the original 208 unique train clips.")
    ids=manifest.clip_id.to_numpy(dtype=str)
    y=manifest.label.to_numpy(dtype=int)
    groups=manifest.participant.to_numpy(dtype=str)
    config=json.loads((cache/"config.json").read_text(encoding="utf-8"))
    if config["model"]!="M3" or config["epochs"]!=50 or config["embedding_dim"]!=32:
        raise ValueError("Use the original M3-50 cache, not the regularized variants.")
    if config["manifest_sha256"]!=sha256((src/"manifest.csv").read_bytes()).hexdigest():
        raise ValueError("M3 cache was trained using a different manifest.")
    if set(groups)!=set(p for fold in FOLDS for p in fold):
        raise ValueError("Participant roster differs from original folds.")
    text=aligned_arrays(src/"text_features.npz",ids,["text_without_title"])["text_without_title"].astype(np.float32)
    if text.shape!=(208,384) or not np.isfinite(text).all():
        raise ValueError("Unexpected MiniLM embeddings.")
    exo=[]
    for row in manifest.itertuples():
        with np.load(src/"visual_frames"/f"{row.clip_id}.npz",allow_pickle=False) as f:
            arr=f["exo"].astype(np.float32)
            frame_ids=f["frame_ids"]
        # Stage 1 sequence cache confirms frame alignment (no raw images read).
        with np.load(src/"sequences"/f"{row.clip_id}.npz",allow_pickle=False) as f:
            if not np.array_equal(frame_ids,f["frame_ids"]):
                raise ValueError(f"Frame ID mismatch: {row.clip_id}")
        if arr.shape!=(int(row.num_frames),512) or not len(arr) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid Exo sequence: {row.clip_id}")
        exo.append(arr)
    splits=[]
    for k,participants in enumerate(FOLDS,1):
        va=np.flatnonzero(np.isin(groups,participants)); tr=np.flatnonzero(~np.isin(groups,participants))
        if set(y[tr])!=set(CLASSES) or set(y[va])!=set(CLASSES):
            raise ValueError(f"Missing class in fold {k}")
        d=cache/f"fold_{k}"
        meta=json.loads((d/"metadata.json").read_text(encoding="utf-8"))
        if (meta["model"]!="M3" or meta["epoch"]!=50 or not meta["reload_verified"]
            or set(meta["validation_participants"])!=set(groups[va])
            or set(meta["train_participants"])!=set(groups[tr])
            or meta["checkpoint_sha256"]!=sha256((d/"m3_checkpoint.pt").read_bytes()).hexdigest()):
            raise ValueError(f"Invalid M3 checkpoint provenance: fold {k}")
        mocap=np.empty((len(ids),32),dtype=np.float32)
        for filename,index in [("train_embeddings.npz",tr),("val_embeddings.npz",va)]:
            with np.load(d/filename,allow_pickle=False) as z:
                saved=z["clip_ids"].astype(str)
                if len(saved)!=len(index) or len(set(saved))!=len(saved) or set(saved)!=set(ids[index]):
                    raise ValueError(f"Fold {k}: incorrect IDs in {filename}")
                lookup={v:i for i,v in enumerate(saved)}
                order=[lookup[v] for v in ids[index]]
                if int(z["fold"])!=k or not np.array_equal(z["labels"][order],y[index]) or not np.array_equal(z["participants"][order],groups[index]):
                    raise ValueError(f"Fold {k}: incorrect label/participant alignment")
                arr=z["embeddings"][order]
                if arr.shape!=(len(index),32) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid M3 embeddings in {d/filename}")
                mocap[index]=arr
        splits.append(dict(fold=k,tr=tr,va=va,mocap=mocap,m3_sha256=meta["checkpoint_sha256"]))
    return manifest,exo,text,splits


def prepare_fold(exo,text,mocap,y,tr,va):
    """Learn Exo and text standardization from the training subset only."""
    frame_rows=np.concatenate([exo[i] for i in tr])
    weights=np.concatenate([np.full(len(exo[i]),1/len(exo[i])) for i in tr])
    es=StandardScaler().fit(frame_rows,sample_weight=weights)
    ts=StandardScaler().fit(text[tr])
    def items(indices):
        return [dict(exo=es.transform(exo[i]).astype(np.float32),
                     text=ts.transform(text[i:i+1])[0].astype(np.float32),
                     mocap=mocap[i].astype(np.float32), label=int(y[i])) for i in indices]
    return items(tr),items(va),es,ts


def save_scalers(path, es, ts):
    np.savez_compressed(path,exo_mean=es.mean_,exo_scale=es.scale_,exo_var=es.var_,
                        text_mean=ts.mean_,text_scale=ts.scale_,text_var=ts.var_)


def restore_scalers(path):
    with np.load(path,allow_pickle=False) as z:
        result=[]
        for key in ("exo","text"):
            s=StandardScaler()
            s.mean_,s.scale_,s.var_=z[key+"_mean"],z[key+"_scale"],z[key+"_var"]
            s.n_features_in_=len(s.mean_)
            result.append(s)
    return tuple(result)
