"""Train-only Mocap representation experiments on the Stage 1 point-cloud cache."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FOLDS = [
    ("aanya", "yeongbin"), ("adrianna", "arthur"),
    ("chenghao", "zhiqing"), ("nikolaos", "richa"), ("shuang", "yuma"),
]
NAMES = ("M0", "M1", "M2", "M3", "M4")
CLASSES = np.arange(8)


def read_clip(path, expected_frames):
    with np.load(path, allow_pickle=False) as z:
        raw = np.asarray(z["mocap"], dtype=np.float32)
        mask = np.asarray(z["marker_mask"], dtype=bool)
        frames = np.asarray(z["frame_mask"], dtype=bool)
        times = np.asarray(z["times"], dtype=float)
    if raw.ndim != 3 or raw.shape[-1] != 7 or mask.shape != raw.shape[:2]:
        raise ValueError(f"Expected [T,P,7] and [T,P] marker mask: {path}")
    if frames.shape != (len(raw),) or times.shape != (len(raw),):
        raise ValueError(f"Wrong temporal dimensions: {path}")
    raw, mask, times = raw[frames], mask[frames], times[frames]
    if len(raw) != expected_frames or not len(raw) or not mask.any(axis=1).all():
        raise ValueError(f"Unexpected frames or empty point cloud: {path}")
    if not np.isfinite(raw[mask]).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"Nonfinite valid points or invalid timestamps: {path}")
    # Compact valid points within each frame; never interpret marker index as identity.
    return [r[m].copy() for r, m in zip(raw, mask)], times


def half_delta(h):
    """Compare first and last floor(T/2) frames (ignore middle for odd T)."""
    n = len(h) // 2
    return h[-n:].mean(axis=0) - h[:n].mean(axis=0) if n else np.zeros(h.shape[1])


def representation(clouds, times):
    """Clip-local transforms only; no dataset-level statistics.
    Input XYZ is already clip-XY-centered and divided by 1000 by Stage 1.
    Preserves absolute Z in original Stage 1 coordinate units.
    """
    centers = np.stack([np.median(p[:, :3], axis=0) for p in clouds])
    reference = np.median(centers, axis=0)
    local = [p[:, :3] - c for p, c in zip(clouds, centers)]
    # Robust radius proxy, independent of absolute translation. Not measured height.
    radii = [np.quantile(np.linalg.norm(p, axis=1), 0.9) for p in local]
    scale = float(np.median(radii))
    if not np.isfinite(scale) or scale <= 1e-6:
        # Degenerate marker clouds: preserve Stage 1 units instead of dividing by tiny values.
        scale = 1.0
    points, globals_, stats = [], [], []
    for raw, centered, center in zip(clouds, local, centers):
        xyz = centered / scale
        src = raw[:, 3:]
        p = np.concatenate([xyz, src], axis=1).astype(np.float32)
        points.append(p)
        # XY displacement from clip center, absolute Z, robust XYZ extent,
        # and scale proxy. No frame index/delta is provided to unordered M2.
        extent = np.quantile(raw[:, :3], 0.9, axis=0) - np.quantile(raw[:, :3], 0.1, axis=0)
        g = np.asarray([*(center[:2] - reference[:2]), center[2],
                        *extent, np.log(scale)], dtype=np.float32)
        globals_.append(g)
        # 23 local stats, analogous to the original Stage 1 frame features.
        q = np.quantile(xyz, [0.1, 0.5, 0.9], axis=0).reshape(-1)
        stats.append(np.asarray([*xyz.mean(axis=0), *xyz.std(axis=0),
                                 *q, *np.ptp(xyz, axis=0),
                                 np.log1p(len(xyz)), *src.mean(axis=0), *g]))
    g = np.stack(globals_)
    h = np.stack(stats)  # [T,30]
    d = np.diff(h, axis=0)
    # Nominally one sampled image per second, but timestamps are irregular.
    # Differences are per sampled step, deliberately not labelled velocities.
    abs_delta = np.abs(d).mean(axis=0) if len(d) else np.zeros(h.shape[1])
    enhanced = np.concatenate([h.mean(axis=0), h.std(axis=0), half_delta(h),
                               h[-1] - h[0], abs_delta, [np.log1p(len(h))]])
    assert h.shape[1] == 30 and len(enhanced) == 151
    if not np.isfinite(enhanced).all():
        raise ValueError("Nonfinite enhanced features")
    return dict(points=points, global_features=g, duration=np.float32(np.log1p(len(h))),
                enhanced=enhanced.astype(np.float32), scale=scale,
                times=times)


def load_data(src, need_sequences):
    manifest = pd.read_csv(src / "manifest.csv")
    if set(manifest.split) != {"train"} or not manifest.clip_id.is_unique:
        raise ValueError("Only unique training clips are allowed.")
    ids = manifest.clip_id.to_numpy(dtype=str)
    y = manifest.label.to_numpy(dtype=int)
    groups = manifest.participant.to_numpy(dtype=str)
    if not np.array_equal(np.unique(y), CLASSES):
        raise ValueError("Expected all eight labels 0-7.")
    with np.load(src / "engineered_features.npz", allow_pickle=False) as z:
        base_ids = z["clip_ids"].astype(str)
        if len(set(base_ids)) != len(base_ids) or set(base_ids) != set(ids):
            raise ValueError("Engineered clip IDs mismatch.")
        lookup = {x:i for i,x in enumerate(base_ids)}
        order = [lookup[x] for x in ids]
        old = z["mocap"][order]
        if not np.array_equal(z["labels"][order], y) or not np.array_equal(z["participants"][order], groups):
            raise ValueError("Labels/participants differ between manifest and features.")
    if old.shape != (len(y), 57) or not np.isfinite(old).all():
        raise ValueError("Expected original 57 finite Mocap features.")
    roster = [p for group in FOLDS for p in group]
    if set(groups) != set(roster):
        raise ValueError("Training participant roster changed; redesign folds before comparing.")
    splits = []
    for people in FOLDS:
        valid = np.isin(groups, people)
        tr, va = np.flatnonzero(~valid), np.flatnonzero(valid)
        assert not set(groups[tr]) & set(groups[va])
        assert set(y[tr]) == set(y[va]) == set(CLASSES)
        splits.append((tr, va))
    clips = []
    if need_sequences:
        paths = [src / "sequences" / f"{i}.npz" for i in ids]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} training sequences missing; first: {missing[0]}. "
                                    "Run corrected Stage 1 preprocessing for train first.")
        for path, n in zip(paths, manifest.num_frames):
            clips.append(representation(*read_clip(path, int(n))))
        enhanced = np.stack([c["enhanced"] for c in clips])
        features = {"M0": old, "M1": np.concatenate([old, enhanced], axis=1)}
    else:
        features = {"M0": old}
    return manifest, y, splits, clips, features


def balanced_lr(x, y, tr, va):
    scaler = StandardScaler()
    a, b = scaler.fit_transform(x[tr].astype(float)), scaler.transform(x[va].astype(float))
    clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced", max_iter=3000, random_state=4256)
    clf.fit(a, y[tr])
    if np.max(clf.n_iter_) >= clf.max_iter:
        raise RuntimeError("LR did not converge.")
    assert np.array_equal(clf.classes_, CLASSES)
    return clf.predict_proba(b)


def run(args):
    models = args.models
    out = args.output or args.root / "stage3_mocap_outputs"
    src = args.features_dir or args.root / "stage1_outputs" / "train"
    manifest, y, splits, clips, features = load_data(src, any(m != "M0" for m in models))
    neural = any(m in ("M2","M3","M4") for m in models)
    if neural:
        from mocap_neural import fit_predict
    out.mkdir(parents=True, exist_ok=True)
    fold_rows, pred_rows, summary = [], [], []
    config = {"models":models, "n_train_clips":len(y), "folds":FOLDS,
              "LR_C":1.0, "epochs":args.epochs, "batch_size":args.batch_size,
              "seed":args.seed, "device":args.device, "test_used":False,
              "neural_lr":0.001, "neural_weight_decay":0.001, "dropout":0.35,
              "augmentation":False}
    (out / "config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    if clips:
        pd.DataFrame({"clip_id":manifest.clip_id,
                      "scale_proxy":[c["scale"] for c in clips],
                      "frames":[len(c["points"]) for c in clips]}).to_csv(out/"normalization_audit.csv",index=False)
        np.savez_compressed(out/"enhanced_mocap_features.npz", clip_ids=manifest.clip_id.to_numpy(dtype=str),
                            labels=y, participants=manifest.participant.to_numpy(dtype=str), mocap=features["M1"])
    mapping = manifest[["label","action"]].drop_duplicates().sort_values("label")
    if len(mapping) != 8:
        raise ValueError("Invalid action mapping.")
    for model in models:
        oof = np.zeros((len(y),8))
        assignment = np.zeros(len(y),dtype=int)
        rows = []
        for k,(tr,va) in enumerate(splits,1):
            if model in features:
                with threadpool_limits(limits=1):
                    prob = balanced_lr(features[model], y, tr, va)
                params = 8*(features[model].shape[1]+1)
            else:
                prob, params = fit_predict(model, clips, y, tr, va, args.epochs,
                                           args.batch_size, args.seed+k, args.device)
            if prob.shape != (len(va),8) or not np.isfinite(prob).all() or not np.allclose(prob.sum(1),1,atol=1e-5):
                raise RuntimeError(f"Invalid probabilities in {model}, fold {k}")
            oof[va] = prob
            assignment[va] = k
            pred = prob.argmax(1)
            f1 = f1_score(y[va], pred, labels=CLASSES, average="macro",zero_division=0)
            acc = accuracy_score(y[va], pred)
            rows.append(dict(model=model,fold=k,macro_f1=f1,accuracy=acc,
                             n_train=len(tr),n_validation=len(va),trainable_coefficients=params))
            print(f"{model} fold {k}: Macro F1={f1:.4f}, accuracy={acc:.4f}",flush=True)
        assert assignment.min() == 1
        pred = oof.argmax(1)
        summary.append(dict(model=model,mean_macro_f1=np.mean([r["macro_f1"] for r in rows]),
                            std_macro_f1=np.std([r["macro_f1"] for r in rows],ddof=1),
                            pooled_accuracy=accuracy_score(y,pred),
                            pooled_macro_f1=f1_score(y,pred,labels=CLASSES,average="macro",zero_division=0),
                            trainable_coefficients=params))
        fold_rows.extend(rows)
        for i,row in enumerate(manifest.itertuples()):
            pred_rows.append(dict(model=model,clip_id=row.clip_id,participant=row.participant,
                                  fold=assignment[i],true_label=y[i],predicted_label=pred[i],
                                  **{f"p_{j}":oof[i,j] for j in CLASSES}))
        names = mapping.action.tolist()
        pd.DataFrame(confusion_matrix(y,pred,labels=CLASSES),index=names,columns=names).to_csv(out/f"{model}_oof_confusion.csv",index_label="true_action")
        # Save completed candidates even if a subsequent training run is interrupted.
        pd.DataFrame(summary).to_csv(out/"cv_summary.csv",index=False)
        pd.DataFrame(fold_rows).to_csv(out/"fold_metrics.csv",index=False)
        pd.DataFrame(pred_rows).to_csv(out/"oof_predictions.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Saved results: {out}; no held-out test data used.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("4256_dataset_split"))
    p.add_argument("--features-dir",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--models",nargs="+",choices=NAMES,default=list(NAMES))
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--seed",type=int,default=4256)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("epochs and batch size must be positive")
    if len(set(args.models)) != len(args.models):
        p.error("Duplicate models")
    run(args)


if __name__ == "__main__":
    main()
