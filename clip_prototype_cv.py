"""Ego + Exo + Text CLIP prototype experiments, train-only grouped CV.

Run: python clip_prototype_cv.py --root ".\\4256_dataset_split"

No PyTorch, raw images or model downloads are needed after CLIP extraction.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FOLDS = [("aanya", "yeongbin"), ("adrianna", "arthur"),
         ("chenghao", "zhiqing"), ("nikolaos", "richa"), ("shuang", "yuma")]
CLASSES = np.arange(8)
DIMENSIONS = {"C0": 8, "C1": 8, "C2": 16, "C3": 24, "C4": 40}
DESCRIPTIONS = {
    "C0": "zero-shot canonical prompts, mean Ego/Exo scores",
    "C1": "Text prototype similarity",
    "C2": "Ego + Exo mean similarity",
    "C3": "Ego + Exo mean similarity + Text similarity",
    "C4": "Ego + Exo mean/half-difference + Text similarity",
}


def normalized(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or (norm < 1e-12).any():
        raise ValueError("Invalid embedding")
    return x / norm


def load_embeddings(src):
    manifest = pd.read_csv(src / "manifest.csv")
    assert len(manifest) == 208 and manifest.clip_id.is_unique
    assert set(manifest.split) == {"train"}
    assert set(manifest.participant) == {p for fold in FOLDS for p in fold}
    assert set(manifest.label) == set(CLASSES)
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    assert meta["complete"] and meta["frozen"] and meta["split"] == "train"
    assert not meta["event_title_used"] and meta["projection_dim"] == 512
    ego, exo, text = [], [], []
    for r in manifest.itertuples(index=False):
        with np.load(src / "frames" / f"{r.clip_id}.npz", allow_pickle=False) as z:
            assert str(z["clip_id"]) == r.clip_id
            frames = z["frame_ids"]
            assert len(frames) == r.num_frames and len(set(frames)) == len(frames)
            assert list(frames) == sorted(frames.tolist())
            for view, store in [("ego", ego), ("exo", exo)]:
                x = z[view].astype(float)
                assert x.shape == (r.num_frames, 512) and len(x) > 0
                assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
                store.append(x)
            t = z["text"].astype(float)
            assert t.shape == (512,) and np.isclose(np.linalg.norm(t), 1, atol=1e-5)
            text.append(t)
    with np.load(src / "canonical_prompts.npz", allow_pickle=False) as z:
        assert np.array_equal(z["labels"], CLASSES)
        class_names = manifest[["label", "action"]].drop_duplicates().sort_values("label").action
        assert list(z["class_names"]) == class_names.tolist()
        canonical = z["embeddings"].astype(float)
        assert canonical.shape == (8, 512)
    return manifest, ego, exo, np.stack(text), normalized(canonical)


def prototypes(text, labels, indices):
    """Class means of training text, followed by L2 normalization."""
    assert set(labels[indices]) == set(CLASSES)
    return normalized(np.stack([
        text[indices[labels[indices] == k]].mean(axis=0) for k in CLASSES
    ]))


def pool_similarity(frames, C):
    """Return eight means and eight last-half minus first-half scores."""
    scores = frames @ C.T
    half = len(scores) // 2
    delta = scores[-half:].mean(0) - scores[:half].mean(0) if half else np.zeros(8)
    return scores.mean(0), delta


def make_features(indices, C, ego, exo, text):
    rows = []
    for i in indices:
        em, ed = pool_similarity(exo[i], C)
        gm, gd = pool_similarity(ego[i], C)
        ts = text[i] @ C.T
        rows.append(np.r_[em, ed, gm, gd, ts])
    return np.stack(rows)


def select_features(x, model):
    # Column order: Exo mean, Exo delta, Ego mean, Ego delta, Text.
    visual_mean = np.r_[0:8, 16:24]
    if model == "C1":
        return x[:, 32:40]
    if model == "C2":
        return x[:, visual_mean]
    if model == "C3":
        return x[:, np.r_[visual_mean, 32:40]]
    return x


def run_cv(manifest, ego, exo, text, canonical, out):
    y = manifest.label.to_numpy(dtype=int)
    groups = manifest.participant.to_numpy(dtype=str)
    names = manifest[["label", "action"]].drop_duplicates().sort_values("label").action.tolist()
    n = len(y)
    oof = {model: np.full(n, -1, dtype=int) for model in DIMENSIONS}
    fold_rows, predictions = [], []
    out.mkdir(parents=True, exist_ok=False)
    for fold, people in enumerate(FOLDS, 1):
        va = np.flatnonzero(np.isin(groups, people))
        tr = np.flatnonzero(~np.isin(groups, people))
        assert set(y[tr]) == set(y[va]) == set(CLASSES)

        # C0: fixed class prompts, no training or scaling, visual views only.
        zero = np.stack([(ego[i] @ canonical.T).mean(0)/2 +
                         (exo[i] @ canonical.T).mean(0)/2 for i in va])

        # Each training participant is encoded using prototypes excluding them.
        # Thus the classifier never sees a training text compared to itself.
        train_features = np.empty((len(tr), 40))
        for person in np.unique(groups[tr]):
            held = groups[tr] == person
            inner = tr[~held]
            C_inner = prototypes(text, y, inner)
            train_features[held] = make_features(tr[held], C_inner, ego, exo, text)

        # Validation prototypes use all outer-fold training participants ONLY.
        C = prototypes(text, y, tr)
        val_features = make_features(va, C, ego, exo, text)
        np.savez_compressed(out / f"fold_{fold}_prototypes.npz",
                            prototypes=C, labels=CLASSES, class_names=np.asarray(names))

        for model, d in DIMENSIONS.items():
            if model == "C0":
                pred = zero.argmax(1)
                prob = None  # cosine scores are not calibrated probabilities
                train_acc = train_loss = val_loss = np.nan
            else:
                a = select_features(train_features, model)
                b = select_features(val_features, model)
                assert a.shape == (len(tr), d) and b.shape == (len(va), d)
                scaler = StandardScaler()
                a, b = scaler.fit_transform(a), scaler.transform(b)
                clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                                         max_iter=3000, random_state=4256)
                with threadpool_limits(limits=1):
                    clf.fit(a, y[tr])
                    pred, prob = clf.predict(b), clf.predict_proba(b)
                    train_acc = accuracy_score(y[tr], clf.predict(a))
                    train_loss = log_loss(y[tr], clf.predict_proba(a), labels=CLASSES)
                    val_loss = log_loss(y[va], prob, labels=CLASSES)
                assert max(clf.n_iter_) < clf.max_iter
                assert np.array_equal(clf.classes_, CLASSES)
            oof[model][va] = pred
            f1 = f1_score(y[va], pred, labels=CLASSES, average="macro", zero_division=0)
            acc = accuracy_score(y[va], pred)
            fold_rows.append(dict(model=model, fold=fold, train_clips=len(tr), val_clips=len(va),
                                  macro_f1=f1, accuracy=acc, train_accuracy=train_acc,
                                  train_log_loss=train_loss, validation_log_loss=val_loss))
            for j, i in enumerate(va):
                scores = {f"p_{k}": prob[j, k] for k in CLASSES} if prob is not None else {
                    f"similarity_{k}": zero[j, k] for k in CLASSES}
                predictions.append(dict(model=model, fold=fold, clip_id=manifest.clip_id.iloc[i],
                                        participant=groups[i], true_label=y[i],
                                        predicted_label=pred[j], **scores))
            print(f"{model} fold {fold}: macro F1={f1:.4f}, accuracy={acc:.4f}")
    fold_metrics = pd.DataFrame(fold_rows)
    summary = []
    for model, d in DIMENSIONS.items():
        pred = oof[model]
        assert (pred >= 0).all()
        f = fold_metrics[fold_metrics.model == model]
        summary.append(dict(model=model, description=DESCRIPTIONS[model], n_features=d,
                            classifier_parameters=0 if model == "C0" else 8*(d+1),
                            mean_macro_f1=f.macro_f1.mean(), std_macro_f1=f.macro_f1.std(ddof=1),
                            pooled_macro_f1=f1_score(y, pred, labels=CLASSES, average="macro"),
                            pooled_accuracy=accuracy_score(y, pred),
                            mean_train_accuracy=f.train_accuracy.mean(),
                            mean_train_log_loss=f.train_log_loss.mean(),
                            mean_validation_log_loss=f.validation_log_loss.mean()))
        cm = confusion_matrix(y, pred, labels=CLASSES)
        pd.DataFrame(cm, index=names, columns=names).to_csv(out / f"{model}_oof_confusion.csv")
    summary = pd.DataFrame(summary).sort_values("mean_macro_f1", ascending=False)
    summary.to_csv(out / "cv_summary.csv", index=False)
    fold_metrics.to_csv(out / "fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "oof_predictions.csv", index=False)
    (out / "config.json").write_text(json.dumps(dict(
        folds=FOLDS, C=1, solver="lbfgs", class_weight="balanced", seed=4256,
        train_prototypes="cross-fitted leave-one-participant-out within outer training fold",
        validation_prototypes="all outer training participants",
        scaling="fit on cross-fitted training features only",
        half_difference="last equal half minus first equal half; singleton zero",
        test_used=False), indent=2), encoding="utf-8")
    print("\n" + summary[["model", "mean_macro_f1", "std_macro_f1", "pooled_accuracy",
                          "classifier_parameters"]].to_string(index=False))
    print(f"Saved results to {out}; test data not accessed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    src = args.features_dir or args.root / "clip_outputs" / "train"
    out = args.output or args.root / "clip_cv_outputs"
    run_cv(*load_embeddings(src), out)


if __name__ == "__main__":
    main()
