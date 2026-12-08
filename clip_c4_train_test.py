"""Final C4 evaluation: all 208 training clips -> 89 held-out test clips.

Run after extracting frozen CLIP embeddings for both splits:
    python clip_c4_train_test.py --root ".\\4256_dataset_split"

Keep this script alongside clip_prototype_cv.py. No new encoder training,
hyperparameter tuning, or other CLIP variants are performed.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, log_loss)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Reuse the exact original C4 representation and prototype construction.
from clip_prototype_cv import CLASSES, FOLDS, load_embeddings, prototypes, make_features


def load_test(src, train_manifest, train_meta):
    """Load and validate already-extracted test embeddings."""
    m = pd.read_csv(src / "manifest.csv")
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    assert len(m) == 89 and m.clip_id.is_unique
    assert set(m.split) == {"test"} and m.participant.nunique() == 6
    assert set(m.label) == set(CLASSES)
    assert not set(m.clip_id) & set(train_manifest.clip_id)
    assert not set(m.participant) & set(train_manifest.participant)
    names = train_manifest[["label", "action"]].drop_duplicates().set_index("label").action
    assert m.action.tolist() == [names[y] for y in m.label]
    assert meta["complete"] and meta["frozen"] and meta["split"] == "test"
    for key in ("model", "revision", "projection_dim", "context_length",
                "text_fields", "text_pooling", "event_title_used"):
        if meta[key] != train_meta[key]:
            raise ValueError(f"Train/test CLIP metadata differs: {key}")
    ego, exo, text = [], [], []
    for r in m.itertuples(index=False):
        with np.load(src / "frames" / f"{r.clip_id}.npz", allow_pickle=False) as z:
            assert str(z["clip_id"]) == r.clip_id
            frames = z["frame_ids"]
            assert len(frames) == r.num_frames and len(frames) > 0
            assert list(frames) == sorted(set(frames.tolist()))
            for view, store in (("ego", ego), ("exo", exo)):
                v = z[view].astype(float)
                assert v.shape == (r.num_frames, 512)
                assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
                store.append(v)
            t = z["text"].astype(float)
            assert t.shape == (512,) and np.isclose(np.linalg.norm(t), 1, atol=1e-5)
            text.append(t)
    return m, ego, exo, np.stack(text)


def evaluate(y, pred, prob):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=CLASSES, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(
        y, pred, labels=CLASSES, average="weighted", zero_division=0)
    return dict(n_clips=len(y), correct=int((y == pred).sum()),
                accuracy=float(accuracy_score(y, pred)), macro_precision=float(p),
                macro_recall=float(r), macro_f1=float(f), weighted_precision=float(pw),
                weighted_recall=float(rw), weighted_f1=float(fw),
                log_loss=float(log_loss(y, prob, labels=CLASSES)))


def save_test(out, manifest, names, pred, prob):
    y = manifest.label.to_numpy(dtype=int)
    metrics = evaluate(y, pred, prob)
    metrics.update(model="C4", modalities="ego+exo+text", n_features=40,
                   classifier_parameters=328, n_test_participants=6)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    norm = cm / cm.sum(axis=1, keepdims=True)
    for filename, matrix in (("counts", cm), ("normalized", norm)):
        pd.DataFrame(matrix, index=pd.Index(names, name="true_action"),
                     columns=names).to_csv(out / f"confusion_matrix_{filename}.csv")
    report = classification_report(y, pred, labels=CLASSES, target_names=names,
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv", index_label="action")
    rows = manifest[["clip_id", "participant", "action", "label"]].copy()
    rows["predicted_label"] = pred
    rows["predicted_action"] = np.asarray(names)[pred]
    for k in CLASSES:
        rows[f"p_{k}"] = prob[:, k]
    rows.to_csv(out / "test_predictions.csv", index=False)
    (out / "test_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_text = classification_report(y, pred, labels=CLASSES, target_names=names,
                                        zero_division=0)
    (out / "test_report.txt").write_text(report_text, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in CLASSES:
        for j in CLASSES:
            ax.text(j, i, f"{norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if norm[i,j] > .5 else "#142C46")
    readable = [n.replace("_", " ") for n in names]
    ax.set_xticks(CLASSES, readable, rotation=45, ha="right")
    ax.set_yticks(CLASSES, readable)
    ax.set(xlabel="Predicted label", ylabel="True label",
           title="CLIP C4 — Test confusion matrix (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix_normalized.png", dpi=180)
    plt.close(fig)
    print(report_text)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train_dir = args.root / "clip_outputs" / "train"
    test_dir = args.root / "clip_outputs" / "test"
    out = args.output or args.root / "clip_c4_test_outputs"
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}. Choose a new --output.")
    if not (test_dir / "metadata.json").is_file():
        raise FileNotFoundError("Extract the CLIP test embeddings first using --split test.")

    # Training: identical policy to the original C4 CV.
    train, ego, exo, text, _ = load_embeddings(train_dir)
    train_meta = json.loads((train_dir / "metadata.json").read_text(encoding="utf-8"))
    y = train.label.to_numpy(dtype=int)
    participants = train.participant.to_numpy(dtype=str)
    names = train[["label", "action"]].drop_duplicates().sort_values("label").action.tolist()
    indices = np.arange(len(y))
    features = np.empty((208, 40))
    for person in np.unique(participants):
        held = participants == person
        C_inner = prototypes(text, y, indices[~held])
        features[held] = make_features(indices[held], C_inner, ego, exo, text)

    # Final inference prototypes are constructed ONLY from the 208 train clips.
    C_final = prototypes(text, y, indices)
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                             max_iter=3000, random_state=4256)
    with threadpool_limits(limits=1):
        clf.fit(X, y)
    assert max(clf.n_iter_) < clf.max_iter
    assert np.array_equal(clf.classes_, CLASSES) and clf.coef_.shape == (8, 40)

    out.mkdir(parents=True)
    joblib.dump(dict(classifier=clf, scaler=scaler, prototypes=C_final,
                     class_names=names, clip_metadata=train_meta), out / "c4_model.joblib")
    train_metrics = evaluate(y, clf.predict(X), clf.predict_proba(X))
    (out / "train_summary.json").write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    print(f"Trained C4 on {len(y)} clips: 40 features, 328 classifier parameters.")
    print(f"Training accuracy (cross-fitted feature rows): {train_metrics['accuracy']:.4f}")

    # Inference: no fitting, no updates, no test labels in feature generation.
    test, test_ego, test_exo, test_text = load_test(test_dir, train, train_meta)
    Xt = make_features(np.arange(len(test)), C_final, test_ego, test_exo, test_text)
    assert Xt.shape == (89, 40)
    Xt = scaler.transform(Xt)
    pred, prob = clf.predict(Xt), clf.predict_proba(Xt)
    save_test(out, test, names, pred, prob)
    (out / "provenance.json").write_text(json.dumps(dict(
        model="C4", n_train=208, n_test=89, train_participants=sorted(set(participants)),
        test_participants=sorted(set(test.participant)), C=1.0,
        training_prototypes="leave-one-training-participant-out",
        inference_prototypes="all 208 training clips",
        scaler_fit="cross-fitted training features only",
        test_used_for_fit=False, post_hoc_test_evaluation=True,
        feature_order="Exo mean, Exo half-delta, Ego mean, Ego half-delta, Text scores"),
        indent=2), encoding="utf-8")
    print(f"Saved C4 model and test results to {out}")


if __name__ == "__main__":
    main()
