"""Full-train refit and held-out test of the original Stage 2 logistic baseline.

Run: python stage4_logistic_regression.py --root ".\\4256_dataset_split"
Fixed configuration: standard scaling, no-title text, Exo + engineered MoCap + Text.
No M3 or F2 checkpoint is used. Do not tune this model on the test results.
"""
import argparse
import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support, log_loss)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DIMS = {"exo": 1024, "mocap": 57, "text": 384}
EXPECTED = {"train": (208, 10), "test": (89, 6)}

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


def load_split(src, split):
    manifest = pd.read_csv(src / "manifest.csv")
    if set(manifest["split"]) != {split} or not manifest.clip_id.is_unique:
        raise ValueError(f"Expected unique {split} clips only.")
    if manifest[["clip_id", "label", "participant", "action"]].isna().any().any():
        raise ValueError("Missing manifest metadata.")
    n, n_people = EXPECTED[split]
    if len(manifest) != n or manifest.participant.nunique() != n_people:
        raise ValueError(f"Expected {n} clips and {n_people} participants in {split}.")
    ids = manifest.clip_id.to_numpy(dtype=str)
    y = manifest.label.to_numpy(dtype=int)
    groups = manifest.participant.to_numpy(dtype=str)
    mapping = manifest[["label", "action"]].drop_duplicates().sort_values("label")
    if len(mapping) != 8 or mapping.label.nunique() != 8 or mapping.action.nunique() != 8:
        raise ValueError("Expected consistent names for eight classes.")
    eng = aligned_arrays(src / "engineered_features.npz", ids,
                         ["labels", "participants", "mocap"])
    if not np.array_equal(eng["labels"], y) or not np.array_equal(eng["participants"], groups):
        raise ValueError("Engineered labels/participants differ from manifest.")
    blocks = {
        "exo": aligned_arrays(src / "visual_features.npz", ids, ["exo"])["exo"],
        "mocap": eng["mocap"],
        "text": aligned_arrays(src / "text_features.npz", ids,
                               ["text_without_title"])["text_without_title"],
    }
    for name, dim in DIMS.items():
        x = blocks[name]
        if x.shape != (n, dim) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {split} {name} shape or nonfinite values: {x.shape}")
    return manifest, y, mapping.reset_index(drop=True), blocks


def fit_baseline(blocks, y):
    scalers = {name: StandardScaler().fit(blocks[name].astype(float)) for name in DIMS}
    X = transform(blocks, scalers)
    clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                             max_iter=3000, random_state=4256)
    with threadpool_limits(limits=1):
        clf.fit(X, y)
    if np.max(clf.n_iter_) >= clf.max_iter:
        raise RuntimeError("Logistic regression convergence limit reached.")
    if clf.coef_.shape != (8, 1465):
        raise ValueError(f"Unexpected coefficient shape: {clf.coef_.shape}")
    return clf, scalers, X


def transform(blocks, scalers):
    X = np.concatenate([scalers[name].transform(blocks[name].astype(float))
                        for name in DIMS], axis=1)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite scaled features.")
    return X


def evaluate(clf, X, y, manifest, mapping, out):
    out.mkdir()
    classes = mapping.label.to_numpy(dtype=int)
    names = mapping.action.tolist()
    with threadpool_limits(limits=1):
        pred = clf.predict(X)
        prob = clf.predict_proba(X)
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1):
        raise ValueError("Invalid probabilities.")
    metrics = {"n_clips": len(y), "correct": int((pred == y).sum()),
               "accuracy": float(accuracy_score(y, pred)),
               "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
               "log_loss": float(log_loss(y, prob, labels=classes))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=classes,
                                                    average=avg, zero_division=0)
        metrics.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r),
                        f"{avg}_f1": float(f)})
    report = classification_report(y, pred, labels=classes, target_names=names,
                                   zero_division=0)
    report_dict = classification_report(y, pred, labels=classes, target_names=names,
                                        zero_division=0, output_dict=True)
    pd.DataFrame(report_dict).T.to_csv(out / "classification_report.csv", index_label="action")
    cm = confusion_matrix(y, pred, labels=classes)
    normalized = confusion_matrix(y, pred, labels=classes, normalize="true")
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / "confusion_matrix_counts.csv", index_label="true_action")
    pd.DataFrame(normalized, index=names, columns=names).to_csv(out / "confusion_matrix_normalized.csv", index_label="true_action")
    lookup = dict(zip(classes, names))
    predictions = manifest[["clip_id", "participant", "label", "action"]].rename(
        columns={"label": "true_label", "action": "true_action"}).copy()
    predictions["predicted_label"] = pred
    predictions["predicted_action"] = [lookup[v] for v in pred]
    predictions["correct"] = pred == y
    for i, c in enumerate(classes):
        predictions[f"p_{c}"] = prob[:, i]
    predictions.to_csv(out / "predictions.csv", index=False)
    (out / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "report.txt").write_text(report + "\n" + json.dumps(metrics, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(11, 9))
        ConfusionMatrixDisplay(normalized, display_labels=names).plot(
            ax=ax, cmap="Blues", values_format=".2f", xticks_rotation=45, colorbar=False)
        ax.set_title(f"Logistic regression — {out.name} (row-normalized)")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix_normalized.png", dpi=180)
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable; confusion matrices saved as CSV.")
    print(f"\n{out.name.upper()} -- {metrics['correct']}/{len(y)} correct")
    print(report)
    print(f"Log loss: {metrics['log_loss']:.6f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    src = args.root / "stage1_outputs"
    out = args.output or args.root / "stage4_logistic_regression_outputs"
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}. Use --output for a new run.")
    train, ytr, mapping, train_blocks = load_split(src / "train", "train")
    clf, scalers, Xtr = fit_baseline(train_blocks, ytr)
    if not np.array_equal(clf.classes_, mapping.label.to_numpy()):
        raise ValueError("Model class order differs from manifest.")
    # Fit is complete before the test files are read. Test data is never fitted.
    test, yte, test_mapping, test_blocks = load_split(src / "test", "test")
    if not mapping.equals(test_mapping):
        raise ValueError("Train/test class mapping differs.")
    if set(train.clip_id) & set(test.clip_id) or set(train.participant.str.casefold()) & set(test.participant.str.casefold()):
        raise ValueError("Train/test clip or participant overlap.")
    Xte = transform(test_blocks, scalers)
    out.mkdir(parents=True)
    np.savez_compressed(out / "logistic_parameters.npz", coefficients=clf.coef_,
                        intercept=clf.intercept_, classes=clf.classes_,
                        modalities=np.array(list(DIMS)), feature_dims=np.array(list(DIMS.values())),
                        class_names=mapping.action.to_numpy(dtype=str),
                        **{f"{m}_{k}": getattr(s, k + "_") for m, s in scalers.items()
                           for k in ("mean", "scale", "var")})
    config = {"modalities": list(DIMS), "feature_dimensions": DIMS,
              "text_mode": "no_title", "scaling": "standard", "C": 1.0,
              "solver": "lbfgs", "regularization": "L2", "class_weight": "balanced",
              "max_iter": 3000, "random_state": 4256, "iterations": clf.n_iter_.tolist(),
              "trainable_coefficients": int(clf.coef_.size + clf.intercept_.size),
              "scikit_learn_version": sklearn.__version__,
              "train_participants": sorted(set(train.participant)),
              "test_participants": sorted(set(test.participant)),
              "fit_split": "train", "test_used_for_fit_or_selection": False}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Fitted {len(train)} clips, {Xtr.shape[1]} features, {config['trainable_coefficients']} coefficients/biases.")
    training = evaluate(clf, Xtr, ytr, train, mapping, out / "train")
    testing = evaluate(clf, Xte, yte, test, mapping, out / "test")
    comparison = pd.DataFrame([{"split": "train", **training}, {"split": "test", **testing}])
    comparison.to_csv(out / "train_test_comparison.csv", index=False)
    print("\n" + comparison.to_string(index=False))
    print(f"Accuracy gap: {training['accuracy'] - testing['accuracy']:.4f}")
    print(f"Macro F1 gap: {training['macro_f1'] - testing['macro_f1']:.4f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
