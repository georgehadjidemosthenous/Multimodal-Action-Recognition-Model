"""Stage 2: participant-disjoint, train-only modality selection (no test access)."""
import argparse
import itertools
import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MODALITIES = ("ego", "exo", "mocap", "attention", "text")
# Fixed from participant/class coverage, not model scores.
FOLDS = [
    ("aanya", "yeongbin"),
    ("adrianna", "arthur"),
    ("chenghao", "zhiqing"),
    ("nikolaos", "richa"),
    ("shuang", "yuma"),
]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--features-dir", type=Path, help="Override train Stage 1 directory.")
    parser.add_argument("--output", type=Path, help="Override the Stage 2 result directory.")
    args = parser.parse_args()
    src = args.features_dir or args.root / "stage1_outputs" / "train"
    out = args.output or args.root / "stage2_outputs"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(src / "manifest.csv")
    if set(manifest["split"]) != {"train"} or not manifest["clip_id"].is_unique:
        raise ValueError("Expected unique training clips only.")
    ids = manifest.clip_id.to_numpy(dtype=str)
    y = manifest.label.to_numpy(dtype=int)
    groups = manifest.participant.to_numpy(dtype=str)
    classes = np.sort(np.unique(y))
    if len(classes) != 8:
        raise ValueError("Expected all eight classes.")
    mapping = manifest[["label", "action"]].drop_duplicates().sort_values("label")
    if len(mapping) != 8:
        raise ValueError("Inconsistent class names.")
    labels = mapping.action.tolist()
    engineered = aligned_arrays(src / "engineered_features.npz", ids,
                                ["labels", "participants", "mocap", "attention"])
    if not np.array_equal(engineered.pop("labels"), y) or not np.array_equal(engineered.pop("participants"), groups):
        raise ValueError("Engineered labels/participants differ from manifest.")
    visual = aligned_arrays(src / "visual_features.npz", ids, ["ego", "exo"])
    textual = aligned_arrays(src / "text_features.npz", ids, ["text_all", "text_without_title"])
    blocks = {**visual, **engineered, "text": textual["text_without_title"]}
    for name, arr in {**blocks, "full_text": textual["text_all"]}.items():
        if arr.ndim != 2 or arr.shape[0] != len(y) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid feature block: {name}")
    if set(groups) != set(itertools.chain.from_iterable(FOLDS)):
        raise ValueError("Participant roster changed; redesign folds without model scores.")
    assignment = np.zeros(len(y), dtype=int)
    splits = []
    fold_rows = []
    for fold, people in enumerate(FOLDS, start=1):
        test = np.flatnonzero(np.isin(groups, people))
        train = np.flatnonzero(~np.isin(groups, people))
        assert not set(groups[train]) & set(groups[test])
        assert set(y[train]) == set(y[test]) == set(classes)
        assert not assignment[test].any()
        assignment[test] = fold
        splits.append((train, test))
        fold_rows.append({"fold": fold, "validation_participants": "+".join(people),
                          "n_train": len(train), "n_validation": len(test),
                          **{name: int((y[test] == c).sum()) for c, name in zip(classes, labels)}})
    assert assignment.min() == 1
    pd.DataFrame(fold_rows).to_csv(out / "folds.csv", index=False)
    manifest[["clip_id", "participant", "label", "action"]].assign(fold=assignment).to_csv(out / "fold_assignments.csv", index=False)
    combos = [(m,) for m in MODALITIES] + list(itertools.combinations(MODALITIES, 3))
    results, fold_results, predictions = [], [], []
    # Same 15 candidates and folds in both scaling protocols.
    # Full-text sensitivity runs only for candidates that contain text.
    conditions = [("standard", "no_title"), ("block_balanced", "no_title"),
                  ("standard", "full_title"), ("block_balanced", "full_title")]
    with threadpool_limits(limits=1):
        for scaling, text_mode in conditions:
            source = {**blocks, "text": textual["text_all"] if text_mode == "full_title" else blocks["text"]}
            # Fit only on fold training clips, reuse across candidate combinations.
            prepared = []
            for tr, va in splits:
                b = {}
                for name, arr in source.items():
                    scaler = StandardScaler()
                    a = scaler.fit_transform(arr[tr].astype(float))
                    v = scaler.transform(arr[va].astype(float))
                    # Equalize dimensionality contribution, fixed 57-feature reference.
                    if scaling == "block_balanced":
                        factor = np.sqrt(57 / arr.shape[1])
                        a *= factor
                        v *= factor
                    b[name] = (a, v)
                prepared.append(b)
            for combo in combos:
                if text_mode == "full_title" and "text" not in combo:
                    continue
                name = "+".join(combo)
                oof = np.full(len(y), -1, dtype=int)
                prob = np.zeros((len(y), len(classes)))
                rows = []
                for fold, ((tr, va), b) in enumerate(zip(splits, prepared), start=1):
                    Xtr = np.concatenate([b[m][0] for m in combo], axis=1)
                    Xva = np.concatenate([b[m][1] for m in combo], axis=1)
                    # lbfgs uses multinomial loss and L2 regularization by default.
                    clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                                             max_iter=3000, random_state=4256)
                    clf.fit(Xtr, y[tr])
                    if np.max(clf.n_iter_) >= clf.max_iter:
                        raise RuntimeError(f"Convergence limit reached: {name}, fold {fold}")
                    assert np.array_equal(clf.classes_, classes)
                    oof[va] = clf.predict(Xva)
                    prob[va] = clf.predict_proba(Xva)
                    rows.append({"scaling": scaling, "text_mode": text_mode, "modalities": name,
                                 "n_modalities": len(combo), "fold": fold,
                                 "macro_f1": f1_score(y[va], oof[va], labels=classes, average="macro", zero_division=0),
                                 "accuracy": accuracy_score(y[va], oof[va]),
                                 "balanced_accuracy": balanced_accuracy_score(y[va], oof[va])})
                assert (oof >= 0).all()
                fold_results.extend(rows)
                results.append({"scaling": scaling, "text_mode": text_mode, "modalities": name,
                                "n_modalities": len(combo), "n_features": sum(source[m].shape[1] for m in combo),
                                "mean_macro_f1": np.mean([r["macro_f1"] for r in rows]),
                                "std_macro_f1": np.std([r["macro_f1"] for r in rows], ddof=1),
                                "mean_accuracy": np.mean([r["accuracy"] for r in rows]),
                                "pooled_macro_f1": f1_score(y, oof, labels=classes, average="macro", zero_division=0),
                                "pooled_accuracy": accuracy_score(y, oof),
                                "pooled_balanced_accuracy": balanced_accuracy_score(y, oof)})
                for i in range(len(y)):
                    predictions.append({"scaling": scaling, "text_mode": text_mode, "modalities": name,
                                        "clip_id": ids[i], "participant": groups[i], "fold": assignment[i],
                                        "true_label": y[i], "predicted_label": oof[i],
                                        **{f"p_{c}": prob[i, j] for j, c in enumerate(classes)}})
    scores = pd.DataFrame(results).sort_values(["scaling", "text_mode", "n_modalities", "mean_macro_f1"], ascending=[True, True, True, False])
    scores.to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(fold_results).to_csv(out / "fold_metrics.csv", index=False)
    pred = pd.DataFrame(predictions)
    pred.to_csv(out / "oof_predictions.csv", index=False)
    primary = scores.query("scaling == 'standard' and text_mode == 'no_title'")
    best = primary.query("n_modalities == 3").iloc[0]
    best_sensor = primary.query("n_modalities == 3").loc[lambda df: ~df.modalities.str.contains("text")].iloc[0]
    for label, row in [("best_triplet", best), ("best_sensor_triplet", best_sensor)]:
        p = pred.query("scaling == 'standard' and text_mode == 'no_title'").loc[lambda df: df.modalities == row.modalities]
        cm = pd.DataFrame(confusion_matrix(p.true_label, p.predicted_label, labels=classes), index=labels, columns=labels)
        cm.to_csv(out / f"{label}_oof_confusion.csv", index_label="true_action")
    config = {"primary_scaling": "standard", "primary_text": "no_title", "C": 1.0,
              "solver": "lbfgs", "regularization": "L2", "class_weight": "balanced",
              "block_balanced_reference": 57, "seed": 4256, "num_samples": len(y),
              "participant_folds": FOLDS, "feature_dims": {m: blocks[m].shape[1] for m in MODALITIES},
              "selection_metric": "unweighted mean of 5 fold macro F1; std sample ddof=1",
              "test_data_used": False}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(primary[["modalities", "mean_macro_f1", "std_macro_f1", "pooled_accuracy"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved CV results to {out}. No test data used.")


if __name__ == "__main__":
    main()
