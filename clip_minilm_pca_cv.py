"""Nested participant-grouped CV: CLIP visual similarities + MiniLM PCA.

Place beside clip_prototype_cv.py. Run:
  python clip_minilm_pca_cv.py --root ".\\4256_dataset_split"

Fits no neural network and accesses no held-out test data.
"""
import argparse
import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from clip_prototype_cv import FOLDS, CLASSES, load_embeddings, prototypes, make_features

C_GRID = (0.05, 0.1, 0.25)
MODELS = {"text_pca16": 16, "clip_visual32": 32, "hybrid48": 48}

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


def load_minilm(path, ids):
    x = aligned_arrays(path, ids, ["text_without_title"])["text_without_title"].astype(float)
    assert x.shape == (208, 384) and np.isfinite(x).all()
    return x


def prepare(tr, va, y, groups, ego, exo, clip_text, minilm):
    """Everything learned here depends on tr only, including the prototypes."""
    assert not set(groups[tr]) & set(groups[va])
    assert set(y[tr]) == set(CLASSES)
    # Cross-fit training visual features, excluding each training participant.
    vtr = np.empty((len(tr), 32))
    for person in np.unique(groups[tr]):
        held = groups[tr] == person
        C = prototypes(clip_text, y, tr[~held])
        vtr[held] = make_features(tr[held], C, ego, exo, clip_text)[:, :32]
    C = prototypes(clip_text, y, tr)
    vva = make_features(va, C, ego, exo, clip_text)[:, :32]

    # PCA on raw fixed MiniLM embeddings, then standardize the score columns.
    pca = PCA(n_components=16, svd_solver="full")
    ttr = pca.fit_transform(minilm[tr])
    tva = pca.transform(minilm[va])
    vs, ts = StandardScaler(), StandardScaler()
    vtr, vva = vs.fit_transform(vtr), vs.transform(vva)
    ttr, tva = ts.fit_transform(ttr), ts.transform(tva)
    return {
        "text_pca16": (ttr, tva),
        "clip_visual32": (vtr, vva),
        "hybrid48": (np.c_[vtr, ttr], np.c_[vva, tva]),
    }, float(pca.explained_variance_ratio_.sum())


def fit(x, y, C):
    clf = LogisticRegression(C=C, solver="lbfgs", class_weight="balanced",
                             max_iter=3000, random_state=4256)
    clf.fit(x, y)
    assert max(clf.n_iter_) < clf.max_iter and np.array_equal(clf.classes_, CLASSES)
    return clf


def macro(y, pred):
    return f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)


def run_cv(manifest, ego, exo, clip_text, minilm, out):
    if out.exists():
        raise FileExistsError(f"Output exists: {out}")
    y = manifest.label.to_numpy(dtype=int)
    groups = manifest.participant.to_numpy(dtype=str)
    ids = manifest.clip_id.to_numpy(dtype=str)
    names = manifest[["label","action"]].drop_duplicates().sort_values("label").action.tolist()
    assert set(groups) == {p for pair in FOLDS for p in pair}
    oof = {model: np.full(len(y), -1) for model in MODELS}
    selection, folds, predictions = [], [], []

    # Limit BLAS threads to make repeated small PCA/LR fits fast and reproducible.
    with threadpool_limits(limits=1):
        for fold, people in enumerate(FOLDS, 1):
            va = np.flatnonzero(np.isin(groups, people))
            tr = np.flatnonzero(~np.isin(groups, people))
            assert set(y[va]) == set(CLASSES)

            # Nested leave-one-participant-out within the outer training subset.
            # Aggregate inner OOF predictions, rather than averaging scores of
            # individual participants who may not perform all eight actions.
            inner_preds = {m: {C: np.full(len(tr), -1) for C in C_GRID} for m in MODELS}
            for person in np.unique(groups[tr]):
                held = groups[tr] == person
                itr, iva = tr[~held], tr[held]
                data, _ = prepare(itr, iva, y, groups, ego, exo, clip_text, minilm)
                for model, (a, b) in data.items():
                    for C in C_GRID:
                        inner_preds[model][C][held] = fit(a, y[itr], C).predict(b)
            selected = {}
            for model in MODELS:
                scores = {}
                for C in C_GRID:
                    assert (inner_preds[model][C] >= 0).all()
                    scores[C] = macro(y[tr], inner_preds[model][C])
                    selection.append(dict(fold=fold, model=model, C=C, inner_pooled_macro_f1=scores[C]))
                # Prefer stronger regularization on exact ties.
                selected[model] = max(C_GRID, key=lambda C: (scores[C], -C))

            data, pca_var = prepare(tr, va, y, groups, ego, exo, clip_text, minilm)
            for model, (a, b) in data.items():
                C = selected[model]
                clf = fit(a, y[tr], C)
                p, pred = clf.predict_proba(b), clf.predict(b)
                oof[model][va] = pred
                f1, acc = macro(y[va], pred), accuracy_score(y[va], pred)
                folds.append(dict(model=model, fold=fold, selected_C=C,
                                  train_clips=len(tr), validation_clips=len(va), macro_f1=f1,
                                  accuracy=acc, train_accuracy=accuracy_score(y[tr],clf.predict(a)),
                                  train_log_loss=log_loss(y[tr],clf.predict_proba(a),labels=CLASSES),
                                  val_log_loss=log_loss(y[va],p,labels=CLASSES),
                                  pca_variance_explained=pca_var))
                for j, i in enumerate(va):
                    predictions.append(dict(model=model, fold=fold, clip_id=ids[i],
                                            participant=groups[i], true_label=y[i], predicted_label=pred[j],
                                            **{f"p_{k}":p[j,k] for k in CLASSES}))
                print(f"Fold {fold} {model}: C={C}, F1={f1:.4f}, accuracy={acc:.4f}", flush=True)

    out.mkdir(parents=True)
    rows = pd.DataFrame(folds)
    summary = []
    for model, d in MODELS.items():
        assert (oof[model] >= 0).all()
        f = rows[rows.model == model]
        pred = oof[model]
        summary.append(dict(model=model, n_features=d, classifier_parameters=8*(d+1),
                            mean_macro_f1=f.macro_f1.mean(),std_macro_f1=f.macro_f1.std(ddof=1),
                            pooled_macro_f1=macro(y,pred),pooled_accuracy=accuracy_score(y,pred),
                            mean_train_accuracy=f.train_accuracy.mean(),mean_val_accuracy=f.accuracy.mean(),
                            mean_train_log_loss=f.train_log_loss.mean(),mean_val_log_loss=f.val_log_loss.mean(),
                            mean_pca_variance_explained=f.pca_variance_explained.mean()))
        cm = confusion_matrix(y,pred,labels=CLASSES)
        pd.DataFrame(cm,index=names,columns=names).to_csv(out/f"{model}_oof_confusion.csv")
    summary = pd.DataFrame(summary).sort_values("mean_macro_f1",ascending=False)
    summary.to_csv(out/"cv_summary.csv",index=False)
    rows.to_csv(out/"fold_metrics.csv",index=False)
    pd.DataFrame(selection).to_csv(out/"inner_C_selection.csv",index=False)
    pd.DataFrame(predictions).to_csv(out/"oof_predictions.csv",index=False)
    (out/"config.json").write_text(json.dumps(dict(
        folds=FOLDS, C_grid=C_GRID, C_selection="nested participant-LOO pooled Macro F1",
        text="MiniLM text_without_title", pca_components=16, pca_input="raw fixed embeddings",
        visual="CLIP class similarities, mean and half-difference in both views",
        visual_train_prototypes="cross-fitted excluding participant",
        scaler_fit_scope="training only", solver="lbfgs", class_weight="balanced",
        test_used=False),indent=2),encoding="utf-8")
    print("\n"+summary.to_string(index=False))
    print(f"Saved {out}. Test data not accessed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    m, ego, exo, clip_text, _ = load_embeddings(args.root/"clip_outputs"/"train")
    minilm = load_minilm(args.root/"stage1_outputs"/"train"/"text_features.npz",
                         m.clip_id.to_numpy(dtype=str))
    run_cv(m, ego, exo, clip_text, minilm,
           args.output or args.root/"clip_minilm_pca_cv_outputs")


if __name__ == "__main__":
    main()
