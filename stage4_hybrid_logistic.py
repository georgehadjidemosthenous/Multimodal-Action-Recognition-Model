"""Exploratory linear-head ablation of the already-trained full-data F2 model.

H1: clean frozen 96-d embeddings + original sklearn multinomial logistic regression.
H2: same embeddings + 20 fixed inverted-dropout copies per clip (p=0.35).
Both fit the same training-only scaler; augmented copies share one clip's weight.
No neural training, test-time augmentation, or test-driven selection.
Place beside fusion_model_final.py, fusion_data.py, mocap_neural.py,
stage3_mocap_cv.py and stage4_logistic_regression.py.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from stage4_logistic_regression import evaluate

SEED = 4256
DROPOUT = .35
COPIES = 20
CLASSES = np.arange(8)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_manifest(src, split, n, people):
    m = pd.read_csv(src / "manifest.csv")
    require(len(m) == n and m.clip_id.is_unique and set(m.split) == {split}
            and m.participant.nunique() == people
            and not m[["clip_id", "participant", "label", "action"]].isna().any().any(),
            f"Invalid {split} manifest")
    return m


def class_map(m):
    mapping = m[["label", "action"]].drop_duplicates().sort_values("label").reset_index(drop=True)
    require(mapping.label.tolist() == list(CLASSES) and mapping.action.nunique() == 8,
            "Invalid class mapping")
    return mapping


def saved_scale(path, name, dim):
    with np.load(path, allow_pickle=False) as z:
        mean = np.asarray(z[name + "_mean"], dtype=np.float64)
        scale = np.asarray(z[name + "_scale"], dtype=np.float64)
    require(mean.shape == scale.shape == (dim,) and np.isfinite(mean).all()
            and np.isfinite(scale).all() and (scale > 0).all(), f"Invalid scaler {name}")
    return mean, scale


def load_models(full, device):
    import torch
    from mocap_neural import MocapNet
    from fusion_model_final import F2FusionNet

    md, fd = full / "m3", full / "fusion"
    mm = json.loads((md / "metadata.json").read_text(encoding="utf-8"))
    fm = json.loads((fd / "metadata.json").read_text(encoding="utf-8"))
    for meta in (mm, fm):
        require(meta.get("n_train_clips") == 208 and meta.get("test_used") is False
                and meta.get("reload_verified") is True, "Not verified full-training checkpoints")
    require(mm.get("model") == "M3" and mm.get("epochs") == 50 and mm.get("embedding_dim") == 32,
            "Expected original M3-50")
    require(fm.get("model") == "F2FusionNet" and fm.get("epochs") == 30
            and fm.get("modalities") == ["exo", "mocap", "text"]
            and fm.get("input_dimension") == 96 and fm.get("branch_dimension") == 32,
            "Expected original full-training F2-30")
    mp, fp = md / "mocap_checkpoint.pt", fd / "fusion_checkpoint.pt"
    require(digest(mp) == mm["checkpoint_sha256"] and digest(fp) == fm["checkpoint_sha256"],
            "Checkpoint SHA256 mismatch")
    m3, f2 = MocapNet("M3").to(device), F2FusionNet().to(device)
    for model, path, size in [(m3, mp, 10248), (f2, fp, 35464)]:
        require(sum(p.numel() for p in model.parameters()) == size, "Unexpected architecture")
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        model.requires_grad_(False)
        model.eval()
    scales = {
        "global": saved_scale(md / "mocap_scalers.npz", "global", 7),
        "duration": saved_scale(md / "mocap_scalers.npz", "duration", 1),
        "exo": saved_scale(fd / "scalers.npz", "exo", 512),
        "text": saved_scale(fd / "scalers.npz", "text", 384),
    }
    return m3, f2, scales, mm, fm


def scaled(x, pair):
    a = ((np.asarray(x) - pair[0]) / pair[1]).astype(np.float32)
    require(np.isfinite(a).all(), "Nonfinite scaled features")
    return a


def extract(src, manifest, m3, f2, scales, device, batch_size):
    import torch
    from torch.utils.data import DataLoader
    from stage3_mocap_cv import read_clip, representation
    from mocap_neural import collate as mocap_collate
    from fusion_model_final import collate as fusion_collate
    from fusion_data import aligned_arrays

    ids = manifest.clip_id.to_numpy(dtype=str)
    text = aligned_arrays(src / "text_features.npz", ids,
                          ["text_without_title"])["text_without_title"].astype(np.float32)
    require(text.shape == (len(ids), 384), "Unexpected MiniLM shape")
    text = scaled(text, scales["text"])
    require(float(np.max(np.abs(text))) <= 1e6, "Scaled text exceeds original inference safety limit")
    mocap_items, exo = [], []
    for row in manifest.itertuples(index=False):
        seq = src / "sequences" / f"{row.clip_id}.npz"
        clip = representation(*read_clip(seq, int(row.num_frames)))
        mocap_items.append(dict(points=clip["points"],
                                global_features=scaled(clip["global_features"], scales["global"]),
                                duration=float(scaled([float(clip["duration"])], scales["duration"])[0]),
                                label=0))
        with np.load(src / "visual_frames" / f"{row.clip_id}.npz", allow_pickle=False) as z:
            v = np.asarray(z["exo"], dtype=np.float32)
            frames = z["frame_ids"]
        with np.load(seq, allow_pickle=False) as z:
            require(np.array_equal(frames, z["frame_ids"]), f"Frame mismatch: {row.clip_id}")
        require(v.shape == (int(row.num_frames), 512) and len(v) > 0, "Invalid Exo shape")
        exo.append(scaled(v, scales["exo"]))
    loader = DataLoader(mocap_items, batch_size=batch_size, shuffle=False,
                        collate_fn=mocap_collate, num_workers=0)
    with torch.inference_mode():
        m = np.concatenate([m3.encode(*[v.to(device) for v in batch[:5]]).cpu().numpy()
                            for batch in loader])
    require(m.shape == (len(ids), 32) and np.isfinite(m).all(), "Invalid M3 embeddings")
    items = [dict(exo=x, mocap=h, text=t, label=0) for x, h, t in zip(exo, m, text)]
    loader = DataLoader(items, batch_size=batch_size, shuffle=False,
                        collate_fn=fusion_collate, num_workers=0)
    output, probs = [], []
    with torch.inference_mode():
        for batch in loader:
            x, mask, h, s = [v.to(device) for v in batch[:4]]
            # Exact original branch outputs, with original dropout disabled.
            z = torch.cat([f2.exo(x, mask), f2.mocap(h), f2.text(s)], dim=1)
            logits = f2.head(z)
            torch.testing.assert_close(logits, f2(x, mask, h, s))
            output.append(z.cpu().numpy())
            probs.append(logits.softmax(dim=1).cpu().numpy())
    z, p = np.concatenate(output), np.concatenate(probs)
    require(z.shape == (len(ids), 96) and np.isfinite(z).all(), "Invalid fused embedding")
    require(p.shape == (len(ids), 8) and np.isfinite(p).all(), "Invalid F2 probabilities")
    return z, m, p


def augmented(z, y, copies=COPIES, dropout=DROPOUT):
    """Fixed Monte Carlo dropout masks, independent across channels and branches."""
    rng = np.random.default_rng(SEED)
    blocks = z.astype(np.float64).reshape(-1, 3, 32)
    views = [blocks]
    for _ in range(copies):
        mask = rng.random(blocks.shape) >= dropout
        views.append(blocks * mask / (1.0 - dropout))
    # Each original clip has total weight 1, so C retains its original meaning.
    return (np.concatenate(views).reshape(-1, 96), np.tile(y, copies + 1),
            np.full(len(y) * (copies + 1), 1.0 / (copies + 1)))


def fit_heads(z, y):
    require(z.shape == (len(y), 96) and np.isfinite(z).all(), "Invalid training data")
    scaler = StandardScaler().fit(z.astype(float))
    heads = {}
    for name in ("H1", "H2"):
        if name == "H1":
            x, yy, w = z.astype(float), y, np.ones(len(y))
        else:
            x, yy, w = augmented(z, y)
        clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                                 max_iter=3000, random_state=SEED)
        with threadpool_limits(limits=1):
            clf.fit(scaler.transform(x), yy, sample_weight=w)
        require(np.max(clf.n_iter_) < clf.max_iter, "Convergence limit reached")
        require(np.array_equal(clf.classes_, CLASSES) and clf.coef_.shape == (8, 96),
                "Unexpected logistic regression dimensions")
        heads[name] = clf
        print(f"{name}: trained on {len(x)} rows, effective clip weight {w.sum():.0f}, "
              f"iterations {clf.n_iter_.tolist()}, 776 classifier coefficients/biases", flush=True)
    return scaler, heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    import torch
    from fusion_data import aligned_arrays
    root = args.root.resolve()
    out = args.output or root / "stage4_hybrid_logistic_outputs"
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new --output")
    require(args.batch_size > 0, "Invalid batch size")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    require(device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    full = root / "stage4_full_train"
    train_src = root / "stage1_outputs" / "train"
    train = load_manifest(train_src, "train", 208, 10)
    mapping = class_map(train)
    y = train.label.to_numpy(dtype=int)
    m3, f2, scales, mm, fm = load_models(full, device)
    ztr, mtr, ptr = extract(train_src, train, m3, f2, scales, device, args.batch_size)
    saved = aligned_arrays(full / "m3" / "train_embeddings.npz",
                            train.clip_id.to_numpy(dtype=str), ["embeddings", "labels", "participants"])
    require(np.array_equal(saved["labels"], y)
            and np.array_equal(saved["participants"], train.participant.to_numpy(dtype=str)),
            "Training M3 cache metadata mismatch")
    np.testing.assert_allclose(mtr, saved["embeddings"], atol=2e-4, rtol=2e-4,
                               err_msg="M3 checkpoint replay failed")
    require((ptr.argmax(1) == y).mean() == fm["train_accuracy_eval_mode"],
            "Original F2 training accuracy did not replay")
    print("Frozen M3 cache and F2 training accuracy replay passed.", flush=True)
    scaler, heads = fit_heads(ztr, y)
    # All fitting is finished before the test feature files are opened.
    test_src = root / "stage1_outputs" / "test"
    test = load_manifest(test_src, "test", 89, 6)
    require(mapping.equals(class_map(test)), "Test class mapping mismatch")
    require(not (set(train.clip_id) & set(test.clip_id))
            and not (set(train.participant.str.casefold()) & set(test.participant.str.casefold())),
            "Train/test overlap")
    zte, mte, pte = extract(test_src, test, m3, f2, scales, device, args.batch_size)
    old_probs = root / "stage4_test_outputs" / "test_probabilities.npz"
    if old_probs.exists():
        ref = aligned_arrays(old_probs, test.clip_id.to_numpy(dtype=str), ["probabilities"])["probabilities"]
        np.testing.assert_allclose(pte, ref, atol=2e-4, rtol=2e-4, err_msg="Original F2 test replay failed")
        print("Original F2 test probability replay passed.", flush=True)
    else:
        print("Original F2 probability file missing; skipped optional test replay.")
    out.mkdir(parents=True)
    for split, m, z in [("train", train, ztr), ("test", test, zte)]:
        np.savez_compressed(out / f"{split}_embeddings.npz", clip_ids=m.clip_id.to_numpy(dtype=str),
                            embeddings=z, exo=z[:, :32], mocap=z[:, 32:64], text=z[:, 64:])
    np.savez_compressed(out / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_)
    Xtr, Xte = scaler.transform(ztr.astype(float)), scaler.transform(zte.astype(float))
    metrics = []
    for name, clf in heads.items():
        d = out / name
        d.mkdir()
        np.savez_compressed(d / "parameters.npz", coefficients=clf.coef_, intercept=clf.intercept_,
                            classes=clf.classes_, class_names=mapping.action.to_numpy(dtype=str))
        for split, X, m in [("train", Xtr, train), ("test", Xte, test)]:
            result = evaluate(clf, X, m.label.to_numpy(dtype=int), m, mapping, d / split)
            metrics.append(dict(model=name, split=split, **result))
    comparison = pd.DataFrame(metrics)
    comparison.to_csv(out / "comparison.csv", index=False)
    config = dict(experiment="post-hoc exploratory head replacement", seed=SEED, C=1.0,
                  solver="lbfgs", class_weight="balanced", regularization="L2", max_iter=3000,
                  train_clips=208, test_clips=89, input_dim=96, classifier_parameters=776,
                  H1_dropout=0.0, H2_dropout=DROPOUT, H2_masked_copies=COPIES,
                  H2_clean_copies=1, H2_sample_weight=1/(COPIES+1), fit_scaler_on="clean train only",
                  dropout_at_inference=False, neural_weights_frozen=True, test_used_for_fit=False,
                  m3_checkpoint_sha256=mm["checkpoint_sha256"], f2_checkpoint_sha256=fm["checkpoint_sha256"])
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\n" + comparison[["model", "split", "accuracy", "macro_f1", "log_loss"]].to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
