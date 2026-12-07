"""Evaluate the frozen full-training M3 + F2 model on the held-out test split.

Uses only training-fitted scalers and checkpoints from <root>/stage4_full_train.
No fitting, gradient calculation, optimizer step, or model selection occurs here.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

N_CLASSES = 8
EXPECTED_TEST_CLIPS = 89
EXPECTED_TRAIN_CLIPS = 208


def sha256_file(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scaler_arrays(path, prefix, expected_dim):
    with np.load(path, allow_pickle=False) as z:
        mean = np.asarray(z[f"{prefix}_mean"], dtype=np.float64)
        scale = np.asarray(z[f"{prefix}_scale"], dtype=np.float64)
    if mean.shape != (expected_dim,) or scale.shape != (expected_dim,):
        raise ValueError(f"Unexpected {prefix} scaler shape in {path}: {mean.shape}, {scale.shape}")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"Invalid {prefix} scaler values in {path}")
    return mean, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    root = args.root.resolve()
    test_src = root / "stage1_outputs" / "test"
    train_src = root / "stage1_outputs" / "train"
    full_dir = root / "stage4_full_train"
    m3_dir = full_dir / "m3"
    fusion_dir = full_dir / "fusion"
    output = (args.output or root / "stage4_test_outputs").resolve()

    required = [
        test_src / "manifest.csv",
        test_src / "text_features.npz",
        test_src / "visual_frames",
        test_src / "sequences",
        train_src / "manifest.csv",
        m3_dir / "mocap_checkpoint.pt",
        m3_dir / "mocap_scalers.npz",
        m3_dir / "metadata.json",
        fusion_dir / "fusion_checkpoint.pt",
        fusion_dir / "scalers.npz",
        fusion_dir / "metadata.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inference inputs:\n  " + "\n  ".join(missing))
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}. Choose a new --output.")

    # Load training metadata and verify provenance before opening test labels.
    m3_meta = json.loads((m3_dir / "metadata.json").read_text(encoding="utf-8"))
    f2_meta = json.loads((fusion_dir / "metadata.json").read_text(encoding="utf-8"))
    if not (
        m3_meta.get("model") == "M3"
        and m3_meta.get("epochs") == 50
        and m3_meta.get("n_train_clips") == EXPECTED_TRAIN_CLIPS
        and m3_meta.get("embedding_dim") == 32
        and m3_meta.get("reload_verified") is True
        and m3_meta.get("test_used") is False
    ):
        raise ValueError("M3 metadata does not describe the expected full-training M3 checkpoint.")
    if not (
        f2_meta.get("model") == "F2FusionNet"
        and f2_meta.get("modalities") == ["exo", "mocap", "text"]
        and f2_meta.get("n_train_clips") == EXPECTED_TRAIN_CLIPS
        and f2_meta.get("input_dimension") == 96
        and f2_meta.get("branch_dimension") == 32
        and f2_meta.get("trainable_parameters") == 35464
        and f2_meta.get("reload_verified") is True
        and f2_meta.get("test_used") is False
    ):
        raise ValueError("Fusion metadata does not describe the expected full-training F2 checkpoint.")

    m3_ckpt = m3_dir / "mocap_checkpoint.pt"
    f2_ckpt = fusion_dir / "fusion_checkpoint.pt"
    m3_hash = sha256_file(m3_ckpt)
    f2_hash = sha256_file(f2_ckpt)
    if m3_hash != m3_meta.get("checkpoint_sha256"):
        raise ValueError("M3 checkpoint SHA-256 does not match its training metadata.")
    if f2_hash != f2_meta.get("checkpoint_sha256"):
        raise ValueError("F2 checkpoint SHA-256 does not match its training metadata.")

    # Training class order is authoritative; test labels are not used until after prediction.
    train_manifest = pd.read_csv(train_src / "manifest.csv")
    class_map = (
        train_manifest[["label", "action"]]
        .drop_duplicates()
        .sort_values("label")
    )
    if len(class_map) != N_CLASSES or class_map.label.tolist() != list(range(N_CLASSES)):
        raise ValueError("Could not recover the eight-class mapping from the training manifest.")
    class_names = class_map.action.astype(str).tolist()

    # Load test IDs and frame counts only. Do not read test labels until predictions exist.
    test_manifest = pd.read_csv(test_src / "manifest.csv")
    if "split" not in test_manifest or set(test_manifest.split.astype(str)) != {"test"}:
        raise ValueError("Expected a manifest containing only the test split.")
    if not test_manifest.clip_id.is_unique:
        raise ValueError("Duplicate test clip IDs in manifest.")
    if len(test_manifest) != EXPECTED_TEST_CLIPS:
        raise ValueError(f"Expected {EXPECTED_TEST_CLIPS} test clips, found {len(test_manifest)}.")
    ids = test_manifest.clip_id.astype(str).to_numpy()

    # Import the exact transformations and network classes used in training.
    from stage3_mocap_cv import read_clip, representation
    from mocap_neural import MocapNet, collate as mocap_collate
    from fusion_data import aligned_arrays
    from fusion_model_final import F2FusionNet, collate as fusion_collate
    from torch.utils.data import DataLoader
    import torch

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    # ----- M3: load training-fitted scalers and frozen checkpoint -----
    with np.load(m3_dir / "mocap_scalers.npz", allow_pickle=False) as z:
        g_mean = np.asarray(z["global_mean"], dtype=np.float64)
        g_scale = np.asarray(z["global_scale"], dtype=np.float64)
        d_mean = np.asarray(z["duration_mean"], dtype=np.float64)
        d_scale = np.asarray(z["duration_scale"], dtype=np.float64)
    if g_mean.shape != (7,) or g_scale.shape != (7,) or d_mean.shape != (1,) or d_scale.shape != (1,):
        raise ValueError("Unexpected saved M3 scaler dimensions.")
    if not all(np.isfinite(a).all() for a in (g_mean, g_scale, d_mean, d_scale)):
        raise ValueError("Non-finite values in saved M3 scalers.")
    if (g_scale <= 0).any() or (d_scale <= 0).any():
        raise ValueError("Invalid saved M3 scaler scales.")

    mocap_items = []
    for row in test_manifest.itertuples(index=False):
        seq_path = test_src / "sequences" / f"{row.clip_id}.npz"
        if not seq_path.is_file():
            raise FileNotFoundError(f"Missing test Mocap sequence: {seq_path}")
        clip = representation(*read_clip(seq_path, int(row.num_frames)))
        mocap_items.append({
            "points": clip["points"],
            "global_features": ((clip["global_features"] - g_mean) / g_scale).astype(np.float32),
            "duration": float((float(clip["duration"]) - d_mean[0]) / d_scale[0]),
            "label": 0,  # dummy only; labels are not passed to encode()
        })

    m3_model = MocapNet("M3").to(device)
    m3_nparams = sum(p.numel() for p in m3_model.parameters() if p.requires_grad)
    if m3_nparams != 10248:
        raise RuntimeError(f"Unexpected M3 parameter count: {m3_nparams}")
    m3_model.load_state_dict(torch.load(m3_ckpt, map_location=device, weights_only=True))
    m3_model.eval()
    m3_loader = DataLoader(
        mocap_items, batch_size=args.batch_size, shuffle=False,
        collate_fn=mocap_collate, num_workers=0,
    )
    m3_embeddings = []
    with torch.no_grad():
        for batch in m3_loader:
            inputs = [v.to(device) for v in batch[:5]]
            m3_embeddings.append(m3_model.encode(*inputs).cpu().numpy())
    m3_embeddings = np.concatenate(m3_embeddings, axis=0).astype(np.float32)
    if m3_embeddings.shape != (len(ids), 32) or not np.isfinite(m3_embeddings).all():
        raise RuntimeError(f"Invalid test M3 embeddings: {m3_embeddings.shape}")
    print(f"M3: generated frozen embeddings for {len(ids)} test clips.", flush=True)

    # ----- Exo/Text: align by clip ID and apply the training-fitted scalers -----
    text_features = aligned_arrays(
        test_src / "text_features.npz", ids, ["text_without_title"]
    )["text_without_title"].astype(np.float32)
    if text_features.shape != (len(ids), 384) or not np.isfinite(text_features).all():
        raise ValueError("Unexpected test MiniLM text_without_title embeddings.")

    exo_sequences = []
    for row in test_manifest.itertuples(index=False):
        frame_path = test_src / "visual_frames" / f"{row.clip_id}.npz"
        sequence_path = test_src / "sequences" / f"{row.clip_id}.npz"
        if not frame_path.is_file():
            raise FileNotFoundError(f"Missing test Exo frame embeddings: {frame_path}")
        with np.load(frame_path, allow_pickle=False) as z:
            exo = np.asarray(z["exo"], dtype=np.float32)
            frame_ids = np.asarray(z["frame_ids"])
        with np.load(sequence_path, allow_pickle=False) as z:
            mocap_frame_ids = np.asarray(z["frame_ids"])
        if not np.array_equal(frame_ids, mocap_frame_ids):
            raise ValueError(f"Exo/Mocap frame ID mismatch for test clip {row.clip_id}.")
        if exo.shape != (int(row.num_frames), 512) or len(exo) < 1 or not np.isfinite(exo).all():
            raise ValueError(f"Invalid Exo embeddings for test clip {row.clip_id}: {exo.shape}")
        exo_sequences.append(exo)

    exo_mean, exo_scale = load_scaler_arrays(fusion_dir / "scalers.npz", "exo", 512)
    text_mean, text_scale = load_scaler_arrays(fusion_dir / "scalers.npz", "text", 384)
    scaled_exo = [((seq - exo_mean) / exo_scale).astype(np.float32) for seq in exo_sequences]
    scaled_text = ((text_features - text_mean) / text_scale).astype(np.float32)
    if not np.isfinite(scaled_text).all():
        raise RuntimeError("Non-finite scaled test text features; check MiniLM outputs and saved scaler.")
    # The fitted MiniLM scaler contains one near-constant channel. Do not silently
    # clip it: stop if test distribution drift makes standardization numerically explosive.
    max_abs_text = float(np.max(np.abs(scaled_text)))
    if max_abs_text > 1e6:
        raise RuntimeError(
            f"Scaled test text features are unexpectedly large (max |z|={max_abs_text:.3g}). "
            "A near-constant MiniLM channel may have shifted. Do not change the scaler or "
            "clip features post hoc; inspect the train/test raw embedding values first."
        )
    tiny_text_channels = np.flatnonzero(text_scale < 1e-12).tolist()
    if tiny_text_channels:
        print(
            f"Warning: saved training scaler has {len(tiny_text_channels)} near-constant "
            f"MiniLM channel(s), indices={tiny_text_channels}; max scaled |text|={max_abs_text:.3g}.",
            flush=True,
        )

    fusion_items = [
        {"exo": scaled_exo[i], "mocap": m3_embeddings[i], "text": scaled_text[i], "label": 0}
        for i in range(len(ids))
    ]
    fusion_loader = DataLoader(
        fusion_items, batch_size=args.batch_size, shuffle=False,
        collate_fn=fusion_collate, num_workers=0,
    )

    # ----- F2: frozen inference only -----
    f2_model = F2FusionNet().to(device)
    f2_nparams = sum(p.numel() for p in f2_model.parameters() if p.requires_grad)
    if f2_nparams != 35464:
        raise RuntimeError(f"Unexpected F2 parameter count: {f2_nparams}")
    f2_model.load_state_dict(torch.load(f2_ckpt, map_location=device, weights_only=True))
    f2_model.eval()
    logits_parts = []
    with torch.no_grad():
        for batch in fusion_loader:
            exo, mask, mocap, text, _dummy = [v.to(device) for v in batch]
            logits_parts.append(f2_model(exo, mask, mocap, text).cpu().numpy())
    logits = np.concatenate(logits_parts, axis=0)
    if logits.shape != (len(ids), N_CLASSES) or not np.isfinite(logits).all():
        raise RuntimeError(f"Invalid F2 logits: {logits.shape}")
    logits = logits.astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    print(f"F2: generated frozen predictions for {len(ids)} test clips.", flush=True)

    # Save representations and raw probabilities before reading labels for scoring.
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "test_m3_embeddings.npz", clip_ids=ids, embeddings=m3_embeddings)
    np.savez_compressed(output / "test_probabilities.npz", clip_ids=ids, probabilities=probabilities)

    # Labels are accessed only now, after all predictions have been generated.
    if "label" not in test_manifest.columns:
        raise ValueError("Test manifest has no label column; cannot calculate classification metrics.")
    y_true = test_manifest.label.to_numpy(dtype=int)
    if not set(np.unique(y_true)).issubset(set(range(N_CLASSES))):
        raise ValueError("Test labels must be integers 0-7.")
    if "action" in test_manifest.columns:
        expected_actions = [class_names[i] for i in y_true]
        observed_actions = test_manifest.action.astype(str).tolist()
        if observed_actions != expected_actions:
            raise ValueError("Test manifest action names do not match the training class mapping.")

    labels = np.arange(N_CLASSES)
    accuracy = float(accuracy_score(y_true, predicted))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, predicted, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, predicted, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, predicted, labels=labels)
    row_totals = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals != 0)
    report = classification_report(
        y_true, predicted, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )

    summary = {
        "model": "Full-training M3 + F2 (Exo + Mocap + Text)",
        "n_test_clips": int(len(ids)),
        "n_test_participants": int(test_manifest.participant.nunique()) if "participant" in test_manifest else None,
        "accuracy": accuracy,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(p_weighted),
        "weighted_recall": float(r_weighted),
        "weighted_f1": float(f1_weighted),
        "m3_checkpoint_sha256": m3_hash,
        "f2_checkpoint_sha256": f2_hash,
        "m3_scalers_fit_on": "all 208 training clips only",
        "f2_scalers_fit_on": "all 208 training clips only",
        "inference_mode": "eval() + torch.no_grad(); no weight updates",
    }
    (output / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(report).T.to_csv(output / "classification_report.csv", index_label="class")
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        output / "confusion_matrix_counts.csv", index_label="true_action"
    )
    pd.DataFrame(cm_norm, index=class_names, columns=class_names).to_csv(
        output / "confusion_matrix_normalized.csv", index_label="true_action"
    )

    pred_frame = pd.DataFrame({
        "clip_id": ids,
        "participant": test_manifest.participant.astype(str) if "participant" in test_manifest else "",
        "true_label": y_true,
        "true_action": [class_names[i] for i in y_true],
        "predicted_label": predicted,
        "predicted_action": [class_names[i] for i in predicted],
        "confidence": confidence,
    })
    for i, name in enumerate(class_names):
        safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
        pred_frame[f"prob_{i}_{safe}"] = probabilities[:, i]
    pred_frame.to_csv(output / "test_predictions.csv", index=False)

    # Human-readable report.
    lines = [
        "FINAL HELD-OUT TEST RESULTS — FROZEN FULL-TRAIN M3 + F2",
        f"Test clips: {len(ids)}",
        f"Test participants: {summary['n_test_participants']}",
        f"Overall accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)",
        f"Macro precision: {p_macro:.4f}",
        f"Macro recall: {r_macro:.4f}",
        f"Macro F1-score: {f1_macro:.4f}",
        f"Weighted precision: {p_weighted:.4f}",
        f"Weighted recall: {r_weighted:.4f}",
        f"Weighted F1-score: {f1_weighted:.4f}",
        "",
        classification_report(y_true, predicted, labels=labels, target_names=class_names, zero_division=0),
        "Confusion matrix (rows=true, columns=predicted):",
        np.array2string(cm),
    ]
    (output / "test_report.txt").write_text("\n".join(lines), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(N_CLASSES), yticks=np.arange(N_CLASSES),
            xticklabels=class_names, yticklabels=class_names,
            ylabel="True action", xlabel="Predicted action",
            title="Normalized confusion matrix — held-out test set",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        threshold = cm_norm.max() / 2 if cm_norm.size else 0
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] > threshold else "black")
        fig.tight_layout()
        fig.savefig(output / "confusion_matrix_normalized.png", dpi=180)
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable; confusion-matrix CSV files were still saved.", flush=True)

    provenance = {
        "m3_checkpoint": str(m3_ckpt),
        "f2_checkpoint": str(f2_ckpt),
        "m3_checkpoint_sha256": m3_hash,
        "f2_checkpoint_sha256": f2_hash,
        "m3_scaler_file": str(m3_dir / "mocap_scalers.npz"),
        "f2_scaler_file": str(fusion_dir / "scalers.npz"),
        "test_manifest": str(test_src / "manifest.csv"),
        "test_clip_ids_sha256": sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        "test_labels_used_only_after_predictions": True,
        "models_in_eval_mode": True,
        "torch_no_grad": True,
        "optimizer_or_weight_updates": False,
        "scalers_refit_on_test": False,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print("\nFINAL TEST METRICS", flush=True)
    print(f"Accuracy:          {accuracy:.4f} ({accuracy * 100:.2f}%)", flush=True)
    print(f"Macro precision:   {p_macro:.4f}", flush=True)
    print(f"Macro recall:      {r_macro:.4f}", flush=True)
    print(f"Macro F1:          {f1_macro:.4f}", flush=True)
    print(f"Weighted precision:{p_weighted:.4f}", flush=True)
    print(f"Weighted recall:   {r_weighted:.4f}", flush=True)
    print(f"Weighted F1:       {f1_weighted:.4f}", flush=True)
    print("\nPer-class report:\n" + classification_report(
        y_true, predicted, labels=labels, target_names=class_names, zero_division=0
    ), flush=True)
    print("Confusion matrix (rows=true, columns=predicted):", flush=True)
    print(pd.DataFrame(cm, index=class_names, columns=class_names).to_string(), flush=True)
    print(f"\nSaved final test report and predictions to: {output}", flush=True)


if __name__ == "__main__":
    main()
