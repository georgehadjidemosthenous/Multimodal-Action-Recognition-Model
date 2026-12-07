"""Train one final M3 encoder and F2 Exo+Mocap+Text fusion model on all 208 train clips.

The held-out test split is never opened by this script.
Outputs are written to <root>/stage4_full_train/ by default.
"""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FUSION_EPOCHS = 30
M3_EPOCHS = 50
BATCH_SIZE = 8
SEED = 4256
CLASS_IDS = np.arange(8)


def set_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def choose_device(requested, torch):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return requested


def sha256_file(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_exo_text(src, manifest):
    """Load frame-level Exo and text_without_title in manifest clip-ID order."""
    from fusion_data import aligned_arrays

    ids = manifest.clip_id.to_numpy(dtype=str)
    text = aligned_arrays(src / "text_features.npz", ids, ["text_without_title"])[
        "text_without_title"
    ].astype(np.float32)
    if text.shape != (len(ids), 384) or not np.isfinite(text).all():
        raise ValueError("Expected one finite 384-d text_without_title embedding per train clip.")

    exo_sequences = []
    for row in manifest.itertuples(index=False):
        frame_path = src / "visual_frames" / f"{row.clip_id}.npz"
        sequence_path = src / "sequences" / f"{row.clip_id}.npz"
        if not frame_path.is_file() or not sequence_path.is_file():
            raise FileNotFoundError(
                f"Missing frame-level Exo features or sequence alignment file for {row.clip_id}."
            )
        with np.load(frame_path, allow_pickle=False) as z:
            exo = np.asarray(z["exo"], dtype=np.float32)
            frame_ids = z["frame_ids"]
        with np.load(sequence_path, allow_pickle=False) as z:
            sequence_frame_ids = z["frame_ids"]
        if not np.array_equal(frame_ids, sequence_frame_ids):
            raise ValueError(f"Exo/Mocap frame ID mismatch for {row.clip_id}.")
        if exo.shape != (int(row.num_frames), 512) or not np.isfinite(exo).all():
            raise ValueError(f"Invalid Exo embedding sequence for {row.clip_id}: {exo.shape}.")
        exo_sequences.append(exo)

    return exo_sequences, text


def fit_m3_scalers(clips):
    """Fit M3 global-feature and duration scalers on all training clips only."""
    global_rows = np.concatenate([clip["global_features"] for clip in clips], axis=0)
    frame_weights = np.concatenate(
        [np.full(len(clip["points"]), 1.0 / len(clip["points"])) for clip in clips]
    )
    global_scaler = StandardScaler().fit(global_rows, sample_weight=frame_weights)
    durations = np.asarray([clip["duration"] for clip in clips], dtype=np.float64).reshape(-1, 1)
    duration_scaler = StandardScaler().fit(durations)
    return global_scaler, duration_scaler


def save_m3_scalers(path, global_scaler, duration_scaler):
    np.savez_compressed(
        path,
        global_mean=global_scaler.mean_,
        global_scale=global_scaler.scale_,
        global_var=global_scaler.var_,
        duration_mean=duration_scaler.mean_,
        duration_scale=duration_scaler.scale_,
        duration_var=duration_scaler.var_,
    )


def prepare_m3_items(clips, labels, global_scaler, duration_scaler):
    return [
        {
            "points": clip["points"],
            "global_features": global_scaler.transform(clip["global_features"]).astype(np.float32),
            "duration": float(duration_scaler.transform([[clip["duration"]]])[0, 0]),
            "label": int(labels[i]),
        }
        for i, clip in enumerate(clips)
    ]


def train_m3(src, manifest, labels, clips, output_dir, epochs, batch_size, seed, device, torch):
    from torch import nn
    from torch.utils.data import DataLoader
    from mocap_neural import MocapNet, collate as mocap_collate

    output_dir.mkdir(parents=True, exist_ok=False)
    global_scaler, duration_scaler = fit_m3_scalers(clips)
    save_m3_scalers(output_dir / "mocap_scalers.npz", global_scaler, duration_scaler)
    items = prepare_m3_items(clips, labels, global_scaler, duration_scaler)

    set_seed(seed, torch)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        items,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=mocap_collate,
        num_workers=0,
    )
    ordered_loader = DataLoader(
        items, batch_size=batch_size, shuffle=False, collate_fn=mocap_collate, num_workers=0
    )

    model = MocapNet("M3").to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != 10248:
        raise RuntimeError(f"M3 parameter-count mismatch: expected 10248, got {parameter_count}.")

    counts = np.bincount(labels, minlength=8)
    if (counts == 0).any():
        raise ValueError("All eight action classes must be present in the training split.")
    class_weights = torch.tensor(
        len(labels) / (8 * counts), dtype=torch.float32, device=device
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        for batch in train_loader:
            *inputs, batch_labels = [value.to(device) for value in batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = loss_fn(logits, batch_labels).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite M3 training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
            correct += int((logits.argmax(dim=1) == batch_labels).sum().item())

        row = {
            "epoch": epoch + 1,
            "train_loss": total_loss / len(labels),
            "train_accuracy_dropout_on": correct / len(labels),
        }
        history.append(row)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(
                f"M3 epoch {epoch + 1}/{epochs}: loss {row['train_loss']:.4f} "
                f"train acc {row['train_accuracy_dropout_on']:.4f}",
                flush=True,
            )

    model.eval()
    embeddings = []
    with torch.no_grad():
        for batch in ordered_loader:
            inputs = [value.to(device) for value in batch[:5]]
            z = model.encode(*inputs)
            embeddings.append(z.cpu().numpy())
    embeddings = np.concatenate(embeddings, axis=0).astype(np.float32)
    if embeddings.shape != (len(labels), 32) or not np.isfinite(embeddings).all():
        raise RuntimeError(f"Invalid full-training M3 embeddings: {embeddings.shape}.")

    checkpoint_path = output_dir / "mocap_checkpoint.pt"
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint_path)
    np.savez_compressed(
        output_dir / "train_embeddings.npz",
        clip_ids=manifest.clip_id.to_numpy(dtype=str),
        embeddings=embeddings,
        labels=labels,
        participants=manifest.participant.to_numpy(dtype=str),
    )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    # Verify that the saved checkpoint reloads and reproduces the saved embeddings.
    reloaded = MocapNet("M3").to(device)
    reloaded.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    reloaded.eval()
    reloaded_embeddings = []
    with torch.no_grad():
        for batch in ordered_loader:
            inputs = [value.to(device) for value in batch[:5]]
            reloaded_embeddings.append(reloaded.encode(*inputs).cpu().numpy())
    reloaded_embeddings = np.concatenate(reloaded_embeddings, axis=0)
    np.testing.assert_allclose(embeddings, reloaded_embeddings, rtol=1e-5, atol=1e-6)

    metadata = {
        "model": "M3",
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "n_train_clips": len(labels),
        "embedding_dim": 32,
        "trainable_parameters": parameter_count,
        "learning_rate": 0.001,
        "weight_decay": 0.001,
        "dropout": 0.35,
        "augmentation": False,
        "scaler_fit_scope": "all 208 training clips only",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "manifest_sha256": sha256_file(src / "manifest.csv"),
        "reload_verified": True,
        "test_used": False,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Saved full-training M3 checkpoint and {len(embeddings)} embeddings; "
        "reload verified; test split not accessed.",
        flush=True,
    )
    return embeddings


def save_fusion_scalers(path, exo_scaler, text_scaler):
    np.savez_compressed(
        path,
        exo_mean=exo_scaler.mean_,
        exo_scale=exo_scaler.scale_,
        exo_var=exo_scaler.var_,
        text_mean=text_scaler.mean_,
        text_scale=text_scaler.scale_,
        text_var=text_scaler.var_,
    )


def train_f2(src, manifest, labels, exo_sequences, text_features, mocap_embeddings,
             output_dir, epochs, batch_size, seed, device, torch):
    from torch import nn
    from torch.utils.data import DataLoader
    from fusion_model_final import F2FusionNet, collate as fusion_collate

    output_dir.mkdir(parents=True, exist_ok=False)
    frame_rows = np.concatenate(exo_sequences, axis=0)
    frame_weights = np.concatenate(
        [np.full(len(sequence), 1.0 / len(sequence)) for sequence in exo_sequences]
    )
    exo_scaler = StandardScaler().fit(frame_rows, sample_weight=frame_weights)
    text_scaler = StandardScaler().fit(text_features)
    scaled_exo = [exo_scaler.transform(sequence).astype(np.float32) for sequence in exo_sequences]
    scaled_text = text_scaler.transform(text_features).astype(np.float32)

    items = [
        {
            "exo": scaled_exo[i],
            "mocap": mocap_embeddings[i].astype(np.float32),
            "text": scaled_text[i],
            "label": int(labels[i]),
        }
        for i in range(len(labels))
    ]

    set_seed(seed, torch)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        items,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=fusion_collate,
        num_workers=0,
    )
    ordered_loader = DataLoader(
        items, batch_size=batch_size, shuffle=False, collate_fn=fusion_collate, num_workers=0
    )

    model = F2FusionNet().to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != 35464:
        raise RuntimeError(f"F2 parameter-count mismatch: expected 35464, got {parameter_count}.")

    counts = np.bincount(labels, minlength=8)
    if (counts == 0).any():
        raise ValueError("All eight action classes must be present in the training split.")
    class_weights = torch.tensor(
        len(labels) / (8 * counts), dtype=torch.float32, device=device
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        for batch in train_loader:
            *inputs, batch_labels = [value.to(device) for value in batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = loss_fn(logits, batch_labels).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite F2 training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
            correct += int((logits.argmax(dim=1) == batch_labels).sum().item())

        row = {
            "epoch": epoch + 1,
            "train_loss": total_loss / len(labels),
            "train_accuracy_dropout_on": correct / len(labels),
        }
        history.append(row)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(
                f"F2 epoch {epoch + 1}/{epochs}: loss {row['train_loss']:.4f} "
                f"train acc {row['train_accuracy_dropout_on']:.4f}",
                flush=True,
            )

    # Evaluate the final fitted model on training data only for a descriptive fit metric.
    model.eval()
    all_logits = []
    with torch.no_grad():
        for batch in ordered_loader:
            *inputs, _ = [value.to(device) for value in batch]
            all_logits.append(model(*inputs).cpu().numpy())
    train_logits = np.concatenate(all_logits, axis=0)
    train_predictions = train_logits.argmax(axis=1)
    train_accuracy = float(np.mean(train_predictions == labels))

    checkpoint_path = output_dir / "fusion_checkpoint.pt"
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint_path)
    save_fusion_scalers(output_dir / "scalers.npz", exo_scaler, text_scaler)
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    # Verify the saved checkpoint reproduces the final model's training logits.
    reloaded = F2FusionNet().to(device)
    reloaded.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    reloaded.eval()
    reloaded_logits = []
    with torch.no_grad():
        for batch in ordered_loader:
            *inputs, _ = [value.to(device) for value in batch]
            reloaded_logits.append(reloaded(*inputs).cpu().numpy())
    np.testing.assert_allclose(
        train_logits, np.concatenate(reloaded_logits, axis=0), rtol=1e-5, atol=1e-6
    )

    metadata = {
        "model": "F2FusionNet",
        "modalities": ["exo", "mocap", "text"],
        "exo_representation": "frame bottleneck + masked mean + masked std + last-half minus first-half",
        "mocap_representation": "full-train M3 32-d embedding",
        "text_representation": "MiniLM text_without_title 384-d embedding",
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "n_train_clips": len(labels),
        "input_dimension": 96,
        "branch_dimension": 32,
        "trainable_parameters": parameter_count,
        "learning_rate": 0.001,
        "weight_decay": 0.001,
        "dropout": 0.35,
        "loss": "class-weighted cross entropy",
        "gradient_clip_norm": 5.0,
        "scaler_fit_scope": "all 208 training clips only",
        "train_accuracy_eval_mode": train_accuracy,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "reload_verified": True,
        "test_used": False,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Saved full-training F2 checkpoint; train accuracy (eval mode)={train_accuracy:.4f}; "
        "reload verified; test split not accessed.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("4256_dataset_split"))
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--m3-epochs", type=int, default=M3_EPOCHS)
    parser.add_argument("--fusion-epochs", type=int, default=FUSION_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.m3_epochs < 1 or args.fusion_epochs < 1 or args.batch_size < 1:
        parser.error("Epoch counts and batch size must be positive.")

    root = args.root.resolve()
    src = (args.features_dir or root / "stage1_outputs" / "train").resolve()
    output = (args.output or root / "stage4_full_train").resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new --output to preserve prior results.")
    if not src.is_dir():
        raise FileNotFoundError(f"Training feature directory not found: {src}")

    import torch
    from stage3_mocap_cv import FOLDS, load_data as load_mocap_data

    device = choose_device(args.device, torch)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    # Load only the train split. load_data also validates clip IDs, labels, participant roster,
    # sequence masks, and the original Stage 1 Mocap feature alignment.
    manifest, labels, _folds, clips, _mocap_features = load_mocap_data(src, need_sequences=True)
    if len(manifest) != 208 or set(manifest["split"]) != {"train"}:
        raise ValueError("Expected exactly the original 208 training clips; test data is not accepted.")
    if set(np.unique(labels)) != set(CLASS_IDS):
        raise ValueError("Expected all eight action labels 0-7 in the training split.")
    if len(set(manifest["participant"].astype(str))) != 10:
        raise ValueError("Expected the original 10 training participants.")

    exo_sequences, text_features = load_exo_text(src, manifest)
    if len(exo_sequences) != len(labels) or text_features.shape != (len(labels), 384):
        raise RuntimeError("Exo/Text/Mocap clip counts or alignment do not match.")

    class_mapping = (
        manifest[["label", "action"]]
        .drop_duplicates()
        .sort_values("label")["action"]
        .tolist()
    )
    if len(class_mapping) != 8:
        raise ValueError("Could not recover the eight action class names from the manifest.")

    output.mkdir(parents=True)
    (output / "config.json").write_text(
        json.dumps(
            {
                "training_split_only": True,
                "n_train_clips": len(labels),
                "n_participants": int(manifest["participant"].nunique()),
                "class_names": class_mapping,
                "m3_epochs": args.m3_epochs,
                "fusion_epochs": args.fusion_epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "device": device,
                "m3_learning_rate": 0.001,
                "m3_weight_decay": 0.001,
                "fusion_learning_rate": 0.001,
                "fusion_weight_decay": 0.001,
                "dropout": 0.35,
                "class_weighting": "n_train / (8 * class_count)",
                "fusion_variant": "F2 only",
                "modalities": ["exo", "mocap", "text"],
                "manifest_sha256": sha256_file(src / "manifest.csv"),
                "test_used": False,
                "participant_folds_reference": FOLDS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    m3_embeddings = train_m3(
        src,
        manifest,
        labels,
        clips,
        output / "m3",
        args.m3_epochs,
        args.batch_size,
        args.seed,
        device,
        torch,
    )
    train_f2(
        src,
        manifest,
        labels,
        exo_sequences,
        text_features,
        m3_embeddings,
        output / "fusion",
        args.fusion_epochs,
        args.batch_size,
        args.seed,
        device,
        torch,
    )
    print(f"Full-data M3 + F2 training complete. Outputs: {output}", flush=True)
    print("Only the 208 training clips were accessed; held-out test data was not used.", flush=True)


if __name__ == "__main__":
    main()
