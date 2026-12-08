"""Frozen CLIP ViT-B/32 extraction for synchronized Ego, Exo and text.

Run from the project directory:
  python clip_extract_embeddings.py --root ".\\4256_dataset_split" --split train

Requires the existing Stage 1 manifest and sequence frame IDs, plus raw images.
Outputs are independent of Stage 1; no classifier, class prototypes or scaling
are fitted here. Text fields are encoded separately without Event Title.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MODEL = "openai/clip-vit-base-patch32"
DIM = 512
FIELDS = ("Perception", "Comprehension", "Intention", "Prediction")
CLASSES = (
    "install_caster_wheel", "erect_scaffold_frames", "install_cross_braces",
    "install_platform_planks", "remove_platform_planks", "remove_cross_braces",
    "dismantle_scaffold_frames", "remove_caster_wheels",
)
PROMPTS = (
    "A photo of a construction worker installing caster wheels on a scaffold.",
    "A photo of a construction worker erecting scaffold frames.",
    "A photo of a construction worker installing cross braces on a scaffold.",
    "A photo of a construction worker installing platform planks on a scaffold.",
    "A photo of a construction worker removing platform planks from a scaffold.",
    "A photo of a construction worker removing cross braces from a scaffold.",
    "A photo of a construction worker dismantling scaffold frames.",
    "A photo of a construction worker removing caster wheels from a scaffold.",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.isfinite(x).all() and np.isfinite(norms).all() and (norms > 1e-12).all(),
            "Invalid or zero CLIP embedding")
    return x / norms


def check_embeddings(x, shape, name):
    require(x.shape == shape and np.isfinite(x).all()
            and np.allclose(np.linalg.norm(x, axis=-1), 1., atol=1e-5),
            f"Invalid normalized embedding: {name} {x.shape}")


def prepare(root, split):
    stage1 = root / "stage1_outputs" / split
    manifest_path = stage1 / "manifest.csv"
    m = pd.read_csv(manifest_path, encoding="utf-8-sig")
    required = {"clip_id", "action", "label", "participant", "split", "num_frames", *FIELDS}
    require(required.issubset(m.columns), "Missing required manifest columns")
    n, people = (208, 10) if split == "train" else (89, 6)
    require(len(m) == n and m.participant.nunique() == people and m.clip_id.is_unique
            and set(m.split) == {split}, f"Expected {n} unique {split} clips, {people} participants")
    require(set(m.label) == set(range(8)) and
            m.action.tolist() == [CLASSES[int(y)] for y in m.label], "Class mapping mismatch")
    items = []
    for row in m.to_dict("records"):
        cid, action = str(row["clip_id"]), row["action"]
        with np.load(stage1 / "sequences" / f"{cid}.npz", allow_pickle=False) as z:
            frames = z["frame_ids"].astype(str)
        require(frames.ndim == 1 and len(frames) == int(row["num_frames"])
                and len(frames) == len(set(frames)) and len(frames) > 0
                and frames.tolist() == sorted(frames.tolist()),
                f"Invalid ordered frame IDs: {cid}")
        require(all(Path(n).name == n for n in frames), f"Invalid frame path: {cid}")
        dirs = [root / split / action / view / f"{view}_{cid}" for view in ("ego", "exo")]
        paths = [[d / f for f in frames] for d in dirs]
        for p in paths[0] + paths[1]:
            if not p.is_file():
                raise FileNotFoundError(f"Missing synchronized image: {p}")
        texts = ["" if pd.isna(row[f]) else str(row[f]).strip() for f in FIELDS]
        require(any(texts), f"No usable text annotation: {cid}")
        items.append(dict(clip_id=cid, frame_ids=frames, ego=paths[0], exo=paths[1], texts=texts))
    return m, items, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def atomic_npz(path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


class FrozenCLIP:
    def __init__(self, device, batch_size, revision):
        import torch
        from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(MODEL, revision=revision)
        self.model.to(device).eval().requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.processor = CLIPImageProcessor.from_pretrained(MODEL, revision=self.revision) #for images
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL, revision=self.revision) #for text
        self.context = int(self.model.config.text_config.max_position_embeddings)
        require(self.model.config.projection_dim == DIM and self.context == 77,
                "Unexpected CLIP dimensions or token context")
        require(not any(p.requires_grad for p in self.model.parameters()), "CLIP not frozen")

    def images(self, paths):
        rows = []
        for start in range(0, len(paths), self.batch_size):
            imgs = []
            for path in paths[start:start+self.batch_size]:
                with Image.open(path) as im:
                    imgs.append(im.convert("RGB"))
            x = self.processor(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
            # Use the pretrained visual projection, not the unprojected 768-d ViT output.
            with self.torch.inference_mode():
                p = self.model.vision_model(pixel_values=x, return_dict=True).pooler_output
                h = self.model.visual_projection(p)
                rows.append(h.float().cpu().numpy())
        return normalize(np.concatenate(rows, axis=0))

    def text(self, text):
        """Token-chunk long fields; normalize each chunk, then average."""
        tok, limit = self.tokenizer, self.context - 2
        ids = tok.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        require(len(ids) > 0, "Empty token sequence")
        chunks = [ids[i:i+limit] for i in range(0, len(ids), limit)]
        rows = []
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start:start+self.batch_size]
            # Explicit BOS/EOS and right padding, preserving every content token.
            input_ids, masks = [], []
            for chunk in batch:
                seq = [tok.bos_token_id, *chunk, tok.eos_token_id]
                pad = self.context - len(seq)
                input_ids.append(seq + [tok.pad_token_id] * pad)
                masks.append([1] * len(seq) + [0] * pad)
            x = self.torch.tensor(input_ids, dtype=self.torch.long, device=self.device)
            mask = self.torch.tensor(masks, dtype=self.torch.long, device=self.device)
            with self.torch.inference_mode():
                p = self.model.text_model(input_ids=x, attention_mask=mask, return_dict=True).pooler_output
                h = self.model.text_projection(p)
                rows.append(h.float().cpu().numpy())
        return normalize(normalize(np.concatenate(rows)).mean(axis=0)), len(chunks)


def encode_text_fields(encoder, texts):
    vectors, mask, chunks = [], [], []
    for value in texts:
        if value:
            vec, n = encoder.text(value)
            vectors.append(vec)
            mask.append(True)
            chunks.append(n)
        else:
            vectors.append(np.zeros(DIM, dtype=np.float32))
            mask.append(False)
            chunks.append(0)
    fields = np.asarray(vectors, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    return normalize(fields[mask].mean(axis=0)), fields, mask, np.asarray(chunks, dtype=np.int64)


def clip_cache_path(out, item):
    return out / "frames" / f"{item['clip_id']}.npz"


def extract(out, manifest, items, encoder, config):
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "metadata.json"
    if meta.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        for key, value in config.items():
            require(saved.get(key) == value, f"Cache incompatible ({key}); use a new --output.")
    else:
        require(not any(out.iterdir()), f"Output directory not empty: {out}")
        meta.write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "frames").mkdir(exist_ok=True)
    texts, field_vectors, field_masks, chunk_counts = [], [], [], []
    for i, item in enumerate(items, 1):
        cache = clip_cache_path(out, item)
        if not cache.exists():
            ego = encoder.images(item["ego"])
            exo = encoder.images(item["exo"])
            t, fv, fm, cc = encode_text_fields(encoder, item["texts"])
            check_embeddings(ego, (len(item["frame_ids"]), DIM), "Ego")
            check_embeddings(exo, (len(item["frame_ids"]), DIM), "Exo")
            check_embeddings(t, (DIM,), "Text")
            atomic_npz(cache, clip_id=np.asarray(item["clip_id"]), frame_ids=item["frame_ids"],
                       ego=ego, exo=exo, text=t, text_fields=fv, text_field_mask=fm, text_chunks=cc)
        with np.load(cache, allow_pickle=False) as z:
            require(str(z["clip_id"]) == item["clip_id"] and
                    np.array_equal(z["frame_ids"], item["frame_ids"]), f"Cache ID mismatch: {cache}")
            for view in ("ego", "exo"):
                check_embeddings(z[view], (len(item["frame_ids"]), DIM), view)
            check_embeddings(z["text"], (DIM,), "Text")
            fv, fm, cc = z["text_fields"], z["text_field_mask"], z["text_chunks"]
            require(fv.shape == (len(FIELDS), DIM) and fm.shape == cc.shape == (len(FIELDS),)
                    and np.array_equal(fm, np.array([bool(t) for t in item["texts"]]))
                    and np.array_equal(cc > 0, fm), "Invalid text field cache")
            check_embeddings(fv[fm], (int(fm.sum()), DIM), "Text fields")
            np.testing.assert_allclose(z["text"], normalize(fv[fm].mean(axis=0)), atol=1e-6)
            texts.append(z["text"].copy())
            field_vectors.append(fv.copy())
            field_masks.append(fm.copy())
            chunk_counts.append(cc.copy())
        if i % 10 == 0 or i == len(items):
            print(f"Embedded/verified {i}/{len(items)} clips", flush=True)
    ids = manifest.clip_id.to_numpy(dtype=str)
    atomic_npz(out / "text_features.npz", clip_ids=ids,
               text=np.stack(texts), text_fields=np.stack(field_vectors),
               text_field_mask=np.stack(field_masks), text_chunks=np.stack(chunk_counts),
               field_names=np.asarray(FIELDS))
    prompts = np.stack([encoder.text(t)[0] for t in PROMPTS])
    check_embeddings(prompts, (8, DIM), "Canonical prompts")
    atomic_npz(out / "canonical_prompts.npz", labels=np.arange(8), class_names=np.asarray(CLASSES),
               prompts=np.asarray(PROMPTS), embeddings=prompts)
    manifest[["clip_id", "action", "label", "participant", "split", "num_frames"]].to_csv(
        out / "manifest.csv", index=False)
    meta.write_text(json.dumps({**config, "complete": True, "num_clips": len(items),
                                "num_frames_per_view": int(manifest.num_frames.sum()),
                                "num_chunked_fields": int((np.asarray(chunk_counts)>1).sum())}, indent=2),
                    encoding="utf-8")
    print(f"Saved {out}: {len(items)} clips, {manifest.num_frames.sum()} frames per view, "
          f"{DIM}-d normalized image/text embeddings.", flush=True)
    print("No prototypes, scalers, temporal pooling or classifiers fitted.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", choices=["train","test"], default="train")
    p.add_argument("--output", type=Path, help="Output directory for this split only")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    p.add_argument("--revision", default="main", help="Hugging Face model commit or revision")
    args = p.parse_args()
    require(args.batch_size > 0, "Batch size must be positive")
    root = args.root.resolve()
    m, items, fingerprint = prepare(root, args.split)
    out = (args.output or root / "clip_outputs" / args.split).resolve()
    import torch
    import transformers
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    require(device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Verified {len(items)} clips on disk. Loading {MODEL} on {device}.", flush=True)
    encoder = FrozenCLIP(device, args.batch_size, args.revision)
    config = dict(model=MODEL, revision=encoder.revision, projection_dim=DIM,
                  context_length=77, split=args.split, manifest_sha256=fingerprint,
                  text_fields=list(FIELDS), event_title_used=False,
                  text_pooling="unit-normalized chunks, unit-normalized field means, unit-normalized equal field mean",
                  frozen=True, torch_version=str(torch.__version__), transformers_version=transformers.__version__)
    extract(out, m, items, encoder, config)


if __name__ == "__main__":
    main()
