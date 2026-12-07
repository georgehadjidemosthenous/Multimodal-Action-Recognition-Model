# Stage 3B — Concatenation fusion

Place the four Python files together in the Final Project folder. No need to
modify previous files or run stage1_sequence_loader.py.

PowerShell:
```
python test_fusion.py
python stage3_fusion_cv.py --root ".\4256_dataset_split"
```

This performs 15 fits (F1/F2/F3 x five existing participant folds).
Requires:
- stage1_outputs/train/manifest.csv
- stage1_outputs/train/text_features.npz (text_without_title, 384)
- stage1_outputs/train/visual_frames/<clip_id>.npz (Exo T x 512)
- stage1_outputs/train/sequences/<clip_id>.npz (frame IDs for verification)
- stage3_m3_cache/config.json and fold_1..5 checkpoint and embedding caches
  from the ORIGINAL M3 trained for 50 epochs.
Strict ID, frame, split, class and checkpoint provenance checks are performed.
No ResNet/MiniLM download or M3 retraining. No held-out test data access.

Architecture:
- shared Exo frame bottleneck Linear 512→32, LN, ReLU.
- F1: masked mean/std over projected frames (64→32).
- F2: masked mean/std + signed last-half minus first-half (96→32).
  Ignore middle frame of odd-length clips in half difference only; T=1 gives 0.
- F3: one-layer bidirectional GRU, 16 hidden per direction, packed sequences,
  masked mean (32→32).
- All Exo branches finish LN/ReLU/dropout .35.
- M3 already has LN/ReLU; cached 32-vector receives dropout .35.
- Text 384→32, LN/ReLU/dropout .35.
- Concatenation 96→32, LN/ReLU/dropout .35, linear 32→8 logits, no additional
  dropout immediately after concatenation, no gated fusion.

F1 baseline is order-independent pooling after a shared trainable bottleneck;
not identical to Stage 2 logistic regression on the original 1024 features.
Trainable parameters (excluding frozen M3, ResNet and MiniLM): F1 34440,
F2 35464, F3 38216. Fusion head alone 3432.

Fixed 30-epoch initial budget, AdamW lr=.001 weight_decay=.001, batch 8,
class-weighted CE, gradient clipping 5, seed 4256+fold. Fold-only Exo
StandardScaler (equal clip weight over real frames), Text StandardScaler
(train clips only). Cached M3 embeddings already processed by fold-specific
M3 scalers. No epoch-selection on outer validation. Assess performance
exploratorily (folds reused for architecture selection); independent test
untouched until selection. Frozen M3 memorization is a limitation, not outer
fold leakage; compare ablations after selection.

Outputs: stage3_fusion_outputs/cv_summary.csv, fold_metrics.csv,
oof_predictions.csv, config.json, per-model confusion and per-class metrics,
and five per-model fold checkpoints (CPU state_dict), scaler NPZ,
training history, metadata including corresponding M3 checkpoint hash.
Use the same fold-specific M3 and fusion scaler/checkpoint pairs for final
test probability averaging; no fitting preprocessing on test clips.

Optional: run one architecture with --models F1 (use a distinct --output
directory if you intend to run the full suite later). For ablations after
selection, e.g. --models F2 --modalities exo text (fresh output directory).
Optional short smoke run --models F1 --epochs 1 --output
".\4256_dataset_split\stage3_fusion_smoke" is not a comparable result.

Validation performed in assistant environment: syntax, NumPy scaler tests,
actual text archive/manifest alignment with synthetic frame and M3 caches.
PyTorch and real frame/M3 cache files are not available in this environment.
The included test tests actual neural forward, masking, backward, and counts
on your local PyTorch installation. No scores fabricated.
