# Coral Restoration — Option B (physics branch + lightweight detail branch + fusion)

Two-branch underwater image restoration for coral health assessment:

- **Physics branch** (`dcp.py`): classical Dark Channel Prior dehazing.
  Non-learned, no parameters, can't hallucinate color — acts as a reliable
  anchor for diagnostic color fidelity (bleaching/disease color *is* the
  signal your downstream YOLO classifier depends on).
- **Detail branch** (`model.py` → `LCSNetLite`): a lightweight, purely
  supervised CNN (no adversarial training) — Learnable Color Correction
  Module + depthwise-first inverted residual blocks + a selective
  multi-scale dilated bottleneck. ~390K parameters.
- **Gating network** (`model.py` → `GatingNetwork`): a small conv net
  (~3.5K params) that predicts a per-pixel blend weight between the two
  branches, leaning toward the physics branch in heavy haze and toward the
  detail branch where there's fine texture to recover.

Total learned parameters: **~396K** (vs. ~11M for a CycleGAN generator).
Every module has a `if __name__ == "__main__"` smoke test at the bottom of
its file — run `python <file>.py` on any of them to sanity-check shapes.

## Files

| File | Purpose |
|---|---|
| `dcp.py` | Non-learned physics branch (Dark Channel Prior dehazing) |
| `model.py` | `LCSNetLite` detail branch, `GatingNetwork`, `FusionModel` (wraps both) |
| `losses.py` | MSE + SSIM + VGG perceptual + color-anchor combined loss |
| `dataset.py` | Paired dataset loader, precomputes/caches the DCP branch |
| `train.py` | Training loop |
| `inference.py` | Run a trained checkpoint on a folder of images |
| `requirements.txt` | Dependencies |

## Setup

```bash
pip install -r requirements.txt
```

## Data layout

```
data_root/
    input/          # your raw (or WB+CLAHE-preprocessed) underwater images
    reference/      # paired ground-truth / reference restorations
                     # (filenames must match between input/ and reference/)
```

For your existing SUIM / CoralHealth / RUIE datasets, arrange them into
this structure (or write a small script that symlinks/copies into it — the
loader just needs matching filenames in the two folders).

If you're training on newly-collected, not-yet-annotated coral images with
no reference restoration, pass `--no_reference` — the model will still
train using only the color-anchor loss against the DCP output until you
have references for that batch.

## Training

```bash
python train.py \
    --data_root /path/to/data/train \
    --val_root /path/to/data/val \
    --out_dir ./checkpoints \
    --size 256 \
    --batch_size 16 \
    --epochs 200 \
    --lr 2e-4
```

Key flags:
- `--base_ch` (default 24) / `--blocks_per_stage` (default 2): control model
  capacity. Raise `base_ch` to 32 or `blocks_per_stage` to 3 if you have
  headroom and want to trade a bit of speed for quality; both are cheap to
  sweep since the whole model is under half a million parameters.
- `--w_mse / --w_ssim / --w_perceptual / --w_anchor`: loss term weights.
  If you see the fused output drifting in color from the DCP output on your
  own data, raise `--w_anchor`. If it looks *too* close to DCP output and
  isn't recovering enough detail, lower it slightly.
- `--no_perceptual`: skips the VGG19 perceptual loss. Use this if your
  training environment can't reach the weights host (torchvision downloads
  VGG19 ImageNet weights automatically on first use — this needs outbound
  internet access once; after that they're cached locally).
- `--no_reference`: for unpaired/reference-free batches (see above).

The DCP physics branch is precomputed and cached to `data_root/_dcp_cache/`
the first time each image is loaded, so subsequent epochs don't re-run the
classical dehaze.

## Inference

```bash
python inference.py \
    --checkpoint checkpoints/best.pt \
    --input_dir /path/to/raw_images \
    --output_dir /path/to/restored \
    --save_alpha
```

`--save_alpha` also writes out the gating map for each image (bright =
leaning on the physics branch, dark = leaning on the learned detail
branch) — useful for spot-checking that the model is behaving sensibly on
your reef imagery before you trust it for the YOLO stage.

## Feeding into your YOLO detection stage

Point your YOLOv11 training/inference at the `output_dir` from
`inference.py` rather than the raw images — as discussed, your 7-class
taxonomy is color-defined, so detection quality is gated by restoration
quality.

## Migrating from your current CycleGAN-based pipeline

- Your existing WB+CLAHE preprocessing step is unaffected — it can still
  run before `input/`, or you can drop it and let LCCM (inside
  `LCSNetLite`) learn the color correction directly; try both and compare
  on your validation set.
- Your existing DCP-based dehazing intuition is preserved as-is in
  `dcp.py` — it's the same classical algorithm, just wired in as an
  explicit, always-on branch instead of a one-shot preprocessing step.
- The Charbonnier+SSIM loss you were using for CycleGAN maps directly onto
  `--w_mse`/`--w_ssim` here (this version uses plain MSE rather than
  Charbonnier for simplicity — swap in a Charbonnier loss in `losses.py`
  if you want to keep that exact term; it's a one-line change to
  `CombinedLoss.mse`).
- There is intentionally no discriminator, no adversarial loss, and no
  cycle-consistency loss — that's the whole point of this option.
