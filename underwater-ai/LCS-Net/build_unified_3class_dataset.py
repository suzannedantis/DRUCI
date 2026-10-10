"""
Unified 3-Class Coral Health Dataset Builder (Healthy, Bleached, Dead)
Combines:
  1. Base Dataset (coral_tier2_augmented):
     - Preserves all dead_coral (3,100+ train, 156 val)
     - Preserves all healthy_coral
     - Preserves all 415 substrate background negatives
  2. Sabrina Dataset (new balanced dataset sabrina):
     - Extracts unique real-world coral scenes (>1,100 train, ~400 val)
     - Drops 'Fish' (class 1)
     - Remaps 'Bleached' (0) -> 1 (bleached_coral)
     - Remaps 'Healthy' (2) -> 0 (healthy_coral)
     - Restores raw underwater images through LCS-Net (FusionModel + DCP) on GPU
"""

import os
import sys
import shutil
import time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# Ensure LCS-Net modules can be imported
lcs_root = Path(r"D:\Major Project\underwater-ai\LCS-Net")
sys.path.insert(0, str(lcs_root))
from dcp import dehaze
from model import FusionModel

BASE_DATASET_DIR = Path(r"D:\Major Project\project_root\datasets\processed\coral_tier2_augmented")
SABRINA_DATASET_DIR = Path(r"D:\Major Project\project_root\datasets\raw\new balanced dataset sabrina")
UNIFIED_DATASET_DIR = Path(r"D:\Major Project\project_root\datasets\processed\coral_unified_3class")
LCSNET_CHECKPOINT = lcs_root / "checkpoints" / "best.pt"
OUTPUT_YAML = lcs_root / "coral_health_unified_3class.yaml"

CLASS_NAMES = ["healthy_coral", "bleached_coral", "dead_coral"]

def setup_lcs_model(device):
    print(f"[LCS-Net] Loading model checkpoint from: {LCSNET_CHECKPOINT}")
    model = FusionModel().to(device)
    ckpt = torch.load(LCSNET_CHECKPOINT, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model

def restore_image(lcs_model, raw_np, device):
    """
    Restores an image using LCS-Net physical DCP + deep fusion.
    raw_np: float32 in [0, 1], shape (H, W, 3), RGB
    """
    j_phys, t_map, _ = dehaze(raw_np)
    x = torch.from_numpy(raw_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
    j_p = torch.from_numpy(j_phys).permute(2, 0, 1).unsqueeze(0).float().to(device)
    t_m = torch.from_numpy(t_map).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        out, _ = lcs_model(x, j_p, t_m)
        restored_np = np.clip(out.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)
    return (restored_np * 255.0).astype(np.uint8)

def copy_base_dataset(split):
    src_img_dir = BASE_DATASET_DIR / split / "images"
    src_lbl_dir = BASE_DATASET_DIR / split / "labels"
    dst_img_dir = UNIFIED_DATASET_DIR / split / "images"
    dst_lbl_dir = UNIFIED_DATASET_DIR / split / "labels"

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    if not src_img_dir.exists():
        print(f"[Base Dataset] Split {split} not found in base dataset. Skipping.")
        return 0

    img_files = list(src_img_dir.glob("*.jpg")) + list(src_img_dir.glob("*.png"))
    print(f"[Base Dataset] Copying {len(img_files)} existing images & labels for {split}...")

    copied = 0
    for img_p in tqdm(img_files, desc=f"Base {split}"):
        dst_img = dst_img_dir / img_p.name
        dst_lbl = dst_lbl_dir / (img_p.stem + ".txt")
        src_lbl = src_lbl_dir / (img_p.stem + ".txt")

        if not dst_img.exists():
            shutil.copy2(img_p, dst_img)
        if src_lbl.exists() and not dst_lbl.exists():
            shutil.copy2(src_lbl, dst_lbl)
        copied += 1
    return copied

def ingest_and_restore_sabrina(lcs_model, device, split):
    src_img_dir = SABRINA_DATASET_DIR / split / "images"
    src_lbl_dir = SABRINA_DATASET_DIR / split / "labels"
    dst_img_dir = UNIFIED_DATASET_DIR / split / "images"
    dst_lbl_dir = UNIFIED_DATASET_DIR / split / "labels"

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    if not src_lbl_dir.exists():
        print(f"[Sabrina] Split {split} labels not found. Skipping.")
        return 0

    # Group files by unique base video stem to avoid near-duplicate augmentations
    unique_coral_items = {}
    for lbl_p in src_lbl_dir.glob("*.txt"):
        base = lbl_p.name.split(".rf.")[0] if ".rf." in lbl_p.name else lbl_p.stem
        img_p = src_img_dir / f"{lbl_p.stem}.jpg"
        if not img_p.exists():
            img_p = src_img_dir / f"{lbl_p.stem}.png"
            if not img_p.exists():
                continue

        lines = lbl_p.read_text().strip().splitlines()
        remapped_lines = []
        has_coral = False

        for l in lines:
            parts = l.strip().split()
            if len(parts) >= 5:
                c = int(parts[0])
                if c == 0:  # Bleached -> 1
                    remapped_lines.append(f"1 " + " ".join(parts[1:]))
                    has_coral = True
                elif c == 2:  # Healthy -> 0
                    remapped_lines.append(f"0 " + " ".join(parts[1:]))
                    has_coral = True
                # c == 1 (Fish) is dropped entirely

        # We prioritize images containing bleached corals or healthy corals
        if has_coral and base not in unique_coral_items:
            unique_coral_items[base] = (img_p, remapped_lines)

    print(f"[Sabrina] Found {len(unique_coral_items)} unique coral source images for {split}...")

    restored_count = 0
    for base, (img_p, remapped_lines) in tqdm(unique_coral_items.items(), desc=f"Restoring Sabrina {split}"):
        dst_stem = f"sabrina_{split}_{base}"
        dst_img_p = dst_img_dir / f"{dst_stem}.jpg"
        dst_lbl_p = dst_lbl_dir / f"{dst_stem}.txt"

        # Restore image with LCS-Net if not already restored
        if not dst_img_p.exists():
            raw_bgr = cv2.imread(str(img_p))
            if raw_bgr is None:
                continue
            raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            raw_norm = raw_rgb.astype(np.float32) / 255.0

            restored_rgb = restore_image(lcs_model, raw_norm, device)
            restored_bgr = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(dst_img_p), restored_bgr)

        # Write remapped 3-class label
        if not dst_lbl_p.exists():
            with open(dst_lbl_p, "w") as f:
                for line in remapped_lines:
                    f.write(line + "\n")

        restored_count += 1

    return restored_count

def audit_dataset():
    print("\n" + "=" * 75)
    print("       AUDIT REPORT: UNIFIED 3-CLASS CORAL HEALTH DATASET")
    print("=" * 75)
    total_imgs = 0
    grand_class_counts = Counter()

    for split in ["train", "valid", "test"]:
        split_img_dir = UNIFIED_DATASET_DIR / split / "images"
        split_lbl_dir = UNIFIED_DATASET_DIR / split / "labels"

        if not split_img_dir.exists():
            continue

        imgs = list(split_img_dir.glob("*.jpg")) + list(split_img_dir.glob("*.png"))
        lbls = list(split_lbl_dir.glob("*.txt"))
        total_imgs += len(imgs)

        class_counts = Counter()
        total_boxes = 0
        empty_lbls = 0

        for lp in lbls:
            lines = lp.read_text().strip().splitlines()
            if not lines:
                empty_lbls += 1
            for l in lines:
                parts = l.strip().split()
                if parts:
                    c = int(parts[0])
                    class_counts[c] += 1
                    grand_class_counts[c] += 1
                    total_boxes += 1

        print(f"--- Split: {split.upper()} ---")
        print(f"Images: {len(imgs)} | Labels: {len(lbls)} | Background Negatives: {empty_lbls}")
        print(f"Total Bounding Boxes: {total_boxes}")
        for c_id, name in enumerate(CLASS_NAMES):
            cnt = class_counts[c_id]
            pct = (cnt / total_boxes * 100) if total_boxes > 0 else 0
            print(f"  Class {c_id} ({name:<16}): {cnt:>6} boxes ({pct:>5.1f}%)")
        print()

    print("=" * 75)
    print(f"Grand Total Images Across All Splits: {total_imgs}")
    print("Grand Total Annotations Across Dataset:")
    total_all_boxes = sum(grand_class_counts.values())
    for c_id, name in enumerate(CLASS_NAMES):
        cnt = grand_class_counts[c_id]
        pct = (cnt / total_all_boxes * 100) if total_all_boxes > 0 else 0
        print(f"  Class {c_id} ({name:<16}): {cnt:>6} boxes ({pct:>5.1f}%)")
    print("=" * 75 + "\n")

def write_dataset_yaml():
    yaml_content = f"""path: {UNIFIED_DATASET_DIR.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 3
names: ['healthy_coral', 'bleached_coral', 'dead_coral']
"""
    with open(OUTPUT_YAML, "w") as f:
        f.write(yaml_content)
    print(f"[Config] Generated YAML configuration at: {OUTPUT_YAML}")

def main():
    print("=" * 75)
    print("   BUILDING UNIFIED 3-CLASS CORAL HEALTH DATASET (LCS-NET + RE-MAPPING)")
    print("=" * 75)
    print(f"Base Dataset:       {BASE_DATASET_DIR}")
    print(f"Sabrina Dataset:    {SABRINA_DATASET_DIR}")
    print(f"Output Dataset:     {UNIFIED_DATASET_DIR}")
    print(f"LCS-Net Checkpoint: {LCSNET_CHECKPOINT}")
    print("=" * 75 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load LCS-Net Model
    lcs_model = setup_lcs_model(device)

    # 2. Process each split
    for split in ["train", "valid", "test"]:
        print(f"\n==================== PROCESSING SPLIT: {split.upper()} ====================")
        # Step A: Copy base dataset
        base_count = copy_base_dataset(split)
        print(f"Copied {base_count} items from base dataset.")

        # Step B: Ingest & restore Sabrina dataset
        sabrina_count = ingest_and_restore_sabrina(lcs_model, device, split)
        print(f"Ingested and restored {sabrina_count} unique coral items from Sabrina dataset.")

    # 3. Write YAML configuration
    write_dataset_yaml()

    # 4. Audit final dataset
    audit_dataset()

if __name__ == "__main__":
    main()
