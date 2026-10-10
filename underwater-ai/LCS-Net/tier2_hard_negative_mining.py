"""
Tier 2: Substrate Hard-Negative Mining Pipeline.
Generates explicit background negative images (empty labels) to eliminate
false-positive detections on bare substrate, rock, sediment, and water columns.
Creates dataset at: D:\Major Project\project_root\datasets\processed\coral_tier2_augmented
"""

import os
import sys
import shutil
import cv2
import numpy as np
from pathlib import Path

SRC_DIR = Path(r"D:\Major Project\project_root\datasets\processed\coral_tier1_augmented")
DST_DIR = Path(r"D:\Major Project\project_root\datasets\processed\coral_tier2_augmented")
UIEB_DIR = Path(r"D:\Major Project\project_root\datasets\raw\UIEB\raw-890")

TARGET_MINED_CROPS = 250
TARGET_UIEB_BG = 150

def setup_directories():
    print(f"[Tier 2 Mining] Setting up directories at {DST_DIR}...")
    for split in ["train", "valid", "test"]:
        (DST_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (DST_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

def copy_base_dataset():
    print("[Tier 2 Mining] Linking/copying base Tier 1 dataset...")
    for split in ["valid", "test"]:
        src_img = SRC_DIR / split / "images"
        src_lbl = SRC_DIR / split / "labels"
        dst_img = DST_DIR / split / "images"
        dst_lbl = DST_DIR / split / "labels"
        
        for f in src_img.glob("*.*"):
            dest_f = dst_img / f.name
            if not dest_f.exists():
                shutil.copy2(f, dest_f)
        for f in src_lbl.glob("*.txt"):
            dest_f = dst_lbl / f.name
            if not dest_f.exists():
                shutil.copy2(f, dest_f)

    # For train split
    src_img = SRC_DIR / "train" / "images"
    src_lbl = SRC_DIR / "train" / "labels"
    dst_img = DST_DIR / "train" / "images"
    dst_lbl = DST_DIR / "train" / "labels"
    
    train_files = list(src_img.glob("*.*"))
    print(f"Copying {len(train_files)} base train images...")
    for f in train_files:
        dest_f = dst_img / f.name
        if not dest_f.exists():
            shutil.copy2(f, dest_f)
    for f in src_lbl.glob("*.txt"):
        dest_f = dst_lbl / f.name
        if not dest_f.exists():
            shutil.copy2(f, dest_f)

def mine_substrate_crops():
    print(f"[Tier 2 Mining] Mining substrate crops from train images (target: {TARGET_MINED_CROPS})...")
    src_img_dir = SRC_DIR / "train" / "images"
    src_lbl_dir = SRC_DIR / "train" / "labels"
    dst_img_dir = DST_DIR / "train" / "images"
    dst_lbl_dir = DST_DIR / "train" / "labels"

    mined_count = 0
    candidate_quads = [
        (0, 0, 360, 360),
        (280, 0, 640, 360),
        (0, 280, 360, 640),
        (280, 280, 640, 640),
        (140, 0, 500, 360),
        (140, 280, 500, 640),
        (0, 140, 360, 500),
        (280, 140, 640, 500),
    ]

    img_paths = list(src_img_dir.glob("*.jpg"))
    for img_p in img_paths:
        if mined_count >= TARGET_MINED_CROPS:
            break
        lbl_p = src_lbl_dir / (img_p.stem + ".txt")
        boxes = []
        if lbl_p.exists():
            with open(lbl_p, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        xc, yc, w, h = map(float, parts[1:5])
                        x1 = int((xc - w/2) * 640)
                        y1 = int((yc - h/2) * 640)
                        x2 = int((xc + w/2) * 640)
                        y2 = int((yc + h/2) * 640)
                        boxes.append((x1, y1, x2, y2))
        
        # Check candidate regions
        img = None
        for qx1, qy1, qx2, qy2 in candidate_quads:
            if mined_count >= TARGET_MINED_CROPS:
                break
            # Buffer region by 15px
            buffered_qx1 = max(0, qx1 - 15)
            buffered_qy1 = max(0, qy1 - 15)
            buffered_qx2 = min(640, qx2 + 15)
            buffered_qy2 = min(640, qy2 + 15)
            
            overlap = False
            for bx1, by1, bx2, by2 in boxes:
                ix1 = max(buffered_qx1, bx1)
                iy1 = max(buffered_qy1, by1)
                ix2 = min(buffered_qx2, bx2)
                iy2 = min(buffered_qy2, by2)
                if ix2 > ix1 and iy2 > iy1:
                    overlap = True
                    break
            
            if not overlap:
                if img is None:
                    img = cv2.imread(str(img_p))
                    if img is None:
                        break
                crop = img[qy1:qy2, qx1:qx2]
                if crop.size == 0:
                    continue
                # Resize to standard 640x640
                crop_resized = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_LINEAR)
                
                # Check variance so we don't save flat black or solid empty images
                gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
                if gray.std() < 12.0:
                    continue
                
                out_name = f"mined_substrate_{mined_count:04d}"
                out_img_path = dst_img_dir / f"{out_name}.jpg"
                out_lbl_path = dst_lbl_dir / f"{out_name}.txt"
                
                cv2.imwrite(str(out_img_path), crop_resized)
                # Pure background: empty file
                with open(out_lbl_path, "w") as f:
                    pass
                mined_count += 1

    print(f"[Tier 2 Mining] Successfully mined {mined_count} substrate background crops from reef images.")

def add_uieb_negatives():
    print(f"[Tier 2 Mining] Sampling UIEB background images (target: {TARGET_UIEB_BG})...")
    dst_img_dir = DST_DIR / "train" / "images"
    dst_lbl_dir = DST_DIR / "train" / "labels"

    if not UIEB_DIR.exists():
        print(f"Warning: UIEB directory {UIEB_DIR} not found, skipping external backgrounds.")
        return

    uieb_imgs = sorted(list(UIEB_DIR.glob("*.png")) + list(UIEB_DIR.glob("*.jpg")))
    added = 0
    step = max(1, len(uieb_imgs) // TARGET_UIEB_BG)
    for i in range(0, len(uieb_imgs), step):
        if added >= TARGET_UIEB_BG:
            break
        img_p = uieb_imgs[i]
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        im_resized = cv2.resize(im, (640, 640), interpolation=cv2.INTER_LINEAR)
        out_name = f"uieb_bg_{added:04d}"
        out_img_path = dst_img_dir / f"{out_name}.jpg"
        out_lbl_path = dst_lbl_dir / f"{out_name}.txt"
        cv2.imwrite(str(out_img_path), im_resized)
        with open(out_lbl_path, "w") as f:
            pass
        added += 1

    print(f"[Tier 2 Mining] Successfully added {added} UIEB underwater background negatives.")

def create_yaml():
    yaml_content = f"""# Tier 2: Substrate-Mined & Class-Balanced Coral Health Dataset
path: D:/Major Project/project_root/datasets/processed/coral_tier2_augmented
train: train/images
val: valid/images
test: test/images

nc: 3
names:
  0: healthy_coral
  1: bleached_coral
  2: dead_coral
"""
    yaml_path = Path(r"D:\Major Project\underwater-ai\LCS-Net\coral_health_tier2.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"[Tier 2 Mining] Wrote YAML config to {yaml_path}")

def main():
    setup_directories()
    copy_base_dataset()
    mine_substrate_crops()
    add_uieb_negatives()
    create_yaml()
    
    # Final counts
    total_imgs = len(list((DST_DIR / "train" / "images").glob("*.jpg")))
    empty_lbls = 0
    for lbl in (DST_DIR / "train" / "labels").glob("*.txt"):
        if os.path.getsize(lbl) == 0:
            empty_lbls += 1
    print("=" * 60)
    print(f"Tier 2 Dataset Ready!")
    print(f"Total Train Images: {total_imgs}")
    print(f"Explicit Background Negative Images: {empty_lbls}")
    print("=" * 60)

if __name__ == "__main__":
    main()
