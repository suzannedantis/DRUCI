"""
Tier 0 Diagnostic Script:
1. Count class instances per split (train, val, test) for bleached_coral, algae, healthy_coral, dead_coral.
2. Inspect bleached_coral and algae annotations.
3. Investigate the training dataset used for YOLOv11 (coral_restored_ours7) vs evaluation dataset.
"""

import os
from pathlib import Path
from collections import Counter
import yaml
import pandas as pd

CLASS_NAMES = {0: 'healthy_coral', 1: 'bleached_coral', 2: 'dead_coral', 3: 'algae'}

def analyze_dataset(ds_path):
    print(f"\n======================================================================")
    print(f" DATASET ANALYSIS: {ds_path}")
    print(f"======================================================================")
    if not ds_path.exists():
        print(f"Path does not exist: {ds_path}")
        return None

    split_stats = {}
    for split in ['train', 'valid', 'test']:
        lbl_dir = ds_path / split / 'labels'
        img_dir = ds_path / split / 'images'
        
        if not lbl_dir.exists():
            print(f" Split '{split}' labels directory not found: {lbl_dir}")
            continue

        txt_files = sorted(list(lbl_dir.glob('*.txt')))
        img_files = sorted(list(img_dir.glob('*.*'))) if img_dir.exists() else []
        
        bbox_counts = Counter()
        images_with_cls = Counter()
        total_bboxes = 0
        
        # Details on bleached and algae
        bleached_details = []
        algae_details = []

        for tf in txt_files:
            cls_in_file = set()
            lines = tf.read_text(encoding='utf-8', errors='ignore').strip().splitlines()
            for line in lines:
                parts = line.strip().split()
                if not parts: continue
                cid = int(float(parts[0]))
                bbox_counts[cid] += 1
                cls_in_file.add(cid)
                total_bboxes += 1
                
                if cid == 1:
                    bleached_details.append((tf.name, parts[1:]))
                elif cid == 3:
                    algae_details.append((tf.name, parts[1:]))
                    
            for cid in cls_in_file:
                images_with_cls[cid] += 1

        split_stats[split] = {
            'images': len(img_files),
            'labels': len(txt_files),
            'total_bboxes': total_bboxes,
            'class_counts': bbox_counts,
            'images_with_cls': images_with_cls,
            'bleached_sample': bleached_details[:5],
            'algae_sample': algae_details[:5],
        }

        print(f"\nSplit: [{split.upper()}]  ({len(img_files)} images, {len(txt_files)} label files, {total_bboxes} bboxes)")
        print(f" {'Class ID':<10} | {'Class Name':<16} | {'Instances':<10} | {'Images':<10} | {'Instance %':<10}")
        print(" " + "-" * 65)
        for cid in range(4):
            cname = CLASS_NAMES.get(cid, f'class_{cid}')
            cnt = bbox_counts[cid]
            img_cnt = images_with_cls[cid]
            pct = (cnt / total_bboxes * 100) if total_bboxes > 0 else 0
            print(f" {cid:<10} | {cname:<16} | {cnt:<10} | {img_cnt:<10} | {pct:<10.2f}%")

    return split_stats


def check_training_provenance():
    print(f"\n======================================================================")
    print(f" TRAINING PROVENANCE ANALYSIS: coral_restored_ours7")
    print(f"======================================================================")
    run_dir = Path(r"D:\Major Project\underwater-ai\CycleGAN-yolov11\runs\detect\coral_restored_ours7")
    args_file = run_dir / "args.yaml"
    if args_file.exists():
        with open(args_file) as f:
            args = yaml.safe_load(f)
        print("Model configuration used in coral_restored_ours7:")
        print(f"  * data:        {args.get('data')}")
        print(f"  * epochs:      {args.get('epochs')}")
        print(f"  * imgsz:       {args.get('imgsz')}")
        print(f"  * model:       {args.get('model')}")
        print(f"  * optimizer:   {args.get('optimizer')}")
        print(f"  * fl_gamma:    {args.get('fl_gamma')}")
        print(f"  * hsv_h:       {args.get('hsv_h')} (Hue augmentation)")
        print(f"  * hsv_s:       {args.get('hsv_s')} (Saturation augmentation)")
        print(f"  * hsv_v:       {args.get('hsv_v')} (Value/brightness augmentation)")
        print(f"  * degrees:     {args.get('degrees')}")
        print(f"  * translate:   {args.get('translate')}")
        print(f"  * scale:       {args.get('scale')}")
        print(f"  * fliplr:      {args.get('fliplr')}")
        print(f"  * mosaic:      {args.get('mosaic')}")
        print(f"  * mixup:       {args.get('mixup')}")
        print(f"  * copy_paste:  {args.get('copy_paste')}")
    
    # Check the data config that was referenced:
    data_config_path = Path(r"D:\Major Project\underwater-ai\CycleGAN-yolov11") / args.get('data', '')
    if data_config_path.exists():
        print(f"\nContents of {data_config_path}:")
        print(data_config_path.read_text().strip())
    else:
        print(f"\nData config not found at: {data_config_path}")

    # Check results.csv to see training progression
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        print(f"\nTraining Results Progression (Total Epochs: {len(df)}):")
        first_epoch = df.iloc[0]
        best_epoch_idx = df['metrics/mAP50(B)'].idxmax()
        best_epoch = df.iloc[best_epoch_idx]
        last_epoch = df.iloc[-1]
        
        print(f"  * Epoch 1:    P={first_epoch.get('metrics/precision(B)', 0):.4f}, R={first_epoch.get('metrics/recall(B)', 0):.4f}, mAP50={first_epoch.get('metrics/mAP50(B)', 0):.4f}")
        print(f"  * Best Epoch ({best_epoch_idx+1}): P={best_epoch.get('metrics/precision(B)', 0):.4f}, R={best_epoch.get('metrics/recall(B)', 0):.4f}, mAP50={best_epoch.get('metrics/mAP50(B)', 0):.4f}")
        print(f"  * Last Epoch ({len(df)}): P={last_epoch.get('metrics/precision(B)', 0):.4f}, R={last_epoch.get('metrics/recall(B)', 0):.4f}, mAP50={last_epoch.get('metrics/mAP50(B)', 0):.4f}")


if __name__ == "__main__":
    # 1. Analyze raw dataset
    analyze_dataset(Path(r"D:\Major Project\project_root\datasets\raw\coral-roboflow"))
    # 2. Analyze CoralHealth_restored
    analyze_dataset(Path(r"D:\Major Project\project_root\datasets\raw\coral-roboflow\CoralHealth_restored"))
    # 3. Analyze training provenance
    check_training_provenance()
