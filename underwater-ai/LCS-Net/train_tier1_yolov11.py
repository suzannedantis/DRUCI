"""
Tier 1: YOLOv11 Training & Evaluation on Balanced Dataset.

Hyperparameter highlights:
- Data: D:/Major Project/underwater-ai/LCS-Net/coral_health_tier1.yaml
- STRICT ZERO HUE SHIFT: hsv_h=0.0 (prevents color-gamut degradation of bleached coral)
- Mild saturation/brightness: hsv_s=0.2, hsv_v=0.2
- Balanced data: 4,959 training images with 1,661 bleached coral instances (10x boost)
- Post-training validation: Evaluates on CPU (device='cpu', workers=0) to bypass the Windows CUDA NMS bug.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision

# Monkey-patch torchvision.ops.nms to automatically fallback to CPU for tensors on CUDA
# if torchvision CUDA NMS binary kernels are missing on Windows.
_orig_nms = torchvision.ops.nms

def _safe_nms(boxes, scores, iou_threshold):
    if boxes.is_cuda:
        return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
    return _orig_nms(boxes, scores, iou_threshold)

torchvision.ops.nms = _safe_nms

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv11 on Tier 1 Balanced Coral Dataset")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--device", type=str, default="0", help="Training device (default: 0)")
    parser.add_argument("--pretrained", type=str, default="yolo11n.pt", help="Pretrained model weights")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 72)
    print("      TIER 1: YOLOV11 TRAINING ON BALANCED CORAL DATASET")
    print("=" * 72)

    lcs_root = Path(__file__).parent.resolve()
    data_yaml = lcs_root / "coral_health_tier1.yaml"
    project_dir = lcs_root / "runs" / "detect"
    run_name = "coral_tier1_balanced"

    if not data_yaml.exists():
        raise FileNotFoundError(f"Data config not found: {data_yaml}")

    # Check for pretrained weights (fall back to CycleGAN folder if needed)
    pretrained_path = Path(args.pretrained)
    if not pretrained_path.exists():
        fallback = Path(r"D:\Major Project\underwater-ai\CycleGAN-yolov11\yolo11n.pt")
        if fallback.exists():
            pretrained_path = fallback

    print(f"Dataset YAML:        {data_yaml}")
    print(f"Pretrained Weights:  {pretrained_path}")
    print(f"Epochs:              {args.epochs}")
    print(f"Batch Size:          {args.batch}")
    print(f"Image Size:          {args.imgsz}")
    print(f"Training Device:     {args.device}")
    print(f"Output Directory:    {project_dir / run_name}")
    print("Strict Constraint:   hsv_h = 0.0 (ZERO hue jitter)")
    print("=" * 72)

    # Initialize model
    model = YOLO(str(pretrained_path))

    # Train model with Tier 1 constraints
    print("\nStarting YOLOv11 training...")
    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        # DATA FIX CONSTRAINTS (TIER 1)
        hsv_h=0.0,       # STRICT: Zero hue augmentation! Preserves bleached coral color signal.
        hsv_s=0.2,       # Mild saturation jitter
        hsv_v=0.2,       # Mild brightness jitter
        degrees=10.0,    # Mild rotation
        translate=0.1,   # Mild translation
        scale=0.2,       # Mild scale jitter
        fliplr=0.5,      # Horizontal flip
        flipud=0.5,      # Vertical flip
        mosaic=0.5,      # Reduced mosaic to preserve natural context
        mixup=0.1,       # Gentle mixup
        val=True,
        save=True,
        plots=True,
        verbose=True,
        workers=0,
    )

    best_weights = project_dir / run_name / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = project_dir / run_name / "weights" / "last.pt"
    print("\n" + "=" * 72)
    print(f"Training Complete! Selected weights: {best_weights}")
    print("=" * 72)

    # Post-training Evaluation on Valid split using CPU (bypasses torchvision CUDA NMS kernel limitation)
    print("\n[Evaluation] Running validation on CPU to ensure robust metrics calculation...")
    val_model = YOLO(str(best_weights))
    metrics = val_model.val(
        data=str(data_yaml),
        split="val",
        batch=args.batch,
        imgsz=args.imgsz,
        device="cpu",
        workers=0,
        plots=True,
        project=str(project_dir),
        name=f"{run_name}_val_cpu",
        exist_ok=True,
    )

    # Extract Metrics
    names = metrics.names
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    per_class_map50 = metrics.box.ap50
    per_class_map = metrics.box.ap

    print("\n" + "=" * 72)
    print("               TIER 1 VALIDATION RESULTS")
    print("=" * 72)
    print(f"Overall Precision:   {precision * 100:6.2f}%")
    print(f"Overall Recall:      {recall * 100:6.2f}%")
    print(f"Overall mAP@50:      {map50 * 100:6.2f}%")
    print(f"Overall mAP@50:95:   {map50_95 * 100:6.2f}%")
    print("-" * 72)
    print(f"{'Class Name':<20} | {'AP@50':<12} | {'AP@50:95':<12}")
    print("-" * 72)

    class_metrics = {}
    for idx, name in names.items():
        ap50_val = float(per_class_map50[idx]) if idx < len(per_class_map50) else 0.0
        ap_val = float(per_class_map[idx]) if idx < len(per_class_map) else 0.0
        class_metrics[name] = {"AP@50": ap50_val, "AP@50:95": ap_val}
        print(f"{name:<20} | {ap50_val * 100:10.2f}% | {ap_val * 100:10.2f}%")
    print("=" * 72)

    # Confusion Matrix
    cm = metrics.confusion_matrix.matrix
    print("\nConfusion Matrix (Rows: Ground Truth, Cols: Predicted):")
    header = "GT \\ Pred".ljust(18) + "".join([f"{names[i][:12]:>14}" for i in range(len(names))]) + f"{'background':>14}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    cm_dict = {}
    for i, row in enumerate(cm):
        row_name = names[i] if i < len(names) else "background"
        row_str = f"{row_name:<18}" + "".join([f"{int(val):14d}" for val in row])
        print(row_str)
        cm_dict[row_name] = [int(v) for v in row]
    print("-" * len(header))

    # Save summary JSON
    summary = {
        "run": run_name,
        "epochs": args.epochs,
        "precision": precision,
        "recall": recall,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "per_class": class_metrics,
        "confusion_matrix": cm_dict,
        "best_weights": str(best_weights),
    }

    summary_path = project_dir / run_name / "tier1_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\nSummary metrics saved to: {summary_path}")

    # Also copy to yolo_evaluation_results
    eval_results_dir = lcs_root / "yolo_evaluation_results"
    eval_results_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_results_dir / "tier1_balanced_summary.json", "w") as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    main()
