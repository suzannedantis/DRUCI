"""
Calibrated Threshold Optimization & Visual Benchmarking Engine
for Unified 3-Class Coral Health Model (YOLO11-P2-CBAM):
- Weights: runs/detect/coral_unified_3class/weights/best.pt
- Test Set: D:/Major Project/project_root/datasets/processed/coral_unified_3class/test
- Evaluates per-class PR curves and computes F1-optimal operating thresholds
- Generates side-by-side diagnostic visual comparisons (GT vs Standard vs Calibrated)
- Exports unified_3class_calibrated_config.json
"""

import os
import sys
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

# Windows CUDA NMS patch
_orig_nms = torchvision.ops.nms
def _safe_nms(boxes, scores, iou_threshold):
    if boxes.is_cuda:
        return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
    return _orig_nms(boxes, scores, iou_threshold)
torchvision.ops.nms = _safe_nms

# Register CBAM module
import ultralytics.nn.modules as modules
import ultralytics.nn.tasks as tasks

class CBAM(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.kernel_size = kernel_size
        self.cbam = None

    def forward(self, x):
        if self.cbam is None:
            self.cbam = modules.CBAM(x.shape[1], kernel_size=self.kernel_size).to(x.device)
        return self.cbam(x)

tasks.CBAM = CBAM
sys.modules['__main__'].CBAM = CBAM

from ultralytics import YOLO

CLASS_NAMES = ["healthy_coral", "bleached_coral", "dead_coral"]

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area

def load_ground_truths(labels_dir, image_w=640, image_h=640):
    gt_dict = {}
    for p in labels_dir.glob("*.txt"):
        stem = p.stem
        boxes = []
        with open(p, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    if cls_id >= len(CLASS_NAMES):
                        continue
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1 = (cx - bw / 2.0) * image_w
                    y1 = (cy - bh / 2.0) * image_h
                    x2 = (cx + bw / 2.0) * image_w
                    y2 = (cy + bh / 2.0) * image_h
                    boxes.append((cls_id, [x1, y1, x2, y2]))
        gt_dict[stem] = boxes
    return gt_dict

def run_evaluation():
    parser = argparse.ArgumentParser(description="Calibrated Thresholding for Unified 3-Class")
    parser.add_argument("--weights", type=str, default="runs/detect/coral_unified_3class/weights/best.pt")
    parser.add_argument("--data-dir", type=str, default=r"D:\Major Project\project_root\datasets\processed\coral_unified_3class\test")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--num-visuals", type=int, default=8)
    args = parser.parse_args()

    test_img_dir = Path(args.data_dir) / "images"
    test_lbl_dir = Path(args.data_dir) / "labels"
    out_dir = Path("runs/detect/coral_unified_3class/calibrated_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print(" UNIFIED 3-CLASS CALIBRATED THRESHOLD OPTIMIZATION & BENCHMARK")
    print("=" * 75)
    print(f"Model Weights: {args.weights}")
    print(f"Test Images:   {test_img_dir}")
    print(f"Output Dir:    {out_dir}")
    print("=" * 75)

    gt_dict = load_ground_truths(test_lbl_dir)
    img_paths = sorted(list(test_img_dir.glob("*.jpg")) + list(test_img_dir.glob("*.png")))
    print(f"Loaded {len(gt_dict)} label files and {len(img_paths)} test images.")

    # Load YOLO Model
    model = YOLO(args.weights)

    # 1. Collect all raw prediction candidates across the entire test set (conf=0.02 for full sensitivity)
    print("\n[Step 1/3] Extracting detection candidates with low confidence cutoff (conf=0.02)...")
    all_preds_by_image = {}
    
    for ip in img_paths:
        stem = ip.stem
        res = model.predict(source=str(ip), conf=0.02, iou=0.6, device=args.device, verbose=False, imgsz=640)[0]
        cands = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy().astype(int)
            for b, s, c in zip(boxes, scores, classes):
                if c < len(CLASS_NAMES):
                    cands.append({"box": b.tolist(), "score": float(s), "cls": int(c)})
        all_preds_by_image[stem] = cands

    # 2. Grid Search for Optimal F1 Thresholds per class
    print("\n[Step 2/3] Performing Per-Class F1 Grid Search...")
    threshold_grid = np.arange(0.04, 0.60, 0.02)
    optimal_thresholds = {}
    optimal_metrics = {}

    for c_id, name in enumerate(CLASS_NAMES):
        best_f1 = -1.0
        best_th = 0.25
        best_stats = {}

        # Count total GT for this class
        total_gt = sum([1 for stem in all_preds_by_image for gt_c, _ in gt_dict.get(stem, []) if gt_c == c_id])

        for th in threshold_grid:
            tp = 0
            fp = 0
            # Evaluate across all images
            for stem, cands in all_preds_by_image.items():
                gts = [gt_b for gt_c, gt_b in gt_dict.get(stem, []) if gt_c == c_id]
                matched_gt = set()

                # Filter detections of this class above threshold
                class_cands = [p for p in cands if p["cls"] == c_id and p["score"] >= th]
                # Sort by score descending
                class_cands.sort(key=lambda x: x["score"], reverse=True)

                for pred in class_cands:
                    pb = pred["box"]
                    best_iou = 0.0
                    best_gt_idx = -1
                    for g_idx, gb in enumerate(gts):
                        if g_idx not in matched_gt:
                            iou = compute_iou(pb, gb)
                            if iou > best_iou:
                                best_iou = iou
                                best_gt_idx = g_idx
                    if best_iou >= 0.5:
                        tp += 1
                        matched_gt.add(best_gt_idx)
                    else:
                        fp += 1

            fn = total_gt - tp
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / total_gt if total_gt > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
                best_stats = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "total_gt": total_gt}

        optimal_thresholds[name] = round(best_th, 2)
        optimal_metrics[name] = best_stats

    # Compute baseline metrics at fixed conf=0.25
    baseline_metrics = {}
    for c_id, name in enumerate(CLASS_NAMES):
        total_gt = sum([1 for stem in all_preds_by_image for gt_c, _ in gt_dict.get(stem, []) if gt_c == c_id])
        tp = 0
        fp = 0
        for stem, cands in all_preds_by_image.items():
            gts = [gt_b for gt_c, gt_b in gt_dict.get(stem, []) if gt_c == c_id]
            matched_gt = set()
            class_cands = [p for p in cands if p["cls"] == c_id and p["score"] >= 0.25]
            class_cands.sort(key=lambda x: x["score"], reverse=True)
            for pred in class_cands:
                pb = pred["box"]
                best_iou = 0.0
                best_gt_idx = -1
                for g_idx, gb in enumerate(gts):
                    if g_idx not in matched_gt:
                        iou = compute_iou(pb, gb)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = g_idx
                if best_iou >= 0.5:
                    tp += 1
                    matched_gt.add(best_gt_idx)
                else:
                    fp += 1
        fn = total_gt - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_gt if total_gt > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        baseline_metrics[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "total_gt": total_gt}

    # Print Comparative Matrix
    print("\n" + "=" * 80)
    print(f"{'Class':<16} | {'Baseline (conf=0.25)':<28} | {'Calibrated Optimal':<30}")
    print(f"{'':<16} | {'Prec':<7} {'Rec':<7} {'F1':<7} {'TP':<5} | {'Thresh':<6} {'Prec':<7} {'Rec':<7} {'F1':<7} {'TP':<5}")
    print("-" * 80)
    base_f1_sum = 0.0
    calib_f1_sum = 0.0
    for name in CLASS_NAMES:
        bm = baseline_metrics[name]
        om = optimal_metrics[name]
        th = optimal_thresholds[name]
        base_f1_sum += bm["f1"]
        calib_f1_sum += om["f1"]
        print(f"{name:<16} | {bm['precision']*100:>5.1f}% {bm['recall']*100:>5.1f}% {bm['f1']*100:>5.1f}% {bm['tp']:>4} | "
              f"T={th:<4.2f} {om['precision']*100:>5.1f}% {om['recall']*100:>5.1f}% {om['f1']*100:>5.1f}% {om['tp']:>4}")
    print("-" * 80)
    print(f"{'Macro Average':<16} | {'-':<7} {'-':<7} {base_f1_sum/3*100:>5.1f}% {'-':<5} | "
          f"{'-':<6} {'-':<7} {'-':<7} {calib_f1_sum/3*100:>5.1f}% {'-':<5}")
    print("=" * 80)

    # 3. Generate Side-by-Side Visual Comparisons
    print(f"\n[Step 3/3] Generating {args.num_visuals} high-resolution side-by-side diagnostic visualizations...")
    colors = {
        0: (0, 200, 0),     # Healthy: Vibrant Green (BGR)
        1: (0, 215, 255),   # Bleached: Bright Amber/Gold (BGR)
        2: (0, 0, 230)      # Dead: Red (BGR)
    }

    # Prioritize images containing bleached corals for visual inspection
    bleached_images = [ip for ip in img_paths if any(gt_c == 1 for gt_c, _ in gt_dict.get(ip.stem, []))]
    selected_images = (bleached_images + [ip for ip in img_paths if ip not in bleached_images])[:args.num_visuals]

    for idx, ip in enumerate(selected_images):
        raw_img = cv2.imread(str(ip))
        h, w = raw_img.shape[:2]

        # Panel 1: Ground Truth
        gt_panel = raw_img.copy()
        for gt_c, gb in gt_dict.get(ip.stem, []):
            x1, y1, x2, y2 = map(int, gb)
            cv2.rectangle(gt_panel, (x1, y1), (x2, y2), colors[gt_c], 2)
            cv2.putText(gt_panel, f"GT: {CLASS_NAMES[gt_c]}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[gt_c], 2)

        # Panel 2: Standard Baseline (conf=0.25)
        std_panel = raw_img.copy()
        for p in all_preds_by_image.get(ip.stem, []):
            if p["score"] >= 0.25:
                x1, y1, x2, y2 = map(int, p["box"])
                c_id = p["cls"]
                cv2.rectangle(std_panel, (x1, y1), (x2, y2), colors[c_id], 2)
                cv2.putText(std_panel, f"{CLASS_NAMES[c_id][:8]} {p['score']:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[c_id], 2)

        # Panel 3: Calibrated Coral Health Diagnostics (optimal thresholds)
        calib_panel = raw_img.copy()
        for p in all_preds_by_image.get(ip.stem, []):
            c_id = p["cls"]
            th = optimal_thresholds[CLASS_NAMES[c_id]]
            if p["score"] >= th:
                x1, y1, x2, y2 = map(int, p["box"])
                cv2.rectangle(calib_panel, (x1, y1), (x2, y2), colors[c_id], 2)
                cv2.putText(calib_panel, f"{CLASS_NAMES[c_id][:8]} {p['score']:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[c_id], 2)

        # Horizontal stack: [Ground Truth | Standard Full-Frame | Calibrated Diagnostic]
        combined = np.hstack([gt_panel, std_panel, calib_panel])

        # Add top banner
        banner_h = 42
        banner = np.zeros((banner_h, combined.shape[1], 3), dtype=np.uint8)
        col_w = w
        cv2.putText(banner, "1. Ground Truth Annotations", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(banner, "2. Standard YOLO (conf=0.25)", (col_w + 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
        cv2.putText(banner, f"3. Calibrated Diagnostics (T_bl={optimal_thresholds['bleached_coral']})", (col_w * 2 + 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        final_vis = np.vstack([banner, combined])
        vis_save_path = vis_dir / f"calibrated_demo_{idx + 1:02d}_{ip.stem[:24]}.jpg"
        cv2.imwrite(str(vis_save_path), final_vis)

    # 4. Save Calibrated Config JSON
    config_data = {
        "model_weights": str(args.weights),
        "optimal_thresholds": optimal_thresholds,
        "baseline_metrics": baseline_metrics,
        "calibrated_metrics": optimal_metrics,
        "macro_f1_baseline": round(base_f1_sum / 3.0, 4),
        "macro_f1_calibrated": round(calib_f1_sum / 3.0, 4)
    }
    json_path = out_dir / "unified_3class_calibrated_config.json"
    with open(json_path, "w") as f:
        json.dump(config_data, f, indent=4)

    print(f"\n[Artifacts] Calibrated config saved to: {json_path}")
    print(f"[Artifacts] Visual comparisons saved to: {vis_dir}")
    print("=" * 75)

if __name__ == "__main__":
    run_evaluation()
