"""
Slicing Aided Hyper Inference (SAHI) & Per-Class Calibrated Thresholding Engine
Evaluates YOLO11-P2-CBAM / Tier 4 models on LCS-Net restored coral images.
Compares 4 modes:
  1. Standard Full-Frame (conf=0.25)
  2. Calibrated Full-Frame (per-class optimal F1 thresholds)
  3. Standard SAHI Sliced (conf=0.25)
  4. Calibrated SAHI Sliced (SAHI + per-class optimal F1 thresholds)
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

# Register custom CBAM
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

def slice_image(image, slice_size=320, stride=240):
    """
    Slices an image into overlapping patches with bounding coordinates (x1, y1, x2, y2).
    """
    h, w = image.shape[:2]
    slices = []
    
    # Generate grid coordinates
    y_steps = list(range(0, max(1, h - slice_size + 1), stride))
    if y_steps[-1] + slice_size < h:
        y_steps.append(h - slice_size)
    if not y_steps:
        y_steps = [0]

    x_steps = list(range(0, max(1, w - slice_size + 1), stride))
    if x_steps[-1] + slice_size < w:
        x_steps.append(w - slice_size)
    if not x_steps:
        x_steps = [0]

    for y1 in y_steps:
        for x1 in x_steps:
            x2 = min(w, x1 + slice_size)
            y2 = min(h, y1 + slice_size)
            actual_x1 = max(0, x2 - slice_size)
            actual_y1 = max(0, y2 - slice_size)
            patch = image[actual_y1:y2, actual_x1:x2]
            slices.append((patch, (actual_x1, actual_y1, x2, y2)))
            
    return slices

def compute_iou(box1, box2):
    # box format: [x1, y1, x2, y2]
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
    """
    Loads all YOLO ground truth annotations: dict {stem: list of (cls_id, [x1, y1, x2, y2])}
    """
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

def run_inference_on_dataset(model, images_dir, use_sahi=False, slice_size=320, stride=240, device="0"):
    """
    Runs inference on all images in images_dir.
    Returns: dict {stem: list of (cls_id, conf, [x1, y1, x2, y2])}
    """
    results_dict = {}
    image_paths = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    total = len(image_paths)

    for idx, img_p in enumerate(image_paths):
        stem = img_p.stem
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]

        all_boxes = []
        all_scores = []
        all_classes = []

        if not use_sahi:
            # Standard Full-Frame Inference with low threshold to enable post-hoc calibration
            preds = model(img, conf=0.02, device=device, verbose=False)[0]
            if preds.boxes is not None and len(preds.boxes) > 0:
                boxes = preds.boxes.xyxy.cpu().numpy()
                scores = preds.boxes.conf.cpu().numpy()
                clss = preds.boxes.cls.cpu().numpy().astype(int)
                for b, s, c in zip(boxes, scores, clss):
                    all_boxes.append(b)
                    all_scores.append(float(s))
                    all_classes.append(int(c))
        else:
            # 1. Full-frame context prediction
            full_preds = model(img, conf=0.02, device=device, verbose=False)[0]
            if full_preds.boxes is not None and len(full_preds.boxes) > 0:
                boxes = full_preds.boxes.xyxy.cpu().numpy()
                scores = full_preds.boxes.conf.cpu().numpy()
                clss = full_preds.boxes.cls.cpu().numpy().astype(int)
                for b, s, c in zip(boxes, scores, clss):
                    all_boxes.append(b)
                    all_scores.append(float(s))
                    all_classes.append(int(c))

            # 2. Sliced patch predictions
            slices = slice_image(img, slice_size=slice_size, stride=stride)
            patch_imgs = [s[0] for s in slices]
            patch_coords = [s[1] for s in slices]

            # Batched patch inference
            patch_results = model(patch_imgs, conf=0.025, device=device, verbose=False)
            for p_res, (ox1, oy1, ox2, oy2) in zip(patch_results, patch_coords):
                if p_res.boxes is not None and len(p_res.boxes) > 0:
                    p_boxes = p_res.boxes.xyxy.cpu().numpy()
                    p_scores = p_res.boxes.conf.cpu().numpy()
                    p_clss = p_res.boxes.cls.cpu().numpy().astype(int)
                    for pb, ps, pc in zip(p_boxes, p_scores, p_clss):
                        # Offset to global image space
                        global_b = [pb[0] + ox1, pb[1] + oy1, pb[2] + ox1, pb[3] + oy1]
                        all_boxes.append(global_b)
                        all_scores.append(float(ps))
                        all_classes.append(int(pc))

            # 3. Global Class-Aware NMS across all slices + full frame
            if all_boxes:
                b_tensor = torch.from_numpy(np.array(all_boxes, dtype=np.float32))
                s_tensor = torch.from_numpy(np.array(all_scores, dtype=np.float32))
                c_tensor = torch.from_numpy(np.array(all_classes, dtype=np.int64))

                keep_boxes, keep_scores, keep_classes = [], [], []
                for c_id in range(len(CLASS_NAMES)):
                    mask = (c_tensor == c_id)
                    if mask.sum() > 0:
                        sub_b = b_tensor[mask]
                        sub_s = s_tensor[mask]
                        keep_idx = _safe_nms(sub_b, sub_s, 0.45)
                        for ki in keep_idx:
                            keep_boxes.append(sub_b[ki].tolist())
                            keep_scores.append(float(sub_s[ki]))
                            keep_classes.append(c_id)
                all_boxes, all_scores, all_classes = keep_boxes, keep_scores, keep_classes

        # Store formatted list of detections
        image_preds = []
        for b, s, c in zip(all_boxes, all_scores, all_classes):
            image_preds.append((c, s, b))
        results_dict[stem] = image_preds

        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            print(f"[{'SAHI' if use_sahi else 'Full-Frame'}] Processed {idx + 1}/{total} images...")

    return results_dict

def evaluate_predictions(preds_dict, gt_dict, class_thresholds, iou_thresh=0.5):
    """
    Evaluates detections against ground truths with class-specific confidence thresholds.
    Returns per-class metrics and confusion matrix.
    """
    num_classes = len(CLASS_NAMES)
    # Confusion matrix: rows = GT (0..2, 3=background), cols = Pred (0..2, 3=background)
    confusion = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    
    tp = np.zeros(num_classes, dtype=int)
    fp = np.zeros(num_classes, dtype=int)
    fn = np.zeros(num_classes, dtype=int)
    gt_counts = np.zeros(num_classes, dtype=int)

    for stem, gts in gt_dict.items():
        preds = preds_dict.get(stem, [])
        # Filter predictions by class threshold
        filtered_preds = []
        for c, s, b in preds:
            thresh = class_thresholds[c] if isinstance(class_thresholds, (list, tuple, np.ndarray)) else class_thresholds
            if s >= thresh:
                filtered_preds.append((c, s, b))

        matched_gt = [False] * len(gts)
        matched_pred = [False] * len(filtered_preds)

        # Count ground truths
        for c_gt, _ in gts:
            gt_counts[c_gt] += 1

        # Match predictions to GT by descending confidence
        sorted_pred_indices = sorted(range(len(filtered_preds)), key=lambda i: filtered_preds[i][1], reverse=True)

        for p_idx in sorted_pred_indices:
            p_cls, p_conf, p_box = filtered_preds[p_idx]
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, (gt_cls, gt_box) in enumerate(gts):
                iou = compute_iou(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_thresh:
                gt_cls, _ = gts[best_gt_idx]
                if not matched_gt[best_gt_idx]:
                    if p_cls == gt_cls:
                        tp[p_cls] += 1
                        matched_gt[best_gt_idx] = True
                        matched_pred[p_idx] = True
                        confusion[gt_cls, p_cls] += 1
                    else:
                        # Misclassification
                        fp[p_cls] += 1
                        confusion[gt_cls, p_cls] += 1
                        matched_pred[p_idx] = True
                else:
                    # Duplicate prediction on same GT -> False positive
                    fp[p_cls] += 1
                    confusion[num_classes, p_cls] += 1
                    matched_pred[p_idx] = True
            else:
                # Background false positive
                fp[p_cls] += 1
                confusion[num_classes, p_cls] += 1
                matched_pred[p_idx] = True

        # Unmatched ground truths -> False negatives (predicted as background)
        for gt_idx, (gt_cls, _) in enumerate(gts):
            if not matched_gt[gt_idx]:
                fn[gt_cls] += 1
                confusion[gt_cls, num_classes] += 1

    # Compute metrics
    metrics = {}
    for c in range(num_classes):
        precision = tp[c] / max(1, tp[c] + fp[c])
        recall = tp[c] / max(1, tp[c] + fn[c])
        f1 = (2 * precision * recall) / max(1e-6, precision + recall)
        metrics[CLASS_NAMES[c]] = {
            "tp": int(tp[c]),
            "fp": int(fp[c]),
            "fn": int(fn[c]),
            "gt": int(gt_counts[c]),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        }

    macro_p = np.mean([metrics[c]["precision"] for c in CLASS_NAMES])
    macro_r = np.mean([metrics[c]["recall"] for c in CLASS_NAMES])
    macro_f1 = np.mean([metrics[c]["f1"] for c in CLASS_NAMES])

    metrics["overall"] = {
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "total_tp": int(tp.sum()),
        "total_fp": int(fp.sum()),
        "total_fn": int(fn.sum()),
        "confusion_matrix": confusion.tolist()
    }
    return metrics

def find_optimal_thresholds(preds_dict, gt_dict):
    """
    Finds the per-class threshold that maximizes the F1 score.
    """
    threshold_candidates = np.arange(0.02, 0.36, 0.01)
    num_classes = len(CLASS_NAMES)
    best_thresholds = [0.25] * num_classes
    best_f1s = [0.0] * num_classes

    for c in range(num_classes):
        for th in threshold_candidates:
            # Evaluate this class across images
            tp, fp, fn = 0, 0, 0
            for stem, gts in gt_dict.items():
                c_gts = [g[1] for g in gts if g[0] == c]
                c_preds = [p[2] for p in preds_dict.get(stem, []) if p[0] == c and p[1] >= th]

                matched_gt = [False] * len(c_gts)
                for pb in c_preds:
                    best_iou, best_idx = 0.0, -1
                    for gi, gb in enumerate(c_gts):
                        iou = compute_iou(pb, gb)
                        if iou > best_iou:
                            best_iou, best_idx = iou, gi
                    if best_iou >= 0.5 and not matched_gt[best_idx]:
                        tp += 1
                        matched_gt[best_idx] = True
                    else:
                        fp += 1
                fn += len(c_gts) - sum(matched_gt)

            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec) / max(1e-6, prec + rec)

            if f1 > best_f1s[c]:
                best_f1s[c] = f1
                best_thresholds[c] = float(th)

    return best_thresholds, best_f1s

def render_comparison_visualizations(model, images_dir, gt_dict, out_dir, std_th=0.25, calib_th=None, num_samples=6):
    """
    Renders side-by-side detection visuals for images containing bleached coral.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    bleached_stems = [stem for stem, gts in gt_dict.items() if any(g[0] == 1 for g in gts)]
    
    colors = {
        0: (0, 255, 0),    # Healthy: Green
        1: (0, 255, 255),  # Bleached: Yellow
        2: (0, 0, 255)     # Dead: Red
    }

    count = 0
    for stem in bleached_stems:
        img_p = images_dir / f"{stem}.jpg"
        if not img_p.exists():
            img_p = images_dir / f"{stem}.png"
            if not img_p.exists():
                continue

        orig_img = cv2.imread(str(img_p))
        if orig_img is None:
            continue

        h, w = orig_img.shape[:2]

        # 1. Ground Truth visualization
        gt_img = orig_img.copy()
        for c, b in gt_dict[stem]:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(gt_img, (x1, y1), (x2, y2), colors[c], 2)
            cv2.putText(gt_img, f"GT: {CLASS_NAMES[c][:8]}", (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[c], 1)

        # 2. Standard Full-Frame Inference
        std_img = orig_img.copy()
        std_preds = model(orig_img, conf=std_th, device="0", verbose=False)[0]
        if std_preds.boxes is not None:
            for b, s, c in zip(std_preds.boxes.xyxy.cpu().numpy(),
                               std_preds.boxes.conf.cpu().numpy(),
                               std_preds.boxes.cls.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(std_img, (x1, y1), (x2, y2), colors.get(c, (255, 255, 255)), 2)
                cv2.putText(std_img, f"{CLASS_NAMES[c][:8]} {s:.2f}", (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors.get(c, (255, 255, 255)), 1)

        # 3. SAHI + Calibrated Inference
        sahi_img = orig_img.copy()
        slices = slice_image(orig_img, slice_size=320, stride=240)
        patch_imgs = [s[0] for s in slices]
        patch_coords = [s[1] for s in slices]
        patch_results = model(patch_imgs, conf=0.005, device="0", verbose=False)
        full_res = model(orig_img, conf=0.005, device="0", verbose=False)[0]

        cand_boxes, cand_scores, cand_classes = [], [], []
        if full_res.boxes is not None:
            for b, s, c in zip(full_res.boxes.xyxy.cpu().numpy(), full_res.boxes.conf.cpu().numpy(), full_res.boxes.cls.cpu().numpy().astype(int)):
                cand_boxes.append(b)
                cand_scores.append(float(s))
                cand_classes.append(int(c))
        for p_res, (ox1, oy1, ox2, oy2) in zip(patch_results, patch_coords):
            if p_res.boxes is not None:
                for b, s, c in zip(p_res.boxes.xyxy.cpu().numpy(), p_res.boxes.conf.cpu().numpy(), p_res.boxes.cls.cpu().numpy().astype(int)):
                    cand_boxes.append([b[0] + ox1, b[1] + oy1, b[2] + ox1, b[3] + oy1])
                    cand_scores.append(float(s))
                    cand_classes.append(int(c))

        if cand_boxes:
            b_t = torch.tensor(cand_boxes, dtype=torch.float32)
            s_t = torch.tensor(cand_scores, dtype=torch.float32)
            c_t = torch.tensor(cand_classes, dtype=torch.int64)

            for c_id in range(len(CLASS_NAMES)):
                c_mask = (c_t == c_id)
                th = calib_th[c_id] if calib_th else 0.05
                c_mask = c_mask & (s_t >= th)
                if c_mask.sum() > 0:
                    sub_b = b_t[c_mask]
                    sub_s = s_t[c_mask]
                    k_idx = _safe_nms(sub_b, sub_s, 0.45)
                    for ki in k_idx:
                        x1, y1, x2, y2 = map(int, sub_b[ki].tolist())
                        score = float(sub_s[ki])
                        cv2.rectangle(sahi_img, (x1, y1), (x2, y2), colors[c_id], 2)
                        cv2.putText(sahi_img, f"{CLASS_NAMES[c_id][:8]} {score:.2f}", (x1, max(15, y1 - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[c_id], 1)

        # Concatenate side by side: [Ground Truth | Standard YOLO | SAHI + Calibrated]
        combined = np.hstack([gt_img, std_img, sahi_img])
        
        # Add column header banners
        banner = np.zeros((40, combined.shape[1], 3), dtype=np.uint8)
        col_w = w
        cv2.putText(banner, "Ground Truth", (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(banner, "Standard Full-Frame (conf=0.25)", (col_w + 20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.putText(banner, "SAHI + Calibrated Thresholds (Ours)", (col_w * 2 + 20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        final_vis = np.vstack([banner, combined])

        save_p = out_dir / f"bleached_detection_comparison_{count + 1}.jpg"
        cv2.imwrite(str(save_p), final_vis)
        count += 1
        if count >= num_samples:
            break

    print(f"[Visuals] Saved {count} side-by-side detection comparisons to: {out_dir}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate SAHI & Calibrated Thresholding")
    parser.add_argument("--weights", type=str, default="runs/detect/coral_tier4_progressive/weights/best.pt", help="Model weights")
    parser.add_argument("--data", type=str, default="coral_health_tier2.yaml", help="Dataset yaml")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--slice-size", type=int, default=320, help="SAHI slice size")
    parser.add_argument("--stride", type=int, default=240, help="SAHI slice stride")
    args = parser.parse_args()

    project_root = Path(r"D:\Major Project\project_root\datasets\processed\coral_tier2_augmented")
    val_images_dir = project_root / "valid" / "images"
    val_labels_dir = project_root / "valid" / "labels"
    out_dir = Path(r"D:\Major Project\underwater-ai\LCS-Net\runs\detect\coral_sahi_calibrated")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("      SAHI (SLICED INFERENCE) & CALIBRATED THRESHOLD BENCHMARK")
    print("=" * 75)
    print(f"Model Checkpoint:    {args.weights}")
    print(f"Validation Images:   {val_images_dir}")
    print(f"Slice Window:        {args.slice_size}x{args.slice_size} (stride: {args.stride})")
    print(f"Device:              GPU {args.device}")
    print(f"Output Directory:    {out_dir}")
    print("=" * 75 + "\n")

    # Load Model
    model = YOLO(args.weights)
    gt_dict = load_ground_truths(val_labels_dir, image_w=640, image_h=640)
    print(f"[Dataset] Loaded ground-truth annotations for {len(gt_dict)} validation images.")

    # 1. Run Standard Full-Frame Inference
    print("\n>>> Running Full-Frame Baseline Inference...")
    std_preds = run_inference_on_dataset(model, val_images_dir, use_sahi=False, device=args.device)

    # 2. Run SAHI Sliced Inference
    print("\n>>> Running SAHI Sliced Patch Inference (Zoomed 2x)...")
    sahi_preds = run_inference_on_dataset(model, val_images_dir, use_sahi=True,
                                          slice_size=args.slice_size, stride=args.stride, device=args.device)

    # 3. Optimize Per-Class Thresholds on Full-Frame
    print("\n>>> Optimizing Per-Class F1 Thresholds (Full-Frame)...")
    opt_std_th, opt_std_f1 = find_optimal_thresholds(std_preds, gt_dict)
    for c, th, f1 in zip(CLASS_NAMES, opt_std_th, opt_std_f1):
        print(f"  * {c:<16} | Optimal Conf: {th:.2f} | Peak F1: {f1*100:.2f}%")

    # 4. Optimize Per-Class Thresholds on SAHI
    print("\n>>> Optimizing Per-Class F1 Thresholds (SAHI Sliced)...")
    opt_sahi_th, opt_sahi_f1 = find_optimal_thresholds(sahi_preds, gt_dict)
    for c, th, f1 in zip(CLASS_NAMES, opt_sahi_th, opt_sahi_f1):
        print(f"  * {c:<16} | Optimal Conf: {th:.2f} | Peak F1: {f1*100:.2f}%")

    # 5. Evaluate all 4 Modes
    print("\n>>> Evaluating 4 Comparison Modes...")
    mode1 = evaluate_predictions(std_preds, gt_dict, class_thresholds=0.25)
    mode2 = evaluate_predictions(std_preds, gt_dict, class_thresholds=opt_std_th)
    mode3 = evaluate_predictions(sahi_preds, gt_dict, class_thresholds=0.25)
    mode4 = evaluate_predictions(sahi_preds, gt_dict, class_thresholds=opt_sahi_th)

    # Comparison Table
    print("\n" + "=" * 85)
    print("                          COMPARATIVE BENCHMARK MATRIX")
    print("=" * 85)
    print(f"{'Evaluation Mode':<32} | {'Bleached TP':<11} | {'Bleached Rec':<13} | {'Bleached F1':<12} | {'Macro F1':<10}")
    print("-" * 85)
    modes = [
        ("1. Standard Full-Frame (0.25)", mode1),
        ("2. Calibrated Full-Frame", mode2),
        ("3. Standard SAHI Sliced (0.25)", mode3),
        ("4. SAHI + Calibrated (Ours)", mode4)
    ]
    for name, res in modes:
        b_tp = res["bleached_coral"]["tp"]
        b_rec = res["bleached_coral"]["recall"] * 100
        b_f1 = res["bleached_coral"]["f1"] * 100
        m_f1 = res["overall"]["macro_f1"] * 100
        print(f"{name:<32} | {b_tp:>11} | {b_rec:>11.2f}% | {b_f1:>10.2f}% | {m_f1:>8.2f}%")
    print("=" * 85)

    # Detailed Per-Class Breakdown for Best Mode (Mode 4)
    print("\n" + "=" * 75)
    print("           DETAILED METRICS: MODE 4 (SAHI + CALIBRATED)")
    print("=" * 75)
    print(f"{'Class Name':<16} | {'Threshold':<10} | {'TP':<5} | {'FP':<5} | {'FN':<5} | {'Prec':<8} | {'Rec':<8} | {'F1':<8}")
    print("-" * 75)
    for c_idx, c_name in enumerate(CLASS_NAMES):
        m = mode4[c_name]
        th = opt_sahi_th[c_idx]
        print(f"{c_name:<16} | {th:>9.2f}  | {m['tp']:>5} | {m['fp']:>5} | {m['fn']:>5} | {m['precision']*100:>6.1f}% | {m['recall']*100:>6.1f}% | {m['f1']*100:>6.1f}%")
    print("=" * 75)

    print("\nConfusion Matrix Mode 4 (Rows: GT, Cols: Pred):")
    labels = CLASS_NAMES + ["background"]
    gt_header = "GT \\ Pred"
    header = f"{gt_header:<16}" + "".join([f"{l[:10]:>12}" for l in labels])
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for i, row in enumerate(mode4["overall"]["confusion_matrix"]):
        row_name = labels[i]
        print(f"{row_name:<16}" + "".join([f"{int(x):>12}" for x in row]))
    print("-" * len(header))

    # Save summary JSON
    summary_report = {
        "optimal_thresholds_fullframe": {CLASS_NAMES[i]: opt_std_th[i] for i in range(len(CLASS_NAMES))},
        "optimal_thresholds_sahi": {CLASS_NAMES[i]: opt_sahi_th[i] for i in range(len(CLASS_NAMES))},
        "mode1_standard_fullframe": mode1,
        "mode2_calibrated_fullframe": mode2,
        "mode3_standard_sahi": mode3,
        "mode4_sahi_calibrated": mode4
    }
    json_path = out_dir / "sahi_calibrated_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\n[Summary] JSON report saved to: {json_path}")

    # Render Visualizations
    render_comparison_visualizations(model, val_images_dir, gt_dict, out_dir / "visualizations",
                                     std_th=0.25, calib_th=opt_sahi_th, num_samples=6)

if __name__ == "__main__":
    main()
