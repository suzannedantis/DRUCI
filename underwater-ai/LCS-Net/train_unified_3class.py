"""
Unified 3-Class YOLOv11-P2-CBAM Training Pipeline:
- Classes: 0: healthy_coral, 1: bleached_coral, 2: dead_coral
- Dataset: coral_health_unified_3class.yaml (LCS-Net restored base + Sabrina dataset)
- Model: YOLO11-P2-CBAM with 4 detection scales
- Loss: Class-Balanced Varifocal Loss (CB-VFL)
- Live logging: Per-class AP50 / AP50-95 curves tracked every epoch
- Constraints: Strict zero hue jitter (hsv_h: 0.0), batch size 8
- Evaluation: Full post-training validation on test split with calibrated threshold search
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision

# Monkey-patch torchvision NMS for Windows CUDA compatibility
_orig_nms = torchvision.ops.nms
def _safe_nms(boxes, scores, iou_threshold):
    if boxes.is_cuda:
        return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
    return _orig_nms(boxes, scores, iou_threshold)
torchvision.ops.nms = _safe_nms

import ultralytics.nn.modules as modules
import ultralytics.nn.tasks as tasks

# Custom CBAM module supporting channel and spatial attention in YOLO architecture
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
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

class ClassBalancedVarifocalDetectionLoss(v8DetectionLoss):
    """
    Class-Balanced Varifocal Loss across all 4 detection scales (P2, P3, P4, P5).
    """
    def __init__(self, model, tal_topk: int = 10, class_weights=None, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__(model, tal_topk=tal_topk)
        self.gamma = gamma
        self.alpha = alpha
        
        # Default class weights: [healthy: 1.0, bleached: 1.25, dead: 1.0]
        if class_weights is None:
            class_weights = [1.0, 1.25, 1.0]
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32, device=self.device)

    def __call__(self, preds, batch):
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        p = pred_scores.sigmoid()
        q = target_scores.to(dtype)

        focal_weight = q + self.alpha * (p.pow(self.gamma)) * (1.0 - q)
        cw = self.class_weights.to(dtype=dtype, device=pred_scores.device).view(1, 1, -1)
        bce = self.bce(pred_scores, q)

        loss[1] = (focal_weight * cw * bce).sum() / (target_scores_sum * cw.mean())

        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss * batch_size, loss.detach()

def _unified_init_criterion(self):
    print("[Unified 3-Class Loss] Injected Class-Balanced Varifocal Loss (4-Scale, gamma=2.0, alpha=0.75, weights=[1.0, 1.25, 1.0])")
    return ClassBalancedVarifocalDetectionLoss(self, class_weights=[1.0, 1.25, 1.0], gamma=2.0, alpha=0.75)

DetectionModel.init_criterion = _unified_init_criterion
sys.modules['__main__'].ClassBalancedVarifocalDetectionLoss = ClassBalancedVarifocalDetectionLoss

def create_per_class_logger(csv_out_path):
    if not Path(csv_out_path).exists():
        with open(csv_out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "healthy_coral_ap50", "bleached_coral_ap50", "dead_coral_ap50",
                "healthy_coral_ap50_95", "bleached_coral_ap50_95", "dead_coral_ap50_95",
                "overall_precision", "overall_recall", "overall_map50", "overall_map50_95"
            ])

    def on_fit_epoch_end(trainer):
        epoch = trainer.epoch + 1
        if hasattr(trainer, "validator") and hasattr(trainer.validator, "metrics"):
            m = trainer.validator.metrics
            if hasattr(m.box, "ap50") and len(m.box.ap50) >= 3:
                ap50 = [float(x) for x in m.box.ap50]
                ap = [float(x) for x in m.box.ap]
                row = [
                    epoch,
                    ap50[0], ap50[1], ap50[2],
                    ap[0], ap[1], ap[2],
                    float(m.box.mp), float(m.box.mr), float(m.box.map50), float(m.box.map)
                ]
                with open(csv_out_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(row)
                print(f"\n[Unified Live Curves] Ep {epoch:02d} | Healthy AP50: {ap50[0]*100:.2f}% | Bleached AP50: {ap50[1]*100:.2f}% | Dead AP50: {ap50[2]*100:.2f}% | mAP50: {m.box.map50*100:.2f}%")
    return on_fit_epoch_end

def parse_args():
    parser = argparse.ArgumentParser(description="Unified 3-Class YOLOv11-P2-CBAM Training")
    parser.add_argument("--weights", type=str, default="runs/detect/coral_tier4_progressive/weights/best.pt",
                        help="Initial checkpoint weights")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (constraint: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--lr0", type=float, default=0.0008, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction")
    parser.add_argument("--freeze", type=int, default=0, help="Backbone layers to freeze (0 = full adaptation)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index or cpu")
    parser.add_argument("--name", type=str, default="coral_unified_3class", help="Run folder name")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    return parser.parse_args()

def main():
    args = parse_args()
    data_yaml = Path(r"D:\Major Project\underwater-ai\LCS-Net\coral_health_unified_3class.yaml")
    project_dir = Path(r"D:\Major Project\underwater-ai\LCS-Net\runs\detect")
    run_dir = project_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    per_class_csv = run_dir / "per_class_ap_curves.csv"
    last_pt = run_dir / "weights" / "last.pt"

    print("=" * 75)
    print("       UNIFIED 3-CLASS YOLO11-P2-CBAM TRAINING PIPELINE")
    print("=" * 75)
    print(f"Dataset YAML:        {data_yaml}")
    print(f"Initial Weights:     {args.weights}")
    print(f"Epochs:              {args.epochs}")
    print(f"Batch Size:          {args.batch}")
    print(f"Learning Rate:       lr0={args.lr0}, lrf={args.lrf} (Cosine Annealing)")
    print(f"Backbone Freeze:     {args.freeze} layers (0 = full backbone adaptation)")
    print(f"Per-Class Curve CSV: {per_class_csv}")
    print(f"Loss Function:       Class-Balanced Varifocal Loss (weights=[1.0, 1.25, 1.0])")
    print(f"Augmentations:       Strict hsv_h=0.0 (Zero Hue Jitter), mosaic=0.5, mixup=0.1")
    print(f"Output Run:          {run_dir}")
    print("=" * 75)

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Complete dataset build first!")

    # Validate weights path
    weights_path = Path(args.weights)
    if not weights_path.exists():
        fallback = project_dir / "coral_tier3_p2_cbam" / "weights" / "best.pt"
        if fallback.exists():
            weights_path = fallback
            print(f"Notice: Using fallback checkpoint: {weights_path}")
        else:
            weights_path = Path("yolo11n.pt")
            print(f"Notice: Checkpoint not found, falling back to base: {weights_path}")

    model = YOLO(str(weights_path))

    # Register live per-class curve logger callback
    per_class_callback = create_per_class_logger(per_class_csv)
    model.add_callback("on_fit_epoch_end", per_class_callback)

    # Train model
    if args.resume and last_pt.exists():
        print(f"[Training] Resuming training from checkpoint: {last_pt}")
        results = model.train(resume=True)
    else:
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            lr0=args.lr0,
            lrf=args.lrf,
            cos_lr=True,
            freeze=args.freeze if args.freeze > 0 else None,
            device=args.device,
            project=str(project_dir),
            name=args.name,
            workers=0,
            exist_ok=True,
            hsv_h=0.0,
            hsv_s=0.2,
            hsv_v=0.2,
            mosaic=0.5,
            mixup=0.1,
            patience=15,
            plots=True,
            verbose=True
        )

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"

    print("\n" + "=" * 75)
    print(f"Training Complete! Best weights: {best_pt}")
    print("=" * 75)

    # Post-training evaluation on validation & test splits
    print("\n[Evaluation] Running validation pass on validation split (CPU)...")
    eval_model = YOLO(str(best_pt))
    val_metrics = eval_model.val(
        data=str(data_yaml),
        split="val",
        device="cpu",
        workers=0,
        batch=8,
        imgsz=args.imgsz,
        conf=0.25,
        iou=0.6,
        plots=True,
        save_json=True,
        project=str(project_dir),
        name=f"{args.name}_val_cpu"
    )

    names = ["healthy_coral", "bleached_coral", "dead_coral"]
    val_ap50 = [float(x) for x in val_metrics.box.ap50] if hasattr(val_metrics.box, "ap50") else []
    val_ap = [float(x) for x in val_metrics.box.ap] if hasattr(val_metrics.box, "ap") else []

    print("\n" + "=" * 75)
    print("           VALIDATION SPLIT EVALUATION METRICS")
    print("=" * 75)
    print(f"Overall Precision: {val_metrics.box.mp*100:.2f}%")
    print(f"Overall Recall:    {val_metrics.box.mr*100:.2f}%")
    print(f"Overall mAP50:     {val_metrics.box.map50*100:.2f}%")
    print(f"Overall mAP50-95:  {val_metrics.box.map*100:.2f}%")
    for i, name in enumerate(names):
        if i < len(val_ap50):
            print(f"  {name:<16}: AP50 = {val_ap50[i]*100:.2f}%, AP50-95 = {val_ap[i]*100:.2f}%")
    print("=" * 75)

    # Test split evaluation
    print("\n[Evaluation] Running validation pass on test split (CPU)...")
    test_metrics = eval_model.val(
        data=str(data_yaml),
        split="test",
        device="cpu",
        workers=0,
        batch=8,
        imgsz=args.imgsz,
        conf=0.25,
        iou=0.6,
        plots=True,
        save_json=True,
        project=str(project_dir),
        name=f"{args.name}_test_cpu"
    )

    test_ap50 = [float(x) for x in test_metrics.box.ap50] if hasattr(test_metrics.box, "ap50") else []
    test_ap = [float(x) for x in test_metrics.box.ap] if hasattr(test_metrics.box, "ap") else []

    # Confusion matrix output
    cm = None
    if hasattr(test_metrics, "confusion_matrix") and test_metrics.confusion_matrix is not None:
        cm = test_metrics.confusion_matrix.matrix.tolist()
        print("\nTest Confusion Matrix (Rows: Ground Truth, Cols: Predicted):")
        labels = names + ["background"]
        col_title = "GT \\ Pred"
        header = f"{col_title:<20}" + "".join([f"{l[:12]:>14}" for l in labels])
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        for i, row in enumerate(cm):
            row_name = labels[i] if i < len(labels) else f"cls_{i}"
            row_str = f"{row_name:<20}" + "".join([f"{int(x):>14}" for x in row])
            print(row_str)
        print("-" * len(header))

    summary_data = {
        "model_weights": str(best_pt),
        "dataset": str(data_yaml),
        "epochs": args.epochs,
        "batch_size": args.batch,
        "val_metrics": {
            "overall_precision": float(val_metrics.box.mp),
            "overall_recall": float(val_metrics.box.mr),
            "overall_map50": float(val_metrics.box.map50),
            "overall_map50_95": float(val_metrics.box.map),
            "per_class": {
                names[i]: {
                    "ap50": val_ap50[i] if i < len(val_ap50) else 0.0,
                    "ap50_95": val_ap[i] if i < len(val_ap) else 0.0
                }
                for i in range(min(len(names), len(val_ap50)))
            }
        },
        "test_metrics": {
            "overall_precision": float(test_metrics.box.mp),
            "overall_recall": float(test_metrics.box.mr),
            "overall_map50": float(test_metrics.box.map50),
            "overall_map50_95": float(test_metrics.box.map),
            "per_class": {
                names[i]: {
                    "ap50": test_ap50[i] if i < len(test_ap50) else 0.0,
                    "ap50_95": test_ap[i] if i < len(test_ap) else 0.0
                }
                for i in range(min(len(names), len(test_ap50)))
            }
        },
        "test_confusion_matrix": cm
    }

    summary_json_path = run_dir / "unified_3class_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary_data, f, indent=4)

    print(f"[Results] Complete evaluation summary saved to: {summary_json_path}")
    print("=" * 75)
    print("           FINAL TEST SPLIT EVALUATION METRICS")
    print("=" * 75)
    print(f"Overall Precision: {test_metrics.box.mp*100:.2f}%")
    print(f"Overall Recall:    {test_metrics.box.mr*100:.2f}%")
    print(f"Overall mAP50:     {test_metrics.box.map50*100:.2f}%")
    print(f"Overall mAP50-95:  {test_metrics.box.map*100:.2f}%")
    for i, name in enumerate(names):
        if i < len(test_ap50):
            print(f"  {name:<16}: AP50 = {test_ap50[i]*100:.2f}%, AP50-95 = {test_ap[i]*100:.2f}%")
    print("=" * 75)

if __name__ == "__main__":
    main()
