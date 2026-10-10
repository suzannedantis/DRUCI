"""
Tier 4 YOLOv11 Progressive Unfreezing & Live Per-Class AP Tracking Pipeline:
- Initializes from Tier 3 YOLO11-P2-CBAM best checkpoint
- Unfreezes backbone layers for coral-specific domain specialization
- Live epoch-by-epoch logging of per-class AP curves to per_class_ap_curves.csv
- Low learning rate fine-tuning (lr0=0.0003 with cosine annealing)
- Class-Balanced Varifocal Loss across all 4 scales
- Batch size: 8, strict zero hue shift (hsv_h: 0.0)
- Automated CPU validation & Confusion Matrix generation
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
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
    Tier 4 Custom Loss:
    Class-Balanced Varifocal Loss adapted across all 4 detection scales (P2, P3, P4, P5).
    """
    def __init__(self, model, tal_topk: int = 10, class_weights=None, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__(model, tal_topk=tal_topk)
        self.gamma = gamma
        self.alpha = alpha
        
        # Class weights: [healthy_coral: 0.75, bleached_coral: 2.0, dead_coral: 0.90]
        if class_weights is None:
            class_weights = [0.75, 2.0, 0.90]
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

def _tier4_init_criterion(self):
    print("[Tier 4 Loss] Injected Class-Balanced Varifocal Loss (4-Scale, gamma=2.0, alpha=0.75, class_weights=[0.75, 2.0, 0.90])")
    return ClassBalancedVarifocalDetectionLoss(self, class_weights=[0.75, 2.0, 0.90], gamma=2.0, alpha=0.75)

DetectionModel.init_criterion = _tier4_init_criterion
sys.modules['__main__'].ClassBalancedVarifocalDetectionLoss = ClassBalancedVarifocalDetectionLoss

def create_per_class_logger(csv_out_path):
    # Initialize CSV header if not exists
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
                print(f"\n[Tier 4 Live Curves] Ep {epoch:02d} | Healthy AP50: {ap50[0]*100:.2f}% | Bleached AP50: {ap50[1]*100:.2f}% | Dead AP50: {ap50[2]*100:.2f}%")
    return on_fit_epoch_end

def parse_args():
    parser = argparse.ArgumentParser(description="Tier 4 Progressive Unfreezing & Per-Class Tracking")
    parser.add_argument("--weights", type=str, default="runs/detect/coral_tier3_p2_cbam/weights/best.pt",
                        help="Tier 3 initial checkpoint weights")
    parser.add_argument("--epochs", type=int, default=50, help="Number of fine-tuning epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (user constraint: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--lr0", type=float, default=0.0003, help="Fine-tuning initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction")
    parser.add_argument("--freeze", type=int, default=0, help="Number of backbone layers to freeze (0 = full adaptation)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index or cpu")
    parser.add_argument("--name", type=str, default="coral_tier4_progressive", help="Run folder name")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    return parser.parse_args()

def main():
    args = parse_args()
    data_yaml = Path(r"D:\Major Project\underwater-ai\LCS-Net\coral_health_tier2.yaml")
    project_dir = Path(r"D:\Major Project\underwater-ai\LCS-Net\runs\detect")
    run_dir = project_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    per_class_csv = run_dir / "per_class_ap_curves.csv"
    last_pt = run_dir / "weights" / "last.pt"

    print("=" * 70)
    print("       TIER 4: PROGRESSIVE UNFREEZING & PER-CLASS AP CURVE TRACKING")
    print("=" * 70)
    print(f"Dataset YAML:        {data_yaml}")
    print(f"Initial Weights:     {args.weights}")
    print(f"Epochs:              {args.epochs}")
    print(f"Batch Size:          {args.batch}")
    print(f"Learning Rate:       lr0={args.lr0}, lrf={args.lrf} (Cosine Annealing)")
    print(f"Backbone Freeze:     {args.freeze} layers (0 = full backbone adaptation)")
    print(f"Per-Class Curve CSV: {per_class_csv}")
    print(f"Loss Function:       Class-Balanced Varifocal Loss (VFL)")
    print(f"Output Run:          {run_dir}")
    print("=" * 70)

    # Validate weights path
    weights_path = Path(args.weights)
    if not weights_path.exists():
        fallback = project_dir / "coral_tier3_p2_cbam" / "weights" / "last.pt"
        if fallback.exists():
            weights_path = fallback
            print(f"Notice: Using fallback checkpoint: {weights_path}")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}. Ensure Tier 3 has completed!")

    model = YOLO(str(weights_path))

    # Register live per-class curve logger callback
    per_class_callback = create_per_class_logger(per_class_csv)
    model.add_callback("on_fit_epoch_end", per_class_callback)

    # Execute progressive fine-tuning
    if args.resume and last_pt.exists():
        print(f"[Tier 4] Resuming training from checkpoint: {last_pt}")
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
            verbose=True
        )

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"

    print("\n" + "=" * 70)
    print(f"Tier 4 Training Complete! Selected weights: {best_pt}")
    print("=" * 70)

    # Automated CPU validation pass
    print("\n[Evaluation] Running validation on CPU to compute final benchmark metrics...")
    val_model = YOLO(str(best_pt))
    metrics = val_model.val(
        data=str(data_yaml),
        device="cpu",
        workers=0,
        batch=8,
        plots=True,
        save_json=True,
        project=str(project_dir),
        name=f"{args.name}_val_cpu"
    )

    class_names = ["healthy_coral", "bleached_coral", "dead_coral"]
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    per_class_map50 = [float(x) for x in metrics.box.ap50] if hasattr(metrics.box, "ap50") else []
    per_class_map = [float(x) for x in metrics.box.ap] if hasattr(metrics.box, "ap") else []

    print("\n" + "=" * 70)
    print("               TIER 4 FINAL VALIDATION RESULTS")
    print("=" * 70)
    print(f"Overall Precision:    {precision * 100:.2f}%")
    print(f"Overall Recall:       {recall * 100:.2f}%")
    print(f"Overall mAP@50:       {map50 * 100:.2f}%")
    print(f"Overall mAP@50:95:    {map50_95 * 100:.2f}%")
    print("-" * 70)
    print(f"{'Class Name':<20} | {'AP@50':<12} | {'AP@50:95':<12}")
    print("-" * 70)
    for i, name in enumerate(class_names):
        ap50_str = f"{per_class_map50[i] * 100:.2f}%" if i < len(per_class_map50) else "N/A"
        ap_str = f"{per_class_map[i] * 100:.2f}%" if i < len(per_class_map) else "N/A"
        print(f"{name:<20} | {ap50_str:>10} | {ap_str:>10}")
    print("=" * 70)

    # Confusion matrix output
    cm = None
    if hasattr(metrics, "confusion_matrix") and metrics.confusion_matrix is not None:
        cm = metrics.confusion_matrix.matrix.tolist()
        print("\nConfusion Matrix (Rows: Ground Truth, Cols: Predicted):")
        labels = class_names + ["background"]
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

    summary = {
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "per_class_map50": {class_names[i]: per_class_map50[i] for i in range(min(len(class_names), len(per_class_map50)))},
        "per_class_map50_95": {class_names[i]: per_class_map[i] for i in range(min(len(class_names), len(per_class_map)))},
        "confusion_matrix": cm,
        "weights": str(best_pt),
        "per_class_csv": str(per_class_csv)
    }

    out_json = run_dir / "tier4_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary metrics saved to: {out_json}")

if __name__ == "__main__":
    main()
