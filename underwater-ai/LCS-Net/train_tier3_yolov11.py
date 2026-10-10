"""
Tier 3 YOLOv11 Training & Evaluation Pipeline:
- High-Resolution P2 Small-Object Head (Stride 4, 160x160 grid)
- CBAM (Channel & Spatial Attention) in Neck across all 4 scales
- Class-Balanced Varifocal Loss (VFL)
- Substrate Hard-Negative Mining Integration (415 background negatives)
- Zero Hue Shift (hsv_h: 0.0)
- Batch Size: 8
- Automated CPU validation & Confusion Matrix generation
"""

import os
import sys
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

# Register CBAM in tasks module and __main__ for YAML parsing and unpickling
tasks.CBAM = CBAM
sys.modules['__main__'].CBAM = CBAM

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

class ClassBalancedVarifocalDetectionLoss(v8DetectionLoss):
    """
    Tier 3 Custom Loss:
    Integrates Varifocal Loss (Zhang et al.) with inverse-class-frequency weighting
    across all 4 detection scales (P2, P3, P4, P5).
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

        # Bboxes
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

        # Varifocal Loss
        p = pred_scores.sigmoid()
        q = target_scores.to(dtype)

        # Varifocal weighting: positive anchors weight = q, negative anchors weight = alpha * p^gamma
        focal_weight = q + self.alpha * (p.pow(self.gamma)) * (1.0 - q)

        # Class frequency balance
        cw = self.class_weights.to(dtype=dtype, device=pred_scores.device).view(1, 1, -1)

        # Raw BCE
        bce = self.bce(pred_scores, q)

        # Weighted loss
        loss[1] = (focal_weight * cw * bce).sum() / (target_scores_sum * cw.mean())

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss * batch_size, loss.detach()

def _tier3_init_criterion(self):
    print("[Tier 3 Loss] Injected Class-Balanced Varifocal Loss (P2-P5 4-scale, gamma=2.0, alpha=0.75)")
    return ClassBalancedVarifocalDetectionLoss(self, class_weights=[0.75, 2.0, 0.90], gamma=2.0, alpha=0.75)

DetectionModel.init_criterion = _tier3_init_criterion
sys.modules['__main__'].ClassBalancedVarifocalDetectionLoss = ClassBalancedVarifocalDetectionLoss

def parse_args():
    parser = argparse.ArgumentParser(description="Tier 3 YOLOv11-P2-CBAM Training")
    parser.add_argument("--cfg", type=str, default="yolo11_p2_cbam.yaml", help="Model architecture YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (user constraint: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--pretrained", type=str, default="yolo11n.pt", help="Pretrained weights to initialize backbone")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index or cpu")
    parser.add_argument("--name", type=str, default="coral_tier3_p2_cbam", help="Run folder name")
    parser.add_argument("--weights", type=str, default="", help="Checkpoint weights to resume from")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    return parser.parse_args()

def main():
    args = parse_args()
    data_yaml = Path(r"D:\Major Project\underwater-ai\LCS-Net\coral_health_tier2.yaml")
    project_dir = Path(r"D:\Major Project\underwater-ai\LCS-Net\runs\detect")
    cfg_path = Path(r"D:\Major Project\underwater-ai\LCS-Net") / args.cfg
    last_pt = project_dir / args.name / "weights" / "last.pt"
    
    print("=" * 70)
    print("       TIER 3: HIGH-RESOLUTION P2 HEAD & CBAM ATTENTION")
    print("=" * 70)
    print(f"Architecture YAML:   {cfg_path}")
    print(f"Dataset YAML:        {data_yaml}")
    print(f"Epochs:              {args.epochs}")
    print(f"Batch Size:          {args.batch}")
    print(f"Detection Heads:     4 Scales [P2: stride 4, P3: stride 8, P4: stride 16, P5: stride 32]")
    print(f"Attention Module:    CBAM (Channel & Spatial Attention) in Neck")
    print(f"Hue Augmentation:    0.0 (Strict Zero Hue Shift)")
    print(f"Loss Function:       Class-Balanced Varifocal Loss (VFL)")
    print(f"Output Run:          {project_dir / args.name}")
    print("=" * 70)

    # Resume training or start fresh
    resume_target = args.weights if args.weights else (str(last_pt) if (args.resume and last_pt.exists()) else None)

    if resume_target or args.resume:
        chk_path = resume_target if resume_target else str(last_pt)
        print(f"[Tier 3] Resuming training from checkpoint: {chk_path}")
        model = YOLO(chk_path)
        results = model.train(resume=True)
    else:
        # Initialize model from YAML architecture and transfer pretrained backbone weights
        model = YOLO(str(cfg_path))
        if args.pretrained and Path(args.pretrained).exists():
            print(f"[Tier 3] Transferring pretrained backbone weights from {args.pretrained}...")
            model.load(args.pretrained)

        # Train on GPU with batch size 8 and 0 workers to prevent Windows deadlock
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            lr0=args.lr0,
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

    best_pt = project_dir / args.name / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = project_dir / args.name / "weights" / "last.pt"

    print("\n" + "=" * 70)
    print(f"Training Complete! Selected weights: {best_pt}")
    print("=" * 70)

    # Automated CPU validation pass
    print("\n[Evaluation] Running validation on CPU to ensure robust metrics calculation...")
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
    print("               TIER 3 VALIDATION RESULTS")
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
        "weights": str(best_pt)
    }

    out_json = project_dir / args.name / "tier3_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary metrics saved to: {out_json}")

if __name__ == "__main__":
    main()
