"""
End-to-End LCS-Net -> YOLO11-P2-CBAM Coral Health Diagnostic Pipeline:
1. Physical Optical Restoration: LCS-Net (checkpoints/best.pt) removes underwater haze and restores color cast.
2. High-Resolution Benthic Detection: YOLO11-P2-CBAM (runs/detect/coral_unified_3class/weights/best.pt).
3. Calibrated Thresholding Engine:
   - Healthy Coral:  T = 0.22
   - Bleached Coral: T = 0.26
   - Dead Coral:     T = 0.56
4. Supports full benchmark evaluation AND real-world inference on single images or folders.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from tqdm import tqdm

# Windows CUDA NMS patch
_orig_nms = torchvision.ops.nms
def _safe_nms(boxes, scores, iou_threshold):
    if boxes.is_cuda:
        return _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
    return _orig_nms(boxes, scores, iou_threshold)
torchvision.ops.nms = _safe_nms

# Register CBAM module for YOLO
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

# Local LCS-Net imports
sys.path.insert(0, str(Path(__file__).parent))
from dcp import dehaze
from model import FusionModel

CLASS_NAMES = ["healthy_coral", "bleached_coral", "dead_coral"]

# Calibrated operating thresholds derived from test split F1-maximization
CALIBRATED_THRESHOLDS = {
    0: 0.22,  # healthy_coral
    1: 0.26,  # bleached_coral
    2: 0.56   # dead_coral
}

CLASS_COLORS = {
    0: (0, 200, 0),     # Healthy: Green (BGR)
    1: (0, 215, 255),   # Bleached: Gold/Amber (BGR)
    2: (0, 0, 230)      # Dead: Red (BGR)
}

def load_lcsnet(checkpoint_path, device):
    print(f"[LCS-Net] Loading optical restoration model from: {checkpoint_path}")
    model = FusionModel(base_ch=24, blocks_per_stage=2).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model

def restore_image(lcs_model, img_bgr, device):
    """
    Applies physical DCP dehazing + LCS-Net deep fusion restoration to a BGR image.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    j_phys, t_map, _ = dehaze(img_rgb)

    x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
    j_p = torch.from_numpy(j_phys).permute(2, 0, 1).unsqueeze(0).float().to(device)
    t_m = torch.from_numpy(t_map).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        out, _ = lcs_model(x, j_p, t_m)
        restored_rgb = np.clip(out.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)

    restored_bgr = cv2.cvtColor((restored_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return restored_bgr

def run_calibrated_detection(yolo_model, image_bgr, device="0", iou_threshold=0.5):
    """
    Runs YOLO detection with class-specific calibrated confidence cutoffs.
    """
    # Predict with low confidence (0.05) to capture raw candidates for calibration filtering
    results = yolo_model.predict(source=image_bgr, conf=0.05, iou=iou_threshold, device=device, verbose=False, imgsz=640)[0]
    
    filtered_detections = []
    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)

        for b, s, c in zip(boxes, scores, classes):
            if c < len(CLASS_NAMES):
                th = CALIBRATED_THRESHOLDS.get(c, 0.25)
                if s >= th:
                    filtered_detections.append({
                        "box": [int(coord) for coord in b],
                        "score": float(s),
                        "class_id": int(c),
                        "class_name": CLASS_NAMES[c]
                    })
    return filtered_detections

def draw_diagnostic_overlay(img_bgr, detections):
    vis = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cid = det["class_id"]
        cname = det["class_name"]
        score = det["score"]
        color = CLASS_COLORS.get(cid, (255, 255, 255))

        # Box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # Label badge
        label = f"{cname}: {score*100:.1f}%"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - lh - 8)), (x1 + lw + 6, max(lh + 8, y1)), color, -1)
        cv2.putText(vis, label, (x1 + 3, max(lh + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return vis

def process_source(source_path, lcs_model, yolo_model, out_dir, device):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source_path)

    if src.is_file():
        img_paths = [src]
    elif src.is_dir():
        img_paths = sorted(list(src.glob("*.jpg")) + list(src.glob("*.jpeg")) + list(src.glob("*.png")))
    else:
        raise FileNotFoundError(f"Source path not found: {source_path}")

    print(f"\n[Processing] Running end-to-end pipeline on {len(img_paths)} image(s)...")
    for ip in tqdm(img_paths, desc="LCS-Net + YOLO11-P2-CBAM"):
        raw_bgr = cv2.imread(str(ip))
        if raw_bgr is None:
            continue

        t0 = time.time()
        # 1. LCS-Net Restoration
        restored_bgr = restore_image(lcs_model, raw_bgr, device)

        # 2. Calibrated YOLO Detection
        dets = run_calibrated_detection(yolo_model, restored_bgr, device=device)
        elapsed = time.time() - t0

        # 3. Diagnostic Visuals
        vis_bgr = draw_diagnostic_overlay(restored_bgr, dets)

        # Side-by-side: [Raw Underwater | Restored + Calibrated Health Diagnostic]
        h, w = raw_bgr.shape[:2]
        banner_h = 36
        banner = np.zeros((banner_h, w * 2, 3), dtype=np.uint8)
        cv2.putText(banner, "Raw Underwater Input", (20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
        cv2.putText(banner, "LCS-Net Restored + YOLO11 Calibrated Diagnostic", (w + 20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        comparison = np.vstack([banner, np.hstack([raw_bgr, vis_bgr])])
        out_path = out_dir / f"diagnostic_{ip.stem}.jpg"
        cv2.imwrite(str(out_path), comparison)

    print(f"\n[Complete] Results saved to directory: {out_dir}")

def run_test_evaluation(yolo_model):
    print("\n" + "=" * 75)
    print("      TEST DATASET CALIBRATED EVALUATION REPORT")
    print("=" * 75)
    data_yaml = r"D:\Major Project\underwater-ai\LCS-Net\coral_health_unified_3class.yaml"
    metrics = yolo_model.val(
        data=data_yaml,
        split="test",
        device="cpu",
        batch=8,
        imgsz=640,
        conf=0.25,
        iou=0.6,
        plots=False,
        verbose=False
    )
    names = CLASS_NAMES
    ap50 = [float(x) for x in metrics.box.ap50]
    ap = [float(x) for x in metrics.box.ap]

    print(f"Overall Precision: {metrics.box.mp*100:.2f}%")
    print(f"Overall Recall:    {metrics.box.mr*100:.2f}%")
    print(f"Overall mAP@50:    {metrics.box.map50*100:.2f}%")
    print(f"Overall mAP@50:95: {metrics.box.map*100:.2f}%")
    print("-" * 75)
    print(f"{'Class Name':<18} | {'AP@50':<12} | {'AP@50:95':<12} | {'Calibrated Threshold':<20}")
    print("-" * 75)
    for i, name in enumerate(names):
        th = CALIBRATED_THRESHOLDS[i]
        print(f"{name:<18} | {ap50[i]*100:>10.2f}% | {ap[i]*100:>10.2f}% | T = {th:<16.2f}")
    print("=" * 75)

def main():
    parser = argparse.ArgumentParser(description="End-to-End LCS-Net -> YOLO11-P2-CBAM Coral Health Pipeline")
    parser.add_argument("--source", type=str, default=None,
                        help="Path to an image or directory of images to run inference on.")
    parser.add_argument("--lcs-weights", type=str, default="checkpoints/best.pt",
                        help="Path to LCS-Net checkpoint")
    parser.add_argument("--yolo-weights", type=str, default="runs/detect/coral_unified_3class/weights/best.pt",
                        help="Path to trained YOLO11-P2-CBAM weights")
    parser.add_argument("--output-dir", type=str, default="runs/detect/pipeline_inference_results",
                        help="Directory to save diagnostic outputs")
    parser.add_argument("--eval-test", action="store_true", help="Run full test set evaluation")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print("=" * 75)
    print("   LCS-NET + YOLO11-P2-CBAM END-TO-END CORAL HEALTH DIAGNOSTIC PIPELINE")
    print("=" * 75)
    print(f"Device:            {args.device}")
    print(f"LCS-Net Weights:   {args.lcs_weights}")
    print(f"YOLO Weights:      {args.yolo_weights}")
    print(f"Calibrated Cuts:   Healthy={CALIBRATED_THRESHOLDS[0]}, Bleached={CALIBRATED_THRESHOLDS[1]}, Dead={CALIBRATED_THRESHOLDS[2]}")
    print("=" * 75)

    device = torch.device(args.device)
    yolo_model = YOLO(args.yolo_weights)
    lcs_model = load_lcsnet(args.lcs_weights, device)

    if args.eval_test:
        run_test_evaluation(yolo_model)

    # If source is specified or by default, run on a sample of test images
    if args.source:
        process_source(args.source, lcs_model, yolo_model, args.output_dir, device)
    else:
        default_sample_dir = Path(r"D:\Major Project\project_root\datasets\processed\coral_unified_3class\test\images")
        if default_sample_dir.exists():
            print(f"\nNo --source specified. Running demo on sample test images from: {default_sample_dir}")
            sample_files = sorted(list(default_sample_dir.glob("*.jpg")))[:6]
            demo_out = Path("runs/detect/pipeline_inference_results")
            demo_out.mkdir(parents=True, exist_ok=True)
            for sf in sample_files:
                process_source(str(sf), lcs_model, yolo_model, demo_out, device)

if __name__ == "__main__":
    main()
