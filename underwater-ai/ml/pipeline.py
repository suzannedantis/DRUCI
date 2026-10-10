# ml/pipeline.py
"""
Dual-Stream Underwater AI Pipeline:
1. Physical Optical Restoration: Physics-informed LCS-Net (FusionModel + DCP)
2. Fine-Grained Coral Health Detection: YOLO11-P2-CBAM with Calibrated Thresholds
3. Objective Metric Evaluation: PSNR, SSIM, UIQM
"""

import sys
import cv2
import numpy as np
from pathlib import Path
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

# Register CBAM module in Ultralytics tasks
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

# Add LCS-Net to path
LCS_ROOT = Path(r"D:\Major Project\underwater-ai\LCS-Net")
if str(LCS_ROOT) not in sys.path:
    sys.path.insert(0, str(LCS_ROOT))

from dcp import dehaze
from model import FusionModel

CLASS_NAMES = ["healthy_coral", "bleached_coral", "dead_coral"]

# F1-optimal calibrated operating thresholds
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

class UnderwaterAIPipeline:
    def __init__(self, restoration_ckpt: str, detection_weights: str, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
        print(f"[UnderwaterAIPipeline] Initializing on device: {self.device}")

        # 1. Load LCS-Net Restoration Model
        print(f"[UnderwaterAIPipeline] Loading LCS-Net from: {restoration_ckpt}")
        self.lcs_model = FusionModel(base_ch=24, blocks_per_stage=2).to(self.device)
        ckpt = torch.load(restoration_ckpt, map_location=self.device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.lcs_model.load_state_dict(state_dict)
        self.lcs_model.eval()

        # 2. Load YOLO11-P2-CBAM Detection Model
        print(f"[UnderwaterAIPipeline] Loading YOLO11-P2-CBAM from: {detection_weights}")
        self.detector = YOLO(detection_weights)

        print("[UnderwaterAIPipeline] Models loaded successfully ✅")

    @torch.no_grad()
    def restore_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Runs physics-informed LCS-Net restoration."""
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        j_phys, t_map, _ = dehaze(img_rgb)

        x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        j_p = torch.from_numpy(j_phys).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        t_m = torch.from_numpy(t_map).unsqueeze(0).unsqueeze(0).float().to(self.device)

        out, _ = self.lcs_model(x, j_p, t_m)
        restored_rgb = np.clip(out.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)
        restored_bgr = cv2.cvtColor((restored_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return restored_bgr

    def detect_objects(self, image_bgr: np.ndarray) -> tuple:
        """Runs YOLO11 detection with class-specific calibrated thresholds."""
        # Low confidence pre-filtering to catch all candidates
        results = self.detector.predict(
            source=image_bgr,
            conf=0.05,
            iou=0.5,
            device="cpu" if self.device.type == "cpu" else str(self.device),
            verbose=False,
            imgsz=640
        )[0]

        detections = []
        annotated = image_bgr.copy()

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)

            for b, s, c in zip(boxes, scores, classes):
                if c < len(CLASS_NAMES):
                    th = CALIBRATED_THRESHOLDS.get(c, 0.25)
                    if s >= th:
                        cname = CLASS_NAMES[c]
                        detections.append({
                            "class": cname,
                            "confidence": round(float(s), 3),
                            "bbox": [round(float(coord), 1) for coord in b]
                        })

                        # Render diagnostic annotation
                        x1, y1, x2, y2 = map(int, b)
                        color = CLASS_COLORS.get(c, (0, 255, 0))
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                        label = f"{cname}: {s*100:.1f}%"
                        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(annotated, (x1, max(0, y1 - lh - 8)), (x1 + lw + 6, max(lh + 8, y1)), color, -1)
                        cv2.putText(annotated, label, (x1 + 3, max(lh + 2, y1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        return detections, annotated

    def process(self, image_path: str) -> dict:
        """Full end-to-end pipeline: raw -> LCS-Net restored -> Calibrated detection."""
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError(f"Could not load image from: {image_path}")

        restored = self.restore_image(original)
        detections, annotated = self.detect_objects(restored)

        # Compute objective optical quality metrics (PSNR, SSIM, UIQM)
        from ml.evaluation.metrics import compute_metrics
        metrics = compute_metrics(original, restored)

        return {
            "original": original,
            "restored": restored,
            "annotated": annotated,
            "detections": detections,
            "metrics": metrics
        }