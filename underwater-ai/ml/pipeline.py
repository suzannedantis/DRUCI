# ml/pipeline.py
"""
Dual-Stream Underwater AI Pipeline:
1. Physical Optical Restoration: Physics-informed LCS-Net (FusionModel + DCP)
2. Fine-Grained Coral Health Detection: YOLO11-P2-CBAM with Calibrated Thresholds
3. Objective Metric Evaluation: PSNR, SSIM, UIQM
"""

import importlib.util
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

# Load LCS-Net modules directly by file path (works in IDE, local runs, and Docker/cloud builds)
_LCS_CANDIDATES = [
    Path(__file__).resolve().parent.parent / "LCS-Net",
    Path.cwd() / "LCS-Net",
    Path("/app/LCS-Net"),
    Path(__file__).resolve().parent.parent.parent / "LCS-Net",
]
LCS_ROOT = next((p for p in _LCS_CANDIDATES if (p / "dcp.py").is_file()), _LCS_CANDIDATES[0])


def _load_lcs_module(module_name: str):
    """Load an LCS-Net Python module from LCS_ROOT without relying on sys.path."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = LCS_ROOT / f"{module_name}.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Missing '{module_path}'. Ensure Docker build context is 'underwater-ai' "
            "and LCS-Net/dcp.py & LCS-Net/model.py are copied into /app/LCS-Net/."
        )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


dehaze = _load_lcs_module("dcp").dehaze
FusionModel = _load_lcs_module("model").FusionModel

CLASS_NAMES = ["healthy_coral", "bleached_coral", "dead_coral"]

# F1-optimal calibrated operating thresholds
CALIBRATED_THRESHOLDS = {
    0: 0.22,  # healthy_coral
    1: 0.26,  # bleached_coral
    2: 0.56   # dead_coral
}

# Consistent Dive theme class colors in BGR for OpenCV annotation:
# Healthy = living teal-green (#10B981), Bleached = bone-cream (#F5EFE6), Dead = ash-brown (#8D7B68)
CLASS_COLORS = {
    0: (129, 185, 16),   # Living teal-green (BGR)
    1: (230, 239, 245),  # Bone-cream (BGR)
    2: (104, 123, 141)   # Ash-brown (BGR)
}


def _tensor_to_bgr(tensor: torch.Tensor) -> np.ndarray:
    rgb = np.clip(tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy(), 0.0, 1.0)
    return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _alpha_to_heatmap_bgr(alpha_tensor: torch.Tensor) -> np.ndarray:
    """Visualizes the gating map alpha in [0,1] using a calm ocean-teal to coral colormap."""
    alpha_np = np.clip(alpha_tensor.squeeze(0).squeeze(0).detach().cpu().numpy(), 0.0, 1.0)
    alpha_u8 = (alpha_np * 255).astype(np.uint8)
    return cv2.applyColorMap(alpha_u8, cv2.COLORMAP_OCEAN)


def _draw_annotations(image_bgr: np.ndarray, detections: list) -> np.ndarray:
    annotated = image_bgr.copy()
    for det in detections:
        cname = det["class"]
        s = det["confidence"]
        b = det["bbox"]
        c = det.get("class_id", CLASS_NAMES.index(cname) if cname in CLASS_NAMES else 0)

        x1, y1, x2, y2 = map(int, b)
        color = CLASS_COLORS.get(c, (0, 255, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"{cname}: {s*100:.1f}%"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - lh - 8)), (x1 + lw + 6, max(lh + 8, y1)), color, -1)
        cv2.putText(annotated, label, (x1 + 3, max(lh + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (4, 20, 31), 1, cv2.LINE_AA)
    return annotated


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
    def restore_with_branches(self, image_bgr: np.ndarray) -> dict:
        """Runs physics-informed LCS-Net and returns physics, learned, gating map, and fused BGR outputs."""
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        j_phys, t_map, _ = dehaze(img_rgb)

        x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        j_p = torch.from_numpy(j_phys).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        t_m = torch.from_numpy(t_map).unsqueeze(0).unsqueeze(0).float().to(self.device)

        out, info = self.lcs_model(x, j_p, t_m)
        physics_bgr = cv2.cvtColor((np.clip(j_phys, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        learned_bgr = _tensor_to_bgr(info["j_cnn"])
        gating_bgr = _alpha_to_heatmap_bgr(info["alpha"])
        restored_bgr = _tensor_to_bgr(out)

        alpha_mean = float(info["alpha"].mean().item())
        return {
            "physics": physics_bgr,
            "learned": learned_bgr,
            "gating": gating_bgr,
            "restored": restored_bgr,
            "alpha_mean": round(alpha_mean, 3),
        }

    @torch.no_grad()
    def restore_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Runs physics-informed LCS-Net restoration."""
        return self.restore_with_branches(image_bgr)["restored"]

    def detect_candidates(self, image_bgr: np.ndarray, min_conf: float = 0.05) -> list:
        """Runs YOLO11-P2-CBAM and returns all candidate detections >= min_conf for real-time calibration."""
        results = self.detector.predict(
            source=image_bgr,
            conf=min_conf,
            iou=0.5,
            device="cpu" if self.device.type == "cpu" else str(self.device),
            verbose=False,
            imgsz=640
        )[0]

        candidates = []
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)

            for b, s, c in zip(boxes, scores, classes):
                if c < len(CLASS_NAMES):
                    candidates.append({
                        "class": CLASS_NAMES[c],
                        "class_id": int(c),
                        "confidence": round(float(s), 3),
                        "bbox": [round(float(coord), 1) for coord in b]
                    })
        return candidates

    def detect_objects(self, image_bgr: np.ndarray) -> tuple:
        """Runs YOLO11 detection with class-specific calibrated thresholds."""
        candidates = self.detect_candidates(image_bgr, min_conf=0.05)
        detections = [
            d for d in candidates
            if d["confidence"] >= CALIBRATED_THRESHOLDS.get(d["class_id"], 0.25)
        ]
        annotated = _draw_annotations(image_bgr, detections)
        return detections, annotated

    def process(self, image_path: str) -> dict:
        """Full end-to-end pipeline: raw -> LCS-Net branches + restored -> Raw vs Restored candidates."""
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError(f"Could not load image from: {image_path}")

        branches = self.restore_with_branches(original)
        restored = branches["restored"]

        candidates_restored = self.detect_candidates(restored, min_conf=0.05)
        candidates_raw = self.detect_candidates(original, min_conf=0.05)

        detections = [
            d for d in candidates_restored
            if d["confidence"] >= CALIBRATED_THRESHOLDS.get(d["class_id"], 0.25)
        ]
        raw_detections = [
            d for d in candidates_raw
            if d["confidence"] >= CALIBRATED_THRESHOLDS.get(d["class_id"], 0.25)
        ]

        annotated = _draw_annotations(restored, detections)
        raw_annotated = _draw_annotations(original, raw_detections)

        # Compute objective optical quality metrics (PSNR, SSIM, UIQM)
        from ml.evaluation.metrics import compute_metrics, compute_uiqm
        metrics = compute_metrics(original, restored)
        try:
            metrics["UIQM_raw"] = compute_uiqm(original)
        except Exception:
            metrics["UIQM_raw"] = None
        metrics["alpha_mean"] = branches["alpha_mean"]

        return {
            "original": original,
            "physics": branches["physics"],
            "learned": branches["learned"],
            "gating": branches["gating"],
            "restored": restored,
            "annotated": annotated,
            "raw_annotated": raw_annotated,
            "detections": detections,
            "raw_detections": raw_detections,
            "candidates_restored": candidates_restored,
            "candidates_raw": candidates_raw,
            "image_shape": [int(original.shape[0]), int(original.shape[1])],
            "metrics": metrics
        }
