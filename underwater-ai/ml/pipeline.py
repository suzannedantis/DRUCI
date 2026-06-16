# ml/pipeline.py
import torch
import cv2
import numpy as np
from pathlib import Path

class UnderwaterAIPipeline:
    """
    Full dual-stream inference pipeline:
    1. Preprocess with DCP
    2. Restore with CycleGAN
    3. Detect objects with YOLOv11
    """
    def __init__(self, restoration_ckpt: str, detection_weights: str, device: str = "cpu"):
        self.device = device

        from ml.restoration.cyclegan.generator import Generator
        from ultralytics import YOLO

        # Load Generator
        self.generator = Generator()
        checkpoint = torch.load(restoration_ckpt, map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        gen_weights = {
            k.replace("G_AB.", ""): v
            for k, v in state_dict.items()
            if k.startswith("G_AB.")
        }
        self.generator.load_state_dict(gen_weights)
        self.generator.eval().to(device)

        # Load YOLO detector
        self.detector = YOLO(detection_weights)

        # Image transforms
        from torchvision import transforms
        self.preprocess = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        print("Models loaded successfully ✅")
        
    @torch.no_grad()
    def restore_image(self, image: np.ndarray) -> np.ndarray:
        """Run CycleGAN restoration."""
        from PIL import Image
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        output = self.generator(tensor).squeeze(0)
        # Denormalize: [-1,1] → [0,255]
        output = (output * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
        output = (output * 255).astype(np.uint8)
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    
    def detect_objects(self, image: np.ndarray,
                        conf: float = 0.25) -> tuple:
        """Run YOLOv11 detection."""
        results = self.detector(image, conf=conf, device="cpu")
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append({
                    "class": r.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox": box.xyxy.tolist()[0]
                })
        return detections, results[0].plot()
    
    def process(self, image_path: str) -> dict:
        """Full pipeline: raw → restored → detected."""
        original = cv2.imread(image_path)
        restored = self.restore_image(original)
        detections, annotated = self.detect_objects(restored)
        
        # Compute PSNR/SSIM
        from ml.evaluation.metrics import compute_metrics
        metrics = compute_metrics(original, restored)
        
        return {
            "original": original,
            "restored": restored,
            "annotated": annotated,
            "detections": detections,
            "metrics": metrics
        }