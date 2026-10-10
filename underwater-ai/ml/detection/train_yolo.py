# ml/detection/train_yolo.py
from ultralytics import YOLO
import torch

def train_detection_model(
    data_config: str = "ml/configs/duo_dataset.yaml",
    pretrained_weights: str = "yolo11n.pt",  # Nano model (lightest, free)
    epochs: int = 100,
    image_size: int = 640,
    batch_size: int = 16,
    use_restored: bool = True  # Train on CycleGAN-enhanced images
):
    """
    Fine-tune YOLOv11 on underwater data.
    Key: train on RESTORED images from CycleGAN for domain adaptation.
    """
    model = YOLO(pretrained_weights)   # Downloads automatically
    
    results = model.train(
        data=data_config,
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=0 if torch.cuda.is_available() else "cpu",
        
        # Augmentation settings (helps with underwater domain)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.1,
        fliplr=0.5,
        mosaic=1.0,       # Critical: mosaic augmentation for small objects
        
        # Training settings
        optimizer="AdamW",
        lr0=0.01,
        lrf=0.01,         # Final LR factor
        warmup_epochs=3,
        
        # Save
        project="runs/detect",
        name="underwater_yolo11",
        save_period=10,
        
        # Logging
        plots=True
    )
    
    print(f"Best mAP50: {results.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"Best mAP50-95: {results.results_dict['metrics/mAP50-95(B)']:.4f}")
    return model


def run_inference(model_path: str, image_path: str,
                  conf_threshold: float = 0.25):
    """Run detection on a single image and return structured results."""
    model = YOLO(model_path)
    results = model(image_path, conf=conf_threshold)
    
    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "class": r.names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": box.xyxy.tolist()[0],
                "bbox_normalized": box.xywhn.tolist()[0]
            })
    
    return detections, results[0].plot()   # Returns annotated image