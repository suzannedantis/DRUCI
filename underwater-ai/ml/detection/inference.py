from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

CLASS_COLORS = {
    "holothurian": (0, 165, 255),   # orange
    "echinus":     (0, 255, 0),     # green
    "scallop":     (255, 0, 255),   # magenta
    "starfish":    (0, 0, 255),     # red
    "waterweeds":  (0, 255, 255),   # yellow
    "fish":        (255, 255, 0),   # cyan
    "crab":        (128, 0, 128),   # purple
}

def run_inference(model_path: str, image_path: str,
                  conf: float = 0.25, iou: float = 0.45) -> dict:
    """
    Run YOLOv11 on a single image.
    Returns structured detections + annotated image.
    """
    model = YOLO(model_path)
    results = model(image_path, conf=conf, iou=iou, verbose=False)

    detections = []
    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    for r in results:
        for box in r.boxes:
            cls_name = r.names[int(box.cls)]
            conf_val = float(box.conf)
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

            detections.append({
                "class": cls_name,
                "confidence": round(conf_val, 3),
                "bbox_pixels": [x1, y1, x2, y2],
                "bbox_normalized": box.xywhn[0].tolist()
            })

            # Draw custom colored boxes
            color = CLASS_COLORS.get(cls_name, (255, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {conf_val:.2f}"
            cv2.putText(image, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return {"detections": detections, "annotated_image": image, "count": len(detections)}


def batch_inference(model_path: str, image_dir: str,
                    output_dir: str, conf: float = 0.25) -> list:
    """Process all images in a directory."""
    model = YOLO(model_path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    results_list = []

    for img_path in Path(image_dir).glob("*.jpg"):
        res = run_inference(model_path, str(img_path), conf)
        out_path = Path(output_dir) / img_path.name
        cv2.imwrite(str(out_path), res["annotated_image"])
        results_list.append({"file": img_path.name, **res})
        print(f"  {img_path.name}: {res['count']} detections")

    return results_list