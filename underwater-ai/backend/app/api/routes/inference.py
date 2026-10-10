import os, uuid, tempfile, shutil, cv2
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from backend.app.models.database import save_result_to_db
from backend.app.core.security import get_current_user
from backend.app.core.config import settings

os.makedirs("static/results", exist_ok=True)

router = APIRouter()
pipeline = None

def set_pipeline(p):
    global pipeline
    pipeline = p

@router.post("/api/process")
async def process_image(
    file: UploadFile = File(...),
    current_user = Depends(get_current_user)   # ← was missing
):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(400, "Only JPEG and PNG supported")

    if pipeline is None:
        raise HTTPException(503, "Model not loaded yet")

    temp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.jpg")

    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = pipeline.process(temp_path)
        out_id = str(uuid.uuid4())
        os.makedirs(settings.STATIC_DIR, exist_ok=True)

        original_path = f"{settings.STATIC_DIR}/{out_id}_original.jpg"
        restored_path = f"{settings.STATIC_DIR}/{out_id}_restored.jpg"
        annotated_path = f"{settings.STATIC_DIR}/{out_id}_annotated.jpg"
        cv2.imwrite(original_path, result["original"])
        cv2.imwrite(restored_path, result["restored"])
        cv2.imwrite(annotated_path, result["annotated"])

        # Safe coral health scoring
        try:
            from ml.detection.coral_health import score_reef_health
            health = score_reef_health(result["detections"])
        except Exception as ex:
            health = {"status": "error", "error": str(ex), "score": None}

        await save_result_to_db({
            "id": out_id,
            "original_filename": file.filename,
            "detections": result["detections"],
            "metrics": result["metrics"],
            "health": health,
            "user": current_user.username
        })

        return {
            "success": True,
            "result_id": out_id,
            "original_url": f"/static/results/{out_id}_original.jpg",
            "restored_url": f"/static/results/{out_id}_restored.jpg",
            "annotated_url": f"/static/results/{out_id}_annotated.jpg",
            "detections": result["detections"],
            "metrics": result["metrics"],
            "health": health
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)