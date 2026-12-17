import os
import uuid
import tempfile
import cv2
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from starlette.concurrency import run_in_threadpool
from backend.app.models.database import save_result_to_db
from backend.app.core.security import get_current_user_optional
from backend.app.core.config import settings

os.makedirs(settings.STATIC_DIR, exist_ok=True)
os.makedirs(settings.SAMPLES_DIR, exist_ok=True)

router = APIRouter()
pipeline = None


def set_pipeline(p):
    global pipeline
    pipeline = p


def _run_and_persist(image_path: str, filename: str, username: str) -> dict:
    try:
        result = pipeline.process(image_path)
    except ValueError as err:
        raise HTTPException(400, f"Invalid or corrupted image file: {err}")

    out_id = str(uuid.uuid4())
    os.makedirs(settings.STATIC_DIR, exist_ok=True)

    paths = {
        "original": os.path.join(settings.STATIC_DIR, f"{out_id}_original.jpg"),
        "physics": os.path.join(settings.STATIC_DIR, f"{out_id}_physics.jpg"),
        "learned": os.path.join(settings.STATIC_DIR, f"{out_id}_learned.jpg"),
        "gating": os.path.join(settings.STATIC_DIR, f"{out_id}_gating.jpg"),
        "restored": os.path.join(settings.STATIC_DIR, f"{out_id}_restored.jpg"),
        "annotated": os.path.join(settings.STATIC_DIR, f"{out_id}_annotated.jpg"),
        "raw_annotated": os.path.join(settings.STATIC_DIR, f"{out_id}_raw_annotated.jpg"),
    }

    cv2.imwrite(paths["original"], result["original"])
    cv2.imwrite(paths["physics"], result["physics"])
    cv2.imwrite(paths["learned"], result["learned"])
    cv2.imwrite(paths["gating"], result["gating"])
    cv2.imwrite(paths["restored"], result["restored"])
    cv2.imwrite(paths["annotated"], result["annotated"])
    cv2.imwrite(paths["raw_annotated"], result["raw_annotated"])

    try:
        from ml.detection.coral_health import score_reef_health
        img_shape = result.get("image_shape")
        health = score_reef_health(result["detections"], image_shape=img_shape)
    except Exception as ex:
        health = {"status": "error", "error": str(ex), "score": None}

    return {
        "success": True,
        "result_id": out_id,
        "original_filename": filename,
        "original_url": f"/static/results/{out_id}_original.jpg",
        "physics_url": f"/static/results/{out_id}_physics.jpg",
        "learned_url": f"/static/results/{out_id}_learned.jpg",
        "gating_url": f"/static/results/{out_id}_gating.jpg",
        "restored_url": f"/static/results/{out_id}_restored.jpg",
        "annotated_url": f"/static/results/{out_id}_annotated.jpg",
        "raw_annotated_url": f"/static/results/{out_id}_raw_annotated.jpg",
        "detections": result["detections"],
        "raw_detections": result["raw_detections"],
        "candidates_restored": result["candidates_restored"],
        "candidates_raw": result["candidates_raw"],
        "image_shape": result["image_shape"],
        "metrics": result["metrics"],
        "health": health,
        "user": username,
    }


@router.post("/api/process")
async def process_image(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user_optional),
):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(400, "Only JPEG, PNG, or WebP images are supported.")

    if pipeline is None:
        raise HTTPException(503, "Model not loaded yet")

    raw_bytes = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(413, f"Image exceeds maximum size of {settings.MAX_UPLOAD_MB} MB.")
    if len(raw_bytes) == 0:
        raise HTTPException(400, "Uploaded file is empty.")

    username = current_user.username if current_user else "admin"
    temp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.jpg")

    with open(temp_path, "wb") as f:
        f.write(raw_bytes)

    try:
        payload = await run_in_threadpool(_run_and_persist, temp_path, file.filename, username)

        try:
            await save_result_to_db(
                {
                    "id": payload["result_id"],
                    "original_filename": file.filename,
                    "detections": payload["detections"],
                    "metrics": payload["metrics"],
                    "health": payload["health"],
                    "user": username,
                }
            )
        except Exception as db_err:
            print(f"Warning: could not save result to DB: {db_err}")

        return payload
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@router.post("/api/process-sample/{sample_filename}")
async def process_sample(
    sample_filename: str,
    current_user=Depends(get_current_user_optional),
):
    if pipeline is None:
        raise HTTPException(503, "Model not loaded yet")

    safe_name = os.path.basename(sample_filename)
    sample_path = os.path.join(settings.SAMPLES_DIR, safe_name)
    if not os.path.exists(sample_path):
        raise HTTPException(404, "Sample image not found")

    username = current_user.username if current_user else "admin"
    return await run_in_threadpool(_run_and_persist, sample_path, safe_name, username)
