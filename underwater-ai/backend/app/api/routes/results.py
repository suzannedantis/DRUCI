from fastapi import APIRouter, HTTPException, Depends
from backend.app.models.database import (
    fetch_result_from_db,
    get_results_collection,
    save_result_to_db
)
from backend.app.core.security import get_current_user_optional, get_current_user

router = APIRouter(prefix="/api/results", tags=["results"])

@router.get("/{result_id}")
async def get_result(result_id: str, current_user = Depends(get_current_user_optional)):
    result = await fetch_result_from_db(result_id)
    if not result:
        raise HTTPException(404, "Result not found")
    return result

@router.get("/")
async def list_results(current_user = Depends(get_current_user_optional), limit: int = 20):
    col = get_results_collection()
    if col is None:
        return []
    username = current_user.username if current_user else "admin"
    cursor = col.find({"user": username}, {"_id": 0}).sort("_id", -1).limit(limit)
    return await cursor.to_list(length=limit)

@router.delete("/{result_id}")
async def delete_result(result_id: str, current_user = Depends(get_current_user)):
    col = get_results_collection()
    if col is None:
        raise HTTPException(503, "Database not available")
    res = await col.delete_one({"id": result_id, "user": current_user.username})
    if res.deleted_count == 0:
        raise HTTPException(404, "Result not found or not yours")
    return {"message": "Deleted"}