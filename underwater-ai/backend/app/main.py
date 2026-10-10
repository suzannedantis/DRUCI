from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
from backend.app.models.schemas import User

from backend.app.core.config import settings
from backend.app.models.database import init_db
from backend.app.api.routes import auth, results, inference as inference_route

app = FastAPI(title=settings.APP_NAME, version=settings.VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static/results", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

app.include_router(auth.router)
app.include_router(results.router)
app.include_router(inference_route.router)

@app.on_event("startup")
async def startup():
    init_db()
    
    # Auto-create default admin user if not exists
    from backend.app.models.database import SessionLocal
    from backend.app.models.schemas import User
    from backend.app.core.security import get_password_hash
    
    db = SessionLocal()
    try:
        existing = db.query(User).filter(User.username == "admin").first()
        if not existing:
            admin = User(
                username="admin",
                email="admin@underwater.ai",
                hashed_password=get_password_hash("admin123"),
                is_active=True
            )
            db.add(admin)
            db.commit()
            print("✅ Default admin user created (admin/admin123)")
    except Exception as e:
        print(f"⚠️  Could not create default user: {e}")
        db.rollback()
    finally:
        db.close()
    # rest of your startup (model loading etc.)
    from ml.pipeline import UnderwaterAIPipeline
    try:
        import torch
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        pipeline = UnderwaterAIPipeline(
            restoration_ckpt=settings.RESTORATION_CKPT,
            detection_weights=settings.DETECTION_WEIGHTS,
            device=device_str
        )
        inference_route.set_pipeline(pipeline)
        print("✅ Models loaded successfully.")
    except FileNotFoundError as e:
        print(f"⚠️  Model files not found: {e}. Train first.")

@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": inference_route.pipeline is not None}