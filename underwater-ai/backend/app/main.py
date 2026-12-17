import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.app.core.config import settings
from backend.app.models.database import init_db, SessionLocal
from backend.app.models.schemas import User
from backend.app.core.security import get_password_hash
from backend.app.api.routes import auth, results, inference as inference_route

app = FastAPI(title=settings.APP_NAME, version=settings.VERSION)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(results.router)
app.include_router(inference_route.router)


@app.on_event("startup")
async def startup():
    init_db()

    db = SessionLocal()
    try:
        existing = db.query(User).filter(User.username == "admin").first()
        if not existing:
            admin = User(
                username="admin",
                email="admin@underwater.ai",
                hashed_password=get_password_hash("admin123"),
                is_active=True,
            )
            db.add(admin)
            db.commit()
            print("Default admin user created (admin/admin123)")
    except Exception as e:
        print(f"Could not create default user: {e}")
        db.rollback()
    finally:
        db.close()

    from ml.pipeline import UnderwaterAIPipeline
    try:
        import torch
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        pipeline = UnderwaterAIPipeline(
            restoration_ckpt=settings.RESTORATION_CKPT,
            detection_weights=settings.DETECTION_WEIGHTS,
            device=device_str,
        )
        inference_route.set_pipeline(pipeline)
        print("Models loaded successfully.")
    except FileNotFoundError as e:
        print(f"Model files not found: {e}. Train first.")


@app.get("/api")
@app.get("/api/")
async def api_root():
    return {
        "message": f"{settings.APP_NAME} is running",
        "status": "online",
        "version": settings.VERSION,
        "pipeline_ready": inference_route.pipeline is not None,
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": inference_route.pipeline is not None}


# Mount frontend production assets BEFORE backend /static so /static/js & /static/css resolve cleanly
FRONTEND_BUILD = Path(settings.FRONTEND_BUILD_DIR)
if (FRONTEND_BUILD / "index.html").exists():
    for sub in ("js", "css", "media"):
        sub_dir = FRONTEND_BUILD / "static" / sub
        if sub_dir.exists():
            app.mount(f"/static/{sub}", StaticFiles(directory=str(sub_dir)), name=f"frontend_{sub}")
    samples_build = FRONTEND_BUILD / "samples"
    if samples_build.exists():
        app.mount("/samples", StaticFiles(directory=str(samples_build)), name="frontend_samples")

os.makedirs(settings.STATIC_DIR, exist_ok=True)
STATIC_ROOT = Path(settings.STATIC_DIR).parent
app.mount("/static", StaticFiles(directory=str(STATIC_ROOT)), name="static")


if (FRONTEND_BUILD / "index.html").exists():
    @app.get("/")
    async def serve_spa_root():
        return FileResponse(str(FRONTEND_BUILD / "index.html"))

    @app.get("/{full_path:path}")
    async def serve_spa_fallback(full_path: str):
        # Never swallow API or static routes
        if full_path.startswith(("api/", "static/", "samples/", "docs", "redoc", "openapi.json")):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = FRONTEND_BUILD / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_BUILD / "index.html"))
else:
    @app.get("/")
    async def root_fallback():
        return {
            "message": f"{settings.APP_NAME} is running",
            "status": "online",
            "version": settings.VERSION,
            "pipeline_ready": inference_route.pipeline is not None,
            "docs_url": "/docs",
            "health_url": "/health",
        }
