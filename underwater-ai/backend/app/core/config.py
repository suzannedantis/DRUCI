from pathlib import Path
from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    APP_NAME: str = "Underwater AI API"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'underwater_ai.db').as_posix()}"
    MONGO_URL: str = "mongodb://localhost:27017"
    MONGO_DB: str = "underwater_ai"

    # Auth
    SECRET_KEY: str = "change-this-to-a-long-random-secret-key-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 30  # 30 days

    # Models & Directories (portable relative paths, overridable via env)
    RESTORATION_CKPT: str = str(BASE_DIR / "LCS-Net" / "checkpoints" / "best.pt")
    DETECTION_WEIGHTS: str = str(
        BASE_DIR / "LCS-Net" / "runs" / "detect" / "coral_unified_3class" / "weights" / "best.pt"
    )
    STATIC_DIR: str = str(BASE_DIR / "static" / "results")
    SAMPLES_DIR: str = str(BASE_DIR / "static" / "samples")
    FRONTEND_BUILD_DIR: str = str(BASE_DIR / "frontend" / "build")
    MAX_UPLOAD_MB: int = 20

    # CORS
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
    ]
    ALLOWED_ORIGIN_REGEX: Optional[str] = None

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
