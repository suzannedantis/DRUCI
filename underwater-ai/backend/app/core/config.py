from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    APP_NAME: str = "Underwater AI API"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str = "sqlite:///./underwater_ai.db"
    MONGO_URL: str = "mongodb://localhost:27017"
    MONGO_DB: str = "underwater_ai"

    # Auth
    SECRET_KEY: str = "change-this-to-a-long-random-secret-key-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours

    # Models
    RESTORATION_CKPT: str = "D:\\Major Project\\underwater-ai\\LCS-Net\\checkpoints\\best.pt"
    DETECTION_WEIGHTS: str = "D:\\Major Project\\underwater-ai\\LCS-Net\\runs\\detect\\coral_unified_3class\\weights\\best.pt"
    STATIC_DIR: str = "static/results"

    # CORS
    ALLOWED_ORIGINS: list = [
        "http://localhost:3000",
        "https://your-app.vercel.app"
    ]

    class Config:
        env_file = ".env"

@lru_cache()
def get_settings() -> Settings:
    return Settings()

settings = get_settings()