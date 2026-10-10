from sqlalchemy import Column, Integer, String, Boolean, DateTime
from sqlalchemy.sql import func
from backend.app.models.database import Base
from pydantic import BaseModel

# ── SQLAlchemy ORM Model (the actual DB table) ──────────────────
class User(Base):
    __tablename__ = "users"
    __table_args__ = {'extend_existing': True}   # prevents duplicate table error

    id              = Column(Integer, primary_key=True, index=True)
    username        = Column(String, unique=True, index=True, nullable=False)
    email           = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    is_active       = Column(Boolean, default=True)
    created_at      = Column(DateTime(timezone=True), server_default=func.now())


# ── Pydantic Schemas (for request/response validation) ──────────
class UserCreate(BaseModel):
    username: str
    email: str
    password: str

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    is_active: bool

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

class TokenData(BaseModel):
    username: str | None = None

# ── Inference / Processing Schemas ──────────────────────────────
from typing import List, Optional
from pydantic import BaseModel

class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]

class ImageMetrics(BaseModel):
    PSNR: Optional[float] = None
    SSIM: Optional[float] = None
    UIQM: Optional[float] = None

class ProcessResponse(BaseModel):
    success: bool
    result_id: str
    restored_url: str
    annotated_url: str
    detections: List[DetectionResult] = []
    metrics: Optional[ImageMetrics] = None
    message: Optional[str] = None