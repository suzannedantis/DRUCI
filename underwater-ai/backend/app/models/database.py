from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from motor.motor_asyncio import AsyncIOMotorClient
from backend.app.core.config import settings

# ── SQLite / SQLAlchemy ──────────────────────────────────────────
connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def init_db():
    from backend.app.models import schemas
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── MongoDB (Motor async with fast failover timeout) ─────────────
_mongo_client = None


def get_mongo_client():
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = AsyncIOMotorClient(
            settings.MONGO_URL,
            serverSelectionTimeoutMS=2000,
            connectTimeoutMS=2000,
        )
    return _mongo_client


def get_results_collection():
    client = get_mongo_client()
    return client[settings.MONGO_DB]["results"]


async def save_result_to_db(result: dict):
    collection = get_results_collection()
    await collection.insert_one(result)


async def fetch_result_from_db(result_id: str):
    collection = get_results_collection()
    doc = await collection.find_one({"id": result_id})
    if doc:
        doc.pop("_id", None)
    return doc
