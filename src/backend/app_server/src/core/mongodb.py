from motor.motor_asyncio import AsyncIOMotorClient

from src.config import settings

_client: AsyncIOMotorClient | None = None


def get_mongo_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        _client = AsyncIOMotorClient(settings.mongo_uri)
    return _client


def get_mongo_db():
    return get_mongo_client()[settings.mongo_database]


async def close_mongo():
    global _client
    if _client:
        _client.close()
        _client = None
