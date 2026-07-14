from fastapi import APIRouter

from src.api.v1.auth import router as auth_router
from src.api.v1.dogs import router as dogs_router
from src.api.v1.patrols import router as patrols_router
from src.api.v1.threats import router as threats_router
from src.api.v1.settings import router as settings_router

router = APIRouter()

router.include_router(auth_router)
router.include_router(dogs_router)
router.include_router(patrols_router)
router.include_router(threats_router)
router.include_router(settings_router)


@router.get("/health")
async def health_check():
    return {"status": "ok", "service": "go2-app-server"}
