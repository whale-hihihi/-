from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.dependencies import get_current_user, get_db
from src.models import Dog
from src.schemas.dog import DogCreate, DogResponse, DogUpdate

router = APIRouter(prefix="/dogs", tags=["dogs"])


@router.get("", response_model=list[DogResponse])
async def list_dogs(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Dog).order_by(Dog.created_at))
    return result.scalars().all()


@router.post("", response_model=DogResponse, status_code=201)
async def create_dog(
    body: DogCreate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dog = Dog(**body.model_dump())
    db.add(dog)
    await db.commit()
    await db.refresh(dog)
    return dog


@router.get("/{dog_id}", response_model=DogResponse)
async def get_dog(
    dog_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Dog).where(Dog.id == dog_id))
    dog = result.scalar_one_or_none()
    if not dog:
        raise HTTPException(status_code=404, detail="机器狗不存在")
    return dog


@router.put("/{dog_id}", response_model=DogResponse)
async def update_dog(
    dog_id: str,
    body: DogUpdate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Dog).where(Dog.id == dog_id))
    dog = result.scalar_one_or_none()
    if not dog:
        raise HTTPException(status_code=404, detail="机器狗不存在")

    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(dog, key, value)
    await db.commit()
    await db.refresh(dog)
    return dog


@router.delete("/{dog_id}", status_code=204)
async def delete_dog(
    dog_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Dog).where(Dog.id == dog_id))
    dog = result.scalar_one_or_none()
    if not dog:
        raise HTTPException(status_code=404, detail="机器狗不存在")
    await db.delete(dog)
    await db.commit()
