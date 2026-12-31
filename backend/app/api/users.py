from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.models.entities import User
from app.core.security import current_user, require_roles, hash_password

router = APIRouter(prefix='/users', tags=['User management'])

class UserCreate(BaseModel):
    email: EmailStr
    full_name: str
    password: str
    role: str = 'engineer'

class RoleUpdate(BaseModel):
    role: str

@router.get('')
def list_users(db: Session = Depends(get_db), admin: User = Depends(require_roles('admin'))):
    return [{'id': u.id, 'email': u.email, 'full_name': u.full_name, 'role': u.role, 'created_at': u.created_at.isoformat()} for u in db.query(User).order_by(User.created_at.desc()).all()]

@router.post('')
def create_user(data: UserCreate, db: Session = Depends(get_db), admin: User = Depends(require_roles('admin'))):
    if data.role not in ('engineer', 'supervisor', 'admin'):
        raise HTTPException(400, 'Role must be engineer, supervisor or admin')
    if len(data.password) < 8:
        raise HTTPException(400, 'Password must contain at least 8 characters')
    if db.query(User).filter_by(email=data.email).first():
        raise HTTPException(409, 'Email already registered')
    user = User(email=data.email, full_name=data.full_name, hashed_password=hash_password(data.password), role=data.role)
    db.add(user); db.commit(); db.refresh(user)
    return {'id': user.id, 'email': user.email, 'full_name': user.full_name, 'role': user.role}

@router.patch('/{user_id}/role')
def update_role(user_id: int, data: RoleUpdate, db: Session = Depends(get_db), admin: User = Depends(require_roles('admin'))):
    if data.role not in ('engineer', 'supervisor', 'admin'):
        raise HTTPException(400, 'Role must be engineer, supervisor or admin')
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, 'User not found')
    if user.id == admin.id and data.role != 'admin':
        raise HTTPException(400, 'You cannot remove your own administrator role')
    user.role = data.role; db.commit(); db.refresh(user)
    return {'id': user.id, 'email': user.email, 'role': user.role}
