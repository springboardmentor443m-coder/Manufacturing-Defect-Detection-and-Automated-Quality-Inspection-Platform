from datetime import datetime,timedelta,timezone
from jose import jwt,JWTError
from passlib.context import CryptContext
from fastapi import Depends,HTTPException,status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from app.core.config import settings
from app.db.database import get_db
from app.models.entities import User
pwd=CryptContext(schemes=['bcrypt'],deprecated='auto'); oauth=OAuth2PasswordBearer(tokenUrl='/api/auth/login')
def hash_password(p): return pwd.hash(p)
def verify_password(p,h): return pwd.verify(p,h)
def create_token(user): return jwt.encode({'sub':str(user.id),'role':user.role,'exp':datetime.now(timezone.utc)+timedelta(minutes=settings.access_token_expire_minutes)},settings.secret_key,algorithm='HS256')
def current_user(token:str=Depends(oauth),db:Session=Depends(get_db)):
 try: uid=int(jwt.decode(token,settings.secret_key,algorithms=['HS256'])['sub'])
 except Exception: raise HTTPException(status_code=401,detail='Invalid or expired token')
 user=db.get(User,uid)
 if not user: raise HTTPException(status_code=401,detail='User not found')
 return user
def require_roles(*roles):
 def dep(user:User=Depends(current_user)):
  if user.role not in roles: raise HTTPException(status_code=403,detail='Insufficient role')
  return user
 return dep
