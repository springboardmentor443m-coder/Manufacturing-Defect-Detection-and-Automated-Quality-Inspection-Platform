from fastapi import APIRouter,Depends,HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel,EmailStr
from sqlalchemy.orm import Session
from sqlalchemy import func
from app.db.database import get_db
from app.models.entities import User
from app.core.security import hash_password,verify_password,create_token,current_user
router=APIRouter(prefix='/auth',tags=['Authentication'])
class Register(BaseModel): email:EmailStr; full_name:str; password:str; role:str='engineer'
@router.post('/register')
def register(data:Register,db:Session=Depends(get_db)):
 if len(data.password)<8: raise HTTPException(400,'Password must contain at least 8 characters')
 if db.query(User).filter_by(email=data.email).first(): raise HTTPException(409,'Email already registered')
 # First account bootstraps as admin. Public registration cannot grant elevated roles.
 role='admin' if db.query(func.count(User.id)).scalar()==0 else 'engineer'
 u=User(email=data.email,full_name=data.full_name,hashed_password=hash_password(data.password),role=role); db.add(u); db.commit(); db.refresh(u)
 return {'id':u.id,'email':u.email,'full_name':u.full_name,'role':u.role}
@router.post('/login')
def login(form:OAuth2PasswordRequestForm=Depends(),db:Session=Depends(get_db)):
 u=db.query(User).filter_by(email=form.username).first()
 if not u or not verify_password(form.password,u.hashed_password): raise HTTPException(401,'Incorrect email or password')
 return {'access_token':create_token(u),'token_type':'bearer','user':{'id':u.id,'email':u.email,'full_name':u.full_name,'role':u.role}}
@router.get('/me')
def me(u:User=Depends(current_user)): return {'id':u.id,'email':u.email,'full_name':u.full_name,'role':u.role}
