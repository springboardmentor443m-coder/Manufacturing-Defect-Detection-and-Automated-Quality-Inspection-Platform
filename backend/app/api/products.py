from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.models import Product
from app.schemas.common import ProductCreate, ProductOut

router = APIRouter(prefix="/api/products", tags=["Products"])

@router.get("", response_model=list[ProductOut])
def list_products(db: Session = Depends(get_db)):
    return db.query(Product).order_by(Product.id.desc()).all()

@router.post("", response_model=ProductOut)
def create_product(payload: ProductCreate, db: Session = Depends(get_db)):
    if db.query(Product).filter_by(product_code=payload.product_code).first():
        raise HTTPException(409, "Product code already exists")
    product = Product(**payload.model_dump())
    db.add(product); db.commit(); db.refresh(product)
    return product

@router.delete("/{product_id}")
def delete_product(product_id: int, db: Session = Depends(get_db)):
    product = db.get(Product, product_id)
    if not product: raise HTTPException(404, "Product not found")
    db.delete(product); db.commit()
    return {"message": "Product deleted"}
