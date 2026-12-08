from pydantic import BaseModel, ConfigDict
from datetime import datetime

class ORMBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)

class ProductCreate(BaseModel):
    product_code: str
    name: str
    category: str
    batch_number: str | None = None
    description: str | None = None

class ProductOut(ORMBase):
    id: int
    product_code: str
    name: str
    category: str
    batch_number: str | None
    created_at: datetime
