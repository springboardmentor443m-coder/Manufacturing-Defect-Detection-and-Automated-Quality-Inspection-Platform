from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


class UserCreate(BaseModel):
    full_name: str = Field(min_length=1, max_length=255)
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)

    @field_validator("full_name")
    @classmethod
    def full_name_must_not_be_blank(cls, value: str):
        value = value.strip()
        if not value:
            raise ValueError("Full name cannot be blank")
        return value


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: dict


class InspectionResult(BaseModel):
    id: int
    user_id: int
    file_name: str
    status: str
    defect_type: Optional[str] = None
    confidence: Optional[float] = None
    type_review_required: Optional[bool] = None
    severity: Optional[str] = None
    product: Optional[str] = None
    classification_score: Optional[float] = None
    score: Optional[float] = None
    threshold: Optional[float] = None
    defect_area_pct: Optional[float] = None
    type_confidence: Optional[float] = None
    severity_score: Optional[float] = None
    action: Optional[str] = None
    model_status: Optional[str] = None
    regions: List[Dict[str, int]] = Field(default_factory=list)
    notes: Optional[str] = None
    created_at: Optional[datetime] = None
    analysis: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True
