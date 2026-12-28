from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), default="qa_engineer")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    inspections = relationship("Inspection", back_populates="user")


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    file_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    status = Column(String(50), default="pending")
    defect_type = Column(String(100), nullable=True)
    confidence = Column(Float, nullable=True)
    type_review_required = Column(Boolean, nullable=True)
    severity = Column(String(50), nullable=True)
    product = Column(String(100), nullable=True)
    classification_score = Column(Float, nullable=True)
    score = Column(Float, nullable=True)
    threshold = Column(Float, nullable=True)
    defect_area_pct = Column(Float, nullable=True)
    type_confidence = Column(Float, nullable=True)
    severity_score = Column(Float, nullable=True)
    action = Column(String(50), nullable=True)
    model_status = Column(String(50), nullable=True)
    regions_json = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="inspections")
