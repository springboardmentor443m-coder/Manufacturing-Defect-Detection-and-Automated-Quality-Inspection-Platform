from sqlalchemy import String, Integer, Float, DateTime, ForeignKey, Text, Boolean
from sqlalchemy.orm import Mapped, mapped_column, relationship
from datetime import datetime, timezone
from app.db.database import Base
class User(Base):
 __tablename__='users'
 id:Mapped[int]=mapped_column(primary_key=True); email:Mapped[str]=mapped_column(String(255),unique=True,index=True)
 full_name:Mapped[str]=mapped_column(String(120)); hashed_password:Mapped[str]=mapped_column(String(255)); role:Mapped[str]=mapped_column(String(30),default='engineer')
 created_at:Mapped[datetime]=mapped_column(DateTime,default=lambda:datetime.now(timezone.utc))
class Inspection(Base):
 __tablename__='inspections'
 id:Mapped[int]=mapped_column(primary_key=True); user_id:Mapped[int|None]=mapped_column(ForeignKey('users.id'),nullable=True)
 category:Mapped[str]=mapped_column(String(40)); model_name:Mapped[str]=mapped_column(String(40)); model_version:Mapped[str]=mapped_column(String(100),default='unknown')
 filename:Mapped[str]=mapped_column(String(255)); original_path:Mapped[str]=mapped_column(Text); heatmap_path:Mapped[str|None]=mapped_column(Text,nullable=True)
 mask_path:Mapped[str|None]=mapped_column(Text,nullable=True); overlay_path:Mapped[str|None]=mapped_column(Text,nullable=True)
 anomaly_score:Mapped[float]=mapped_column(Float,default=0); defect_area_percent:Mapped[float]=mapped_column(Float,default=0)
 severity_score:Mapped[float]=mapped_column(Float,default=0); severity:Mapped[str]=mapped_column(String(30),default='low')
 decision:Mapped[str]=mapped_column(String(30),default='manual_review'); defect_type:Mapped[str|None]=mapped_column(String(100),nullable=True)
 latency_ms:Mapped[float]=mapped_column(Float,default=0); status:Mapped[str]=mapped_column(String(30),default='completed')
 created_at:Mapped[datetime]=mapped_column(DateTime,default=lambda:datetime.now(timezone.utc),index=True)
