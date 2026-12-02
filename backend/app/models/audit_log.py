from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.db.base_class import Base


class DecisionAuditLog(Base):
    __tablename__ = "decision_audit_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    inspection_id = Column(
        Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True
    )
    action = Column(String(50), nullable=False)  # auto_decision | confirm | override | resolve | re_evaluate
    previous_decision = Column(String(50), nullable=True)
    new_decision = Column(String(50), nullable=False)
    severity_score = Column(Float, nullable=True)
    severity_level = Column(String(30), nullable=True)
    severity_mode = Column(String(30), nullable=True)
    config_version = Column(String(50), nullable=True)
    actor_type = Column(String(20), nullable=False, default="system")  # system | user
    actor_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    actor_role = Column(String(50), nullable=True)
    comment = Column(String(1000), nullable=True)
    inputs_snapshot = Column(JSON, nullable=True)
    outputs_snapshot = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    inspection = relationship("Inspection", back_populates="audit_logs")
    actor_user = relationship("User")
