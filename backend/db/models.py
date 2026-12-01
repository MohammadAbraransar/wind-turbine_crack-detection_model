"""SQLAlchemy ORM models for inspection sessions, defects, models, datasets, audit logs, and NLP chat."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class UserAccount(Base):
    __tablename__ = "user_accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="viewer")  # admin | inspector | viewer
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class DatasetVersionRecord(Base):
    __tablename__ = "dataset_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    total_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_size_mb: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    manifest_path: Mapped[str] = mapped_column(String(512), nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False, default="unassigned")
    weights_path: Mapped[str] = mapped_column(String(512), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deployment_status: Mapped[str] = mapped_column(String(32), default="registered", nullable=False)
    metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class InspectionSession(Base):
    __tablename__ = "inspection_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    turbine_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    blade_id: Mapped[str] = mapped_column(String(64), nullable=False, default="BLADE-A")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="unassigned")
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False, default="unassigned")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")  # active | completed | failed
    review_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending_review")
    inspector_notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    video_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    defects: Mapped[list["DefectRecord"]] = relationship(
        "DefectRecord", back_populates="session", cascade="all, delete-orphan"
    )


class DefectRecord(Base):
    __tablename__ = "defect_records"
    __table_args__ = (
        Index("ix_defect_session_cat", "session_id", "category"),
        Index("ix_defect_severity", "preliminary_severity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("inspection_sessions.id", ondelete="CASCADE"), nullable=False)
    tracking_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    preliminary_severity: Mapped[str] = mapped_column(String(32), nullable=False)
    requires_expert_review: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    bbox_json: Mapped[list[float]] = mapped_column(JSON, default=list, nullable=False)
    area_ratio: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    observation_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    raw_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    annotated_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="unassigned")
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)

    session: Mapped["InspectionSession"] = relationship("InspectionSession", back_populates="defects")


class NLPConversationRecord(Base):
    __tablename__ = "nlp_conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations_json: Mapped[list[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    action: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    resource: Mapped[str] = mapped_column(String(128), nullable=False)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False, default="success")
    details_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)


class SystemEvent(Base):
    __tablename__ = "system_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    component: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    level: Mapped[str] = mapped_column(String(16), nullable=False, default="INFO")
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
