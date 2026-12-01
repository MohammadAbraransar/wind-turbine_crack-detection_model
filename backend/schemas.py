"""Pydantic request and response schemas for Backend API v1."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    username: str


class CreateSessionRequest(BaseModel):
    turbine_id: str = Field(..., min_length=1, max_length=64)
    blade_id: str = Field(default="BLADE-A", min_length=1, max_length=64)
    inspector_notes: str = Field(default="", max_length=2000)


class UpdateSessionRequest(BaseModel):
    status: Optional[str] = Field(default=None, pattern="^(active|completed|failed)$")
    review_status: Optional[str] = Field(default=None, pattern="^(pending_review|expert_review_required|reviewed|approved)$")
    inspector_notes: Optional[str] = Field(default=None, max_length=4000)


class DefectCreateRequest(BaseModel):
    tracking_id: str = Field(..., min_length=1, max_length=64)
    category: str = Field(..., min_length=1, max_length=64)
    confidence: float = Field(..., ge=0.0, le=1.0)
    preliminary_severity: str = Field(..., pattern="^(Low|Medium|High|Critical)$")
    requires_expert_review: bool = True
    bbox_xyxy: List[float] = Field(default_factory=list)
    area_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    observation_count: int = Field(default=1, ge=1)
    raw_image_path: Optional[str] = None
    annotated_image_path: Optional[str] = None


class ModelRegisterRequest(BaseModel):
    version: str = Field(..., min_length=1, max_length=64)
    architecture: str = Field(..., min_length=1, max_length=64)
    dataset_version: str = Field(default="unassigned", max_length=64)
    weights_path: str = Field(..., min_length=1, max_length=512)
    is_active: bool = False
    metrics_json: Dict[str, Any] = Field(default_factory=dict)


class NLPQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    conversation_key: str = Field(default="default", min_length=1, max_length=64)


class RoverDriveRequest(BaseModel):
    dir: str = Field(..., pattern="^(w|s|a|d|q|e)$")


class GimbalMoveRequest(BaseModel):
    dir: str = Field(..., pattern="^(pan_left|pan_right|tilt_up|tilt_down|center)$")
