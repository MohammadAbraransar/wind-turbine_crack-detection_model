"""Centralized, validated application configuration (zero hardcoded machine settings)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or invalid at startup."""


def _find_env_file() -> Optional[str]:
    explicit = os.environ.get("WTI_ENV_FILE")
    if explicit is not None:
        return explicit if Path(explicit).is_file() else None
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        return str(cwd_env)
    project_env = Path(__file__).resolve().parent.parent / ".env"
    if project_env.is_file():
        return str(project_env)
    return None


class AppSettings(BaseSettings):
    """Validated settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=_find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # Environment
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LOG_FORMAT: Literal["json", "text"] = "json"

    # Storage (512 GB SSD)
    STORAGE_ROOT: Path = Field(
        ...,
        description="Primary storage root path on external 512 GB SSD or configured disk.",
    )
    STORAGE_WARN_FREE_GB: float = Field(default=10.0, gt=0.0)
    STORAGE_MIN_FREE_GB: float = Field(default=2.0, gt=0.0)

    # Raspberry Pi Rover
    ROVER_BASE_URL: str = ""
    ROVER_CAM_STREAM_URL: str = ""
    ROVER_ESP32_IP: str = ""
    ROVER_HOST: str = "0.0.0.0"
    ROVER_PORT: int = Field(default=8000, ge=1, le=65535)

    ROVER_CAM_WIDTH: int = Field(default=640, ge=160, le=9248)
    ROVER_CAM_HEIGHT: int = Field(default=480, ge=120, le=6944)
    ROVER_CAM_AF_MODE: Literal["Manual", "Auto", "Continuous"] = "Continuous"
    ROVER_STREAM_WAIT_TIMEOUT_SEC: float = Field(default=2.0, gt=0.1)

    ROVER_GIMBAL_I2C_ADDR: str = "0x40"
    ROVER_GIMBAL_PWM_FREQ: int = Field(default=50, ge=24, le=1526)
    ROVER_GIMBAL_PAN_CHANNEL: int = Field(default=0, ge=0, le=15)
    ROVER_GIMBAL_TILT_CHANNEL: int = Field(default=1, ge=0, le=15)
    ROVER_GIMBAL_SERVO_MIN: int = Field(default=110, ge=50, le=1000)
    ROVER_GIMBAL_SERVO_MAX: int = Field(default=510, ge=100, le=1000)
    ROVER_GIMBAL_STEP_DEG: int = Field(default=5, ge=1, le=45)

    ROVER_LED_ENABLED: bool = False
    ROVER_LED_PCA9685_CHANNEL: Optional[int] = None
    ROVER_LED_GPIO_PIN: Optional[int] = None
    ROVER_CONTROL_TOKEN: str = ""

    # Backend API
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = Field(default=8080, ge=1, le=65535)
    BACKEND_CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Database
    DATABASE_URL: str = Field(
        ...,
        description="SQLAlchemy connection string (SQLite or PostgreSQL).",
    )

    # Security
    JWT_SECRET_KEY: str = Field(..., min_length=16)
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60, ge=5, le=1440)
    DEFAULT_ADMIN_USERNAME: str = ""
    DEFAULT_ADMIN_PASSWORD: str = ""

    # Inference / GPU
    INFERENCE_HOST: str = "0.0.0.0"
    INFERENCE_PORT: int = Field(default=8090, ge=1, le=65535)
    INFERENCE_SERVICE_URL: str = ""
    INFERENCE_API_KEY: str = ""

    COMPUTE_DEVICE: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    CUDA_VISIBLE_DEVICES: str = ""
    ENABLE_AMP: bool = True
    INFERENCE_QUEUE_MAXSIZE: int = Field(default=2, ge=1, le=32)
    INFERENCE_CONFIDENCE_THRESHOLD: float = Field(default=0.35, ge=0.05, le=0.99)
    INFERENCE_IOU_THRESHOLD: float = Field(default=0.45, ge=0.05, le=0.95)
    TRACKER_IOU_THRESHOLD: float = Field(default=0.30, ge=0.05, le=0.95)
    TRACKER_MAX_MISSED_FRAMES: int = Field(default=15, ge=1, le=300)

    ACTIVE_MODEL_WEIGHTS: str = ""
    ACTIVE_MODEL_METADATA: str = ""

    # Training
    TRAIN_BATCH_SIZE: str = "auto"
    TRAIN_NUM_WORKERS: str = "auto"
    TRAIN_EPOCHS: int = Field(default=50, ge=1, le=1000)
    TRAIN_LR: float = Field(default=0.0005, gt=0.0, lt=1.0)
    TRAIN_IMAGE_SIZE: int = Field(default=640, ge=128, le=2048)
    TRAIN_RANDOM_SEED: int = 42

    # NLP / RAG
    LLM_PROVIDER: Literal["gemini", "openai", "none"] = "gemini"
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = ""
    OPENAI_MODEL: str = ""
    RAG_TOP_K: int = Field(default=5, ge=1, le=20)
    RAG_MIN_RELEVANCE_SCORE: float = Field(default=0.18, ge=0.0, le=1.0)
    RAG_MAX_HISTORY_TURNS: int = Field(default=8, ge=1, le=50)
    RAG_VECTOR_STORE_DIR: str = ""

    # Dataset credentials (optional)
    KAGGLE_USERNAME: str = ""
    KAGGLE_KEY: str = ""
    HF_TOKEN: str = ""

    @field_validator("ROVER_LED_PCA9685_CHANNEL", "ROVER_LED_GPIO_PIN", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v):
        if v == "" or v is None:
            return None
        return int(v)

    @field_validator("STORAGE_ROOT", mode="before")
    @classmethod
    def _expand_storage_root(cls, v):
        if not v or str(v).strip() == "":
            raise ValueError("STORAGE_ROOT is required and cannot be empty.")
        return Path(str(v)).expanduser()

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "AppSettings":
        if self.STORAGE_MIN_FREE_GB >= self.STORAGE_WARN_FREE_GB:
            raise ValueError("STORAGE_MIN_FREE_GB must be less than STORAGE_WARN_FREE_GB.")
        if self.ROVER_GIMBAL_SERVO_MIN >= self.ROVER_GIMBAL_SERVO_MAX:
            raise ValueError("ROVER_GIMBAL_SERVO_MIN must be less than ROVER_GIMBAL_SERVO_MAX.")
        if "<" in self.ROVER_BASE_URL or "<" in self.ROVER_CAM_STREAM_URL:
            if self.APP_ENV == "production":
                raise ValueError("Placeholder '<...>' detected in Rover URLs in production mode.")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.BACKEND_CORS_ORIGINS.split(",") if o.strip()]

    @property
    def gimbal_i2c_address_int(self) -> int:
        return int(self.ROVER_GIMBAL_I2C_ADDR, 16)

    @property
    def resolved_rag_dir(self) -> Path:
        if self.RAG_VECTOR_STORE_DIR:
            return Path(self.RAG_VECTOR_STORE_DIR)
        return self.STORAGE_ROOT / "rag_index"


def load_settings(strict: bool = True) -> AppSettings:
    """Load and validate application settings, raising a clear error if invalid."""
    try:
        return AppSettings(_env_file=_find_env_file())
    except Exception as exc:
        if strict:
            raise ConfigurationError(
                "Startup configuration validation failed. "
                "Ensure `.env` (copied from `.env.example`) or required environment variables "
                "(STORAGE_ROOT, DATABASE_URL, JWT_SECRET_KEY) are set.\n"
                f"Details: {exc}"
            ) from exc
        raise


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Cached singleton settings accessor."""
    return load_settings(strict=True)
