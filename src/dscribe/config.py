"""Configuration management for Dscribe."""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    """Central configuration loaded from environment / .env file."""

    # ── LLM provider ──────────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic", "google"] = "openai"

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-20241022", alias="ANTHROPIC_MODEL"
    )

    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    google_model: str = Field(default="gemini-2.5-flash", alias="GOOGLE_MODEL")

    # ── Agent control ─────────────────────────────────────────────────
    max_iterations: int = Field(default=20, alias="MAX_ITERATIONS")
    max_retries: int = Field(default=3, alias="MAX_RETRIES")
    retry_base_delay: float = Field(default=1.0, alias="RETRY_BASE_DELAY")

    # ── OCR ───────────────────────────────────────────────────────────
    ocr_method: Literal["vision_llm", "tesseract", "auto"] = Field(
        default="vision_llm", alias="OCR_METHOD"
    )

    # ── Directories ───────────────────────────────────────────────────
    patient_data_dir: str = Field(default="patient_data", alias="PATIENT_DATA_DIR")
    outputs_dir: str = Field(default="outputs", alias="OUTPUTS_DIR")
    traces_dir: str = Field(default="traces", alias="TRACES_DIR")
    reports_dir: str = Field(default="reports", alias="REPORTS_DIR")

    # ── Logging ───────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    model_config = {"populate_by_name": True, "env_file": ".env"}

    @field_validator("llm_provider", mode="before")
    @classmethod
    def lower_provider(cls, v: str) -> str:
        return v.lower()

    def active_api_key(self) -> str:
        """Return the API key for the currently active provider."""
        if self.llm_provider == "openai":
            return self.openai_api_key
        if self.llm_provider == "anthropic":
            return self.anthropic_api_key
        return self.google_api_key

    def active_model(self) -> str:
        """Return the model name for the currently active provider."""
        if self.llm_provider == "openai":
            return self.openai_model
        if self.llm_provider == "anthropic":
            return self.anthropic_model
        return self.google_model


settings = Settings()
