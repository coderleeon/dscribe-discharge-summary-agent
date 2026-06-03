"""
Unified LLM client supporting OpenAI, Anthropic, and Google Gemini.

All clinical extraction tools route through this module so the provider
can be swapped without changing tool code.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

import structlog

from dscribe.config import settings

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _extract_json(text: str) -> dict:
    """Robustly extract a JSON object from LLM output.

    Handles:
    * Raw JSON
    * JSON inside ```json ... ``` code fences
    * JSON embedded in surrounding prose
    * Trailing commas in arrays/objects
    """
    text = text.strip()

    # Clean trailing commas before trying to parse
    def clean_json(s: str) -> str:
        s = re.sub(r",\s*\}", "}", s)
        s = re.sub(r",\s*\]", "]", s)
        return s

    # 1. Direct parse
    try:
        return json.loads(clean_json(text))
    except json.JSONDecodeError:
        pass

    # 2. Strip markdown fence
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(clean_json(fence_match.group(1)))
        except json.JSONDecodeError:
            pass

    # 3. Find first {...} or [...] block
    brace_match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(clean_json(brace_match.group(1)))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Cannot extract JSON from LLM output:\n{text[:300]}")


def _retry(fn, max_retries: int, base_delay: float) -> Any:
    """Run *fn* with exponential-backoff retry on any Exception."""
    last_exc: Exception = RuntimeError("No attempts made")
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries - 1:
                delay = base_delay * (2**attempt)
                log.warning(
                    "llm_retry",
                    attempt=attempt + 1,
                    max=max_retries,
                    delay=delay,
                    error=str(exc),
                )
                time.sleep(delay)
    raise last_exc


# ─────────────────────────────────────────────────────────────────────────────
# Provider implementations
# ─────────────────────────────────────────────────────────────────────────────


class OpenAIClient:
    """Wrapper around the OpenAI Python SDK."""

    def __init__(self) -> None:
        from openai import OpenAI  # type: ignore[import-untyped]

        self._client = OpenAI(api_key=settings.openai_api_key or None)
        self._model = settings.openai_model

    # ── Text completions ──────────────────────────────────────────────

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        response_format: Optional[str] = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if response_format == "json":
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    def complete_json(self, system: str, user: str, temperature: float = 0.0) -> dict:
        raw = self.complete(system, user, temperature, response_format="json")
        return _extract_json(raw)

    # ── Vision / OCR ─────────────────────────────────────────────────

    def ocr_image(self, image_bytes: bytes, prompt: str = "") -> str:
        """Send an image (PNG/JPEG bytes) to the vision model and return text."""
        b64 = base64.b64encode(image_bytes).decode()
        prompt = prompt or (
            "Extract ALL text from this medical document image exactly as written. "
            "Preserve headings, labels, values, and formatting. "
            "Do not add or infer anything not visible in the image."
        )
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        )
        return resp.choices[0].message.content or ""


class AnthropicClient:
    """Wrapper around the Anthropic Python SDK."""

    def __init__(self) -> None:
        import anthropic  # type: ignore[import-untyped]

        self._client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key or None
        )
        self._model = settings.anthropic_model

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        response_format: Optional[str] = None,
    ) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text if resp.content else ""

    def complete_json(self, system: str, user: str, temperature: float = 0.0) -> dict:
        raw = self.complete(system, user, temperature)
        return _extract_json(raw)

    def ocr_image(self, image_bytes: bytes, prompt: str = "") -> str:
        import anthropic  # type: ignore[import-untyped]

        b64 = base64.b64encode(image_bytes).decode()
        prompt = prompt or (
            "Extract ALL text from this medical document image exactly as written."
        )
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return resp.content[0].text if resp.content else ""


class GoogleClient:
    """Wrapper around the Google GenAI Python SDK (google-genai v2)."""

    def __init__(self) -> None:
        import google.genai as genai  # type: ignore[import-untyped]
        import google.genai.types as gtypes  # type: ignore[import-untyped]

        self._genai = genai
        self._gtypes = gtypes
        self._client = genai.Client(api_key=settings.google_api_key or None)
        self._model = settings.google_model

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        response_format: Optional[str] = None,
    ) -> str:
        config = self._gtypes.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
        )
        resp = self._client.models.generate_content(
            model=self._model,
            contents=user,
            config=config,
        )
        return resp.text or ""

    def complete_json(self, system: str, user: str, temperature: float = 0.0) -> dict:
        raw = self.complete(system, user, temperature)
        return _extract_json(raw)

    def ocr_image(self, image_bytes: bytes, prompt: str = "") -> str:
        import io

        from PIL import Image  # type: ignore[import-untyped]

        prompt = prompt or (
            "Extract ALL text from this medical document image exactly as written. "
            "Preserve headings, labels, values, and formatting."
        )
        img = Image.open(io.BytesIO(image_bytes))
        resp = self._client.models.generate_content(
            model=self._model,
            contents=[prompt, img],
        )
        return resp.text or ""

    def ocr_pdf_file(self, pdf_path: str) -> str:
        """Upload a PDF to Gemini and extract all text in one shot."""
        path = Path(pdf_path)
        uploaded = self._client.files.upload(
            file=path,
            config=self._gtypes.UploadFileConfig(
                display_name=path.name,
                mime_type="application/pdf",
            ),
        )
        prompt = (
            "This is a scanned medical patient chart. "
            "For each page, output the page number followed by all text exactly as written. "
            "Format: [PAGE N]\\n<text>\\n. "
            "Do not add, infer, or summarise. Extract verbatim."
        )
        resp = self._client.models.generate_content(
            model=self._model,
            contents=[uploaded, prompt],
        )
        # Clean up uploaded file
        try:
            self._client.files.delete(name=uploaded.name)
        except Exception:  # noqa: BLE001
            pass
        return resp.text or ""


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

_client_cache: dict[str, Any] = {}


def get_llm_client():
    """Return a cached LLM client for the configured provider."""
    provider = settings.llm_provider
    if provider not in _client_cache:
        if provider == "openai":
            _client_cache[provider] = OpenAIClient()
        elif provider == "anthropic":
            _client_cache[provider] = AnthropicClient()
        elif provider == "google":
            _client_cache[provider] = GoogleClient()
        else:
            raise ValueError(f"Unknown LLM provider: {provider!r}")
        log.info("llm_client_created", provider=provider)
    return _client_cache[provider]


def llm_complete(
    system: str,
    user: str,
    temperature: float = 0.0,
    response_format: Optional[str] = None,
) -> str:
    """Run a text completion with retry."""
    client = get_llm_client()

    def _call() -> str:
        return client.complete(system, user, temperature, response_format)

    return _retry(_call, settings.max_retries, settings.retry_base_delay)


def llm_complete_json(
    system: str, user: str, temperature: float = 0.0
) -> dict:
    """Run a JSON-structured completion with retry."""
    client = get_llm_client()

    def _call() -> dict:
        return client.complete_json(system, user, temperature)

    return _retry(_call, settings.max_retries, settings.retry_base_delay)


def llm_ocr_image(image_bytes: bytes, prompt: str = "") -> str:
    """OCR a single image page with retry."""
    client = get_llm_client()

    def _call() -> str:
        return client.ocr_image(image_bytes, prompt)

    return _retry(_call, settings.max_retries, settings.retry_base_delay)


def extract_json(text: str) -> dict:
    """Public export of the JSON extractor."""
    return _extract_json(text)
