from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class ProviderConfig(BaseModel):
    model: str
    base_url: str
    temperature: float = 0.2
    api_key_env: Optional[str] = None


class ModelConfig(BaseModel):
    default_provider: str = "ollama"
    openai: ProviderConfig
    openrouter: ProviderConfig
    groq: ProviderConfig
    ollama: ProviderConfig
