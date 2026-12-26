"""Configuración de la aplicación, leída de variables de entorno (prefijo RAG_)."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["ollama", "openai_compatible", "anthropic"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
# Texto visible de la página: vacío es un error de configuración, no una opción (RF-05).
WebText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ConfigurationError(RuntimeError):
    """Falta o es inválida una variable de entorno necesaria (RF-04)."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    app_name: str = "RAG Assistant"
    environment: str = "development"
    # Página de chat (RF-05): presentan los documentos ingestados; por defecto, los de Kubernetes.
    web_title: WebText = "Asistente de documentación"
    web_description: WebText = (
        "Responde solo con la documentación de Kubernetes en español y cita cada fuente."
    )
    web_hint: WebText = (
        "Prueba con «¿Qué es un Pod?» o «¿En qué se diferencia un Deployment de un StatefulSet?»."
    )
    # Logs (RNF-04): JSON por defecto; `text` es más legible al desarrollar.
    log_format: Literal["json", "text"] = "json"
    log_level: LogLevel = "INFO"
    # Sin valor por defecto: las credenciales solo llegan por el entorno (RNF-02).
    database_url: str | None = None
    ollama_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "bge-m3"
    embedding_batch_size: int = 32
    # LLM (RF-04): sin modelo ni tope, se usan los valores por defecto del proveedor.
    llm_provider: LLMProviderName = "ollama"
    llm_model: str | None = None
    llm_max_tokens: int | None = None
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    # Juez de `rag-eval` (RF-06): mismos campos que el LLM; sin proveedor, el juez es el LLM.
    judge_provider: LLMProviderName | None = None
    judge_model: str | None = None
    judge_max_tokens: int | None = None
    judge_api_key: SecretStr | None = None
    judge_base_url: str | None = None
    retrieval_k: int = 4
    # Búsqueda híbrida (vector + texto completo en español); false = solo vector.
    hybrid_search: bool = True
    relevance_threshold: float = 0.45


@lru_cache
def get_settings() -> Settings:
    return Settings()
