from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LIVE_FLAGS = (
    "live_retrieval_enabled",
    "gemini_enabled",
    "cerebras_enabled",
    "groq_enabled",
    "openrouter_enabled",
    "okmd_enabled",
    "thaillm_enabled",
)


class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str = "sqlite:///./data/vericlaim.db"
    # When unset, this resolves to false in live mode; see resolve_mock_provider.
    mock_provider_enabled: bool = True
    live_retrieval_enabled: bool = False
    public_demo_only: bool = False
    api_access_token: SecretStr | None = None
    default_provider: str = "mock"
    log_level: str = "INFO"
    cors_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    gemini_enabled: bool = False
    cerebras_api_key: SecretStr | None = None
    cerebras_enabled: bool = False
    cerebras_model: str = "gpt-oss-120b"
    groq_api_key: SecretStr | None = None
    groq_enabled: bool = False
    groq_model: str = "openai/gpt-oss-20b"
    openrouter_api_key: SecretStr | None = None
    openrouter_enabled: bool = False
    openrouter_model: str = "openrouter/free"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-flash-lite-latest"
    okmd_api_key: SecretStr | None = None
    okmd_enabled: bool = False
    okmd_model: str = "deepseek-v4-flash"
    thaillm_api_key: SecretStr | None = None
    thaillm_enabled: bool = False
    thaillm_model: str = "OpenThaiGPT-ThaiLLM-8B-Instruct-v7.2"
    allow_non_reproducible_openrouter: bool = False
    max_atomic_claims_per_request: int = Field(default=8, ge=1, le=16)
    max_retrieval_queries_per_request: int = Field(default=16, ge=1, le=32)
    max_evidence_candidates_per_request: int = Field(default=32, ge=1, le=64)
    max_provider_calls_per_request: int = Field(default=8, ge=0, le=16)
    request_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    max_verify_requests_per_minute: int = Field(default=30, ge=1, le=1000)
    rate_limit_backend: Literal["memory", "database"] = "memory"
    rate_limit_peer_secret: SecretStr | None = None
    run_retention_days: int = Field(default=30, ge=1, le=365)
    run_retention_purge_enabled: bool = True
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    @property
    def live_mode(self) -> bool:
        """True when a run may be presented as real evidence rather than a fixture demo."""
        hosted = self.app_env.lower() in ("production", "staging")
        return any(getattr(self, name) for name in LIVE_FLAGS) or (
            hosted and not self.public_demo_only
        )

    @model_validator(mode="after")
    def resolve_mock_provider(self) -> Self:
        # Demo mode reports its own conflicts in require_secret_for_database_rate_limit.
        if self.public_demo_only or not self.live_mode:
            return self
        if "mock_provider_enabled" not in self.model_fields_set:
            self.mock_provider_enabled = False
        if self.mock_provider_enabled:
            raise ValueError(
                "MOCK_PROVIDER_ENABLED=true conflicts with live mode (a live provider, live "
                "retrieval, or a non-demo production/staging API); set it to false"
            )
        if self.default_provider == "mock" and "default_provider" in self.model_fields_set:
            raise ValueError(
                "DEFAULT_PROVIDER=mock conflicts with live mode; name a live provider or unset it"
            )
        return self

    @model_validator(mode="after")
    def require_secret_for_database_rate_limit(self) -> Self:
        token = secret_value(self.api_access_token)
        if token is not None and len(token) < 32:
            raise ValueError("API_ACCESS_TOKEN must be at least 32 characters")
        if self.app_env.lower() in ("production", "staging"):
            if not self.public_demo_only and token is None:
                raise ValueError(
                    "Production non-demo API requires API_ACCESS_TOKEN "
                    "(32+ characters); or enable PUBLIC_DEMO_ONLY"
                )
        if self.public_demo_only:
            if (
                not self.mock_provider_enabled
                or self.default_provider != "mock"
                or self.live_retrieval_enabled
                or self.gemini_enabled
                or self.cerebras_enabled
                or self.groq_enabled
                or self.openrouter_enabled
                or self.okmd_enabled
                or self.thaillm_enabled
            ):
                raise ValueError(
                    "Public demo requires mock provider only, with live providers "
                    "and retrieval disabled"
                )
        if self.rate_limit_backend == "database":
            secret = secret_value(self.rate_limit_peer_secret)
            if secret is None or len(secret) < 32:
                raise ValueError(
                    "RATE_LIMIT_PEER_SECRET must be at least 32 characters "
                    "when RATE_LIMIT_BACKEND=database"
                )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def secret_value(value: SecretStr | str | None) -> str | None:
    """Return a configured secret only at an outbound provider boundary."""
    if value is None:
        return None
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return value or None
