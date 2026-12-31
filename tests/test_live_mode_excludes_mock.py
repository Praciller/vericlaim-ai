"""Mock output must never stand in for a live provider, and demo mode must keep working."""

import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from vericlaim.config import Settings
from vericlaim.domain.models import ProviderErrorCategory
from vericlaim.providers.base import MockProvider, ProviderException
from vericlaim.providers.router import PROVIDER_ORDER, ProviderRouter
from vericlaim.workflow import VerificationWorkflow

TOKEN = "test-only-private-api-bearer-secret-1234567890123456789"
KEY = "placeholder-not-a-real-key"
LIVE_SETTINGS = [
    {"live_retrieval_enabled": True},
    {"app_env": "production", "api_access_token": TOKEN},
    {"app_env": "staging", "api_access_token": TOKEN},
    *(
        {f"{name}_enabled": True, f"{name}_api_key": KEY}
        for name in ("gemini", "groq", "cerebras", "openrouter", "okmd", "thaillm")
    ),
]


def build(**values) -> Settings:
    return Settings(_env_file=None, **values)


class FailingGroq:
    name = "groq"
    model = "stub"
    supports_structured_output = True

    def generate(self, request):
        raise ProviderException(
            "provider failure", retryable=False, category=ProviderErrorCategory.AUTHENTICATION
        )


@pytest.mark.parametrize("live", LIVE_SETTINGS)
def test_mock_is_off_in_live_mode_unless_requested(live):
    settings = build(**live)

    assert settings.live_mode is True
    assert settings.mock_provider_enabled is False
    assert "mock" not in ProviderRouter(settings).providers


@pytest.mark.parametrize("live", LIVE_SETTINGS)
def test_explicit_mock_with_live_settings_stops_startup(live):
    with pytest.raises(ValidationError, match="MOCK_PROVIDER_ENABLED"):
        build(mock_provider_enabled=True, **live)


def test_mock_as_default_provider_with_live_settings_stops_startup():
    with pytest.raises(ValidationError, match="DEFAULT_PROVIDER"):
        build(default_provider="mock", groq_enabled=True)


def test_conflicting_environment_stops_the_api_process():
    env = {
        **os.environ,
        "GROQ_ENABLED": "true",
        "GROQ_API_KEY": KEY,
        "MOCK_PROVIDER_ENABLED": "true",
        "PYTHONPATH": "src",
    }
    process = subprocess.run(
        [sys.executable, "-c", "import vericlaim.api"], env=env, capture_output=True, text=True
    )

    assert process.returncode != 0
    assert "MOCK_PROVIDER_ENABLED" in process.stderr
    assert KEY[-8:] not in process.stderr


def test_live_failure_never_falls_back_to_an_injected_mock():
    router = ProviderRouter(
        build(groq_enabled=True), providers={"groq": FailingGroq(), "mock": MockProvider()}
    )

    assert not router.has_provider("mock")
    with pytest.raises(ProviderException, match="provider failure"):
        router.invoke("claim_analysis", "prompt")


def test_mock_is_last_in_provider_order():
    assert PROVIDER_ORDER[-1] == "mock"


@pytest.mark.parametrize(
    "demo",
    [
        {},
        {"mock_provider_enabled": True, "default_provider": "mock"},
        {"public_demo_only": True},
        {
            "app_env": "production",
            "public_demo_only": True,
            "mock_provider_enabled": True,
            "default_provider": "mock",
        },
    ],
)
def test_demo_and_offline_modes_still_run_on_mock(demo):
    settings = build(**demo)
    result = VerificationWorkflow(settings).verify({"claim": "RAG eliminates hallucinations"})

    assert settings.live_mode is False
    assert list(ProviderRouter(settings).providers) == ["mock"]
    assert result.verdict == "REFUTED"
    assert {item.provider for item in result.provider_usage} == {"mock"}
