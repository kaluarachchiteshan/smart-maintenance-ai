from types import SimpleNamespace

import pytest

from smart_maintenance.copilot import providers
from smart_maintenance.copilot.providers import (
    AnthropicProvider,
    LLMProvider,
    OfflineProvider,
    OllamaProvider,
    get_provider,
)


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(text="Hello", stop_reason="end_turn"):
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
    )
    return SimpleNamespace(messages=FakeMessages(response))


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (
        "ANTHROPIC_API_KEY",
        "SM_LLM_PROVIDER",
        "SM_LLM_MODEL",
        "SM_OLLAMA_MODEL",
        "SM_OLLAMA_URL",
    ):
        monkeypatch.delenv(var, raising=False)


def test_anthropic_provider_with_mocked_client():
    client = _client("ENG-042 needs a wash.")
    provider = AnthropicProvider(client=client)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "status of engine 42?"},
    ]
    assert provider.complete("SYSTEM", messages) == "ENG-042 needs a wash."
    call = client.messages.calls[0]
    assert call["model"] == "claude-sonnet-5-6"
    assert call["max_tokens"] == 1024
    assert call["system"] == "SYSTEM"
    assert [m["role"] for m in call["messages"]] == ["user", "assistant", "user"]


def test_anthropic_model_from_env(monkeypatch):
    monkeypatch.setenv("SM_LLM_MODEL", "custom-model")
    client = _client()
    AnthropicProvider(client=client).complete("s", [{"role": "user", "content": "q"}])
    assert client.messages.calls[0]["model"] == "custom-model"


def test_anthropic_refusal_is_handled():
    provider = AnthropicProvider(client=_client("", stop_reason="refusal"))
    assert "declined" in provider.complete("s", [{"role": "user", "content": "q"}])


def test_anthropic_builds_sdk_client_from_env(monkeypatch):
    import anthropic

    captured = {}

    class FakeAnthropic:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider()
    assert isinstance(provider.client, FakeAnthropic)
    assert captured["api_key"] == "test-key"


def test_ollama_provider_posts_chat_request():
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"role": "assistant", "content": " local answer "}}

    class FakeSession:
        def post(self, url, json, timeout):
            calls.append((url, json))
            return FakeResponse()

    provider = OllamaProvider(session=FakeSession())
    assert provider.complete("SYS", [{"role": "user", "content": "q"}]) == "local answer"
    url, payload = calls[0]
    assert url == "http://localhost:11434/api/chat"
    assert payload["model"] == "llama3.1"
    assert payload["stream"] is False
    assert payload["messages"][0] == {"role": "system", "content": "SYS"}


def test_offline_plain_complete_is_deterministic():
    provider = OfflineProvider()
    msgs = [{"role": "user", "content": "hello"}]
    assert provider.complete("s", msgs) == provider.complete("s", msgs)
    assert "Offline" in provider.complete("s", msgs)


def test_providers_satisfy_protocol():
    assert isinstance(OfflineProvider(), LLMProvider)
    assert isinstance(AnthropicProvider(client=_client()), LLMProvider)


def test_get_provider_defaults_to_offline():
    assert isinstance(get_provider(), OfflineProvider)


def test_get_provider_prefers_anthropic_with_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("SM_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(providers, "AnthropicProvider", lambda: "anthropic")
    assert get_provider() == "anthropic"


def test_get_provider_ollama(monkeypatch):
    monkeypatch.setenv("SM_LLM_PROVIDER", "Ollama")
    monkeypatch.setenv("SM_OLLAMA_MODEL", "mistral")
    provider = get_provider()
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "mistral"


def test_get_provider_forced_offline(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("SM_LLM_PROVIDER", "offline")
    assert isinstance(get_provider(), OfflineProvider)
