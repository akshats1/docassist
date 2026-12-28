"""get_chat_model(): each LLM_PROVIDER builds the right class with the same settings. No API calls are made."""

import sys
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from app import llm
from app.config import Settings

KEYS = {"google_api_key": "g-test", "anthropic_api_key": "sk-ant-test", "openai_api_key": "sk-test"}


@pytest.fixture(autouse=True)
def fresh_model_cache() -> Iterator[None]:
    llm.get_chat_model.cache_clear()  # get_chat_model is cached per process
    yield
    llm.get_chat_model.cache_clear()


def use_settings(monkeypatch: pytest.MonkeyPatch, **values: object) -> Settings:
    settings = Settings(_env_file=None, **{"llm_temperature": 0.2, "llm_max_tokens": 300, **values})
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    return settings


@pytest.mark.parametrize(
    ("provider", "model", "class_name", "timeout_field", "key_field"),
    [
        ("google", "gemini-test", "ChatGoogleGenerativeAI", "timeout", "google_api_key"),
        ("anthropic", "anthropic-test-model", "ChatAnthropic", "default_request_timeout", "anthropic_api_key"),
        ("openai", "gpt-test", "ChatOpenAI", "request_timeout", "openai_api_key"),
    ],
)
def test_each_provider_builds_its_class_with_the_same_settings(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str, class_name: str, timeout_field: str, key_field: str
) -> None:
    use_settings(monkeypatch, llm_provider=provider, llm_model=model, **KEYS)

    chat = llm.get_chat_model()

    assert type(chat).__name__ == class_name
    assert chat.temperature == 0.2
    assert chat.max_retries == llm.MAX_RETRIES
    assert getattr(chat, timeout_field) == llm.TIMEOUT_SECONDS
    assert getattr(chat, key_field).get_secret_value() == KEYS[key_field]  # passed on as a SecretStr


def test_max_tokens_reaches_every_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    for provider, model in [("anthropic", "anthropic-test-model"), ("openai", "gpt-test")]:
        llm.get_chat_model.cache_clear()
        use_settings(monkeypatch, llm_provider=provider, llm_model=model, **KEYS)
        assert llm.get_chat_model().max_tokens == 300
    llm.get_chat_model.cache_clear()
    use_settings(monkeypatch, llm_provider="google", llm_model="gemini-test", **KEYS)
    assert llm.get_chat_model().max_output_tokens == 300  # Gemini's name for the same limit


def test_unknown_provider_fails_at_start_up_with_the_valid_choices() -> None:
    with pytest.raises(ValidationError) as err:
        Settings(_env_file=None, llm_provider="mistral")

    assert "'google', 'anthropic' or 'openai'" in str(err.value)


def test_missing_or_placeholder_key_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    use_settings(
        monkeypatch, llm_provider="anthropic", llm_model="anthropic-test-model", anthropic_api_key="your-anthropic-key"
    )

    with pytest.raises(ValueError, match="needs ANTHROPIC_API_KEY"):
        llm.get_chat_model()


def test_switching_provider_without_changing_the_model_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    use_settings(monkeypatch, llm_provider="openai", llm_model="gemini-3.1-flash-lite", **KEYS)

    with pytest.raises(ValueError, match="needs LLM_MODEL"):
        llm.get_chat_model()


def test_missing_optional_package_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    use_settings(monkeypatch, llm_provider="anthropic", llm_model="anthropic-test-model", **KEYS)
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)  # behave as if it isn't installed

    with pytest.raises(RuntimeError, match="requirements-providers.txt"):
        llm.get_chat_model()
