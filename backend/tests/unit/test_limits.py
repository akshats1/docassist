"""Sliding-window rate limit: a budget per client that refills as old hits leave the window."""

import pytest

from app import limits
from app.config import Settings
from app.limits import SlidingWindow


def test_allows_the_limit_then_says_how_long_to_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(limits.time, "monotonic", lambda: now[0])
    window = SlidingWindow(window=60)

    assert window.hit("1.2.3.4", limit=2) is None
    assert window.hit("1.2.3.4", limit=2) is None
    assert window.hit("1.2.3.4", limit=2) == 60  # third hit: wait until the first one is a minute old
    assert window.hit("5.6.7.8", limit=2) is None  # other clients have their own budget

    now[0] += 61  # a minute later the old hits have left the window
    assert window.hit("1.2.3.4", limit=2) is None


def test_settings_never_print_the_api_key() -> None:
    settings = Settings(google_api_key="sk-test-secret-123")

    assert "sk-test-secret-123" not in repr(settings)
    assert "sk-test-secret-123" not in settings.model_dump_json()
    assert settings.google_api_key.get_secret_value() == "sk-test-secret-123"  # still usable where needed
