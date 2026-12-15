"""Delivery without Val Town: direct Telegram first, relay only as a fallback. No network."""
import pytest

from micro_pullback import notify


class FakeResp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body if body is not None else {"ok": True}
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._body


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_post(url, json=None, timeout=None, **kw):
        seen.append((url, json))
        return FakeResp()

    monkeypatch.setattr(notify.requests, "post", fake_post)
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "VALTOWN_NOTIFY_SECRET", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    return seen


def test_chunks_respect_limit_and_keep_text():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(300))
    parts = notify.chunks(text)
    assert len(parts) > 1
    assert all(len(p) <= notify.TELEGRAM_LIMIT for p in parts)
    assert "".join(parts) == text


def test_direct_send_goes_to_bot_api(calls, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    st = notify.deliver("שלום\n" * 2000, "subject", log={"scan_date": "2026-12-15"})
    assert st["via"] == "direct" and st["telegram"] and st["messages"] > 1
    assert all(u.startswith("https://api.telegram.org/bot123:abc/sendMessage") for u, _ in calls)
    assert all(j["chat_id"] == "42" for _, j in calls)
    assert st["email"] is False and st["note"] == "e-mail not configured"


def test_relay_only_when_direct_missing(calls, monkeypatch):
    monkeypatch.setenv("VALTOWN_NOTIFY_SECRET", "s")
    st = notify.deliver("hi", "subject", log={"scan_date": "2026-12-15"})
    assert st["via"] == "valtown"
    assert calls[0][0] == notify.RELAY_URL


def test_nothing_configured_skips(calls):
    st = notify.deliver("hi", "subject")
    assert st["telegram"] is False and calls == []


def test_telegram_error_does_not_leak_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:secret")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(notify.requests, "post",
                        lambda *a, **k: FakeResp(400, {"ok": False, "description": "Bad Request: chat not found"}))
    with pytest.raises(RuntimeError) as e:
        notify.send_telegram("hi")
    assert "secret" not in str(e.value) and "chat not found" in str(e.value)
