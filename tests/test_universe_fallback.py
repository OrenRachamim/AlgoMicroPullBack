"""Fallbacks for the daily scan's broad universe (no network: requests is mocked)."""

import json

import pytest
import requests

import daily_scan
from micro_pullback import data as data_mod
from micro_pullback import universe as uni


class FakeResp:
    def __init__(self, status=200, json_body=None, text=""):
        self.status_code = status
        self._json = json_body
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


def nasdaq_body(n=150):
    # unique plain 3-letter symbols
    rows = [{"symbol": "".join(chr(65 + (i // 26 ** k) % 26) for k in range(3)),
             "marketCap": f"{1000 + i:,}"} for i in range(n)]
    rows.append({"symbol": "BRK/A", "marketCap": "999,999,999"})
    return {"data": {"table": {"rows": rows}}}


SP500_CSV = "Symbol,Security\n" + "\n".join(
    ["BRK.B,Berkshire", "BF.B,Brown"] + [f"{''.join(chr(65 + (i // 26 ** k) % 26) for k in range(4))},X"
                                        for i in range(450)])


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(data_mod, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(uni.time, "sleep", lambda s: None)
    monkeypatch.setattr(uni, "NASDAQ_WAITS", (0, 0, 0))
    return tmp_path


def route(monkeypatch, nasdaq, sp500):
    calls = {"nasdaq": 0, "sp500": 0}

    def fake_get(url, **kw):
        if "nasdaq" in url:
            calls["nasdaq"] += 1
            r = nasdaq(calls["nasdaq"]) if callable(nasdaq) else nasdaq
        else:
            calls["sp500"] += 1
            r = sp500
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(uni.requests, "get", fake_get)
    return calls


def test_nasdaq_ok_sorted_by_cap_and_cached(monkeypatch, isolated):
    calls = route(monkeypatch, FakeResp(json_body=nasdaq_body()), None)
    tickers, info = uni.get_broad_universe(limit=50, with_info=True)
    assert info["source"] == "nasdaq" and calls["nasdaq"] == 1
    assert len(tickers) == 50 and "BRK/A" not in tickers
    cached = json.loads((isolated / "cache" / "broad_universe.json").read_text())
    assert cached[0] == tickers[0]


def test_nasdaq_retries_then_succeeds(monkeypatch):
    def nasdaq(n):
        return requests.ReadTimeout("read timed out") if n < 3 else FakeResp(json_body=nasdaq_body())

    calls = route(monkeypatch, nasdaq, None)
    _, info = uni.get_broad_universe(with_info=True)
    assert info["source"] == "nasdaq" and calls["nasdaq"] == 3


def test_nasdaq_down_uses_live_sp500(monkeypatch, isolated):
    calls = route(monkeypatch, requests.ReadTimeout("read timed out"), FakeResp(text=SP500_CSV))
    tickers, info = uni.get_broad_universe(limit=1000, with_info=True)
    assert info["source"] == "sp500" and calls["nasdaq"] == 3
    assert "BRK-B" in tickers and "BF-B" in tickers
    assert set(uni.FULL_UNIVERSE) <= set(tickers)
    assert "nasdaq" in info["errors"][0]
    # a fallback list never overwrites the NASDAQ cache used by backtests
    assert not (isolated / "cache" / "broad_universe.json").exists()


def test_both_down_uses_committed_snapshot(monkeypatch):
    route(monkeypatch, requests.ConnectionError("down"), requests.ConnectionError("down"))
    tickers, info = uni.get_broad_universe(limit=600, with_info=True)
    assert info["source"] == "snapshot" and info["as_of"]
    assert len(tickers) >= 400 and "AAPL" in tickers


def test_everything_down_uses_static(monkeypatch, tmp_path):
    route(monkeypatch, requests.ConnectionError("down"), FakeResp(status=503))
    monkeypatch.setattr(uni, "SNAPSHOT_PATH", str(tmp_path / "missing.json"))
    tickers, info = uni.get_broad_universe(with_info=True)
    assert info["source"] == "static" and tickers == list(uni.FULL_UNIVERSE)
    assert len(info["errors"]) == 3


def test_existing_cache_short_circuits(monkeypatch, isolated):
    (isolated / "cache").mkdir()
    (isolated / "cache" / "broad_universe.json").write_text(json.dumps(["AAA"] * 120))
    calls = route(monkeypatch, FakeResp(json_body=nasdaq_body()), None)
    _, info = uni.get_broad_universe(with_info=True)
    assert info["source"] == "cache" and calls["nasdaq"] == 0


def test_plain_return_type_unchanged(monkeypatch):
    route(monkeypatch, FakeResp(json_body=nasdaq_body()), None)
    assert isinstance(uni.get_broad_universe(limit=10), list)


def test_snapshot_file_is_valid():
    tickers, as_of = uni._load_snapshot()
    assert len(tickers) >= 400 and len(set(tickers)) == len(tickers) and as_of


def _res(source, count=515, as_of=None):
    return {"scan_date": "2026-12-21", "spy_regime_ok": True, "spy_close": 1,
            "spy_sma200": 1, "candidates": [],
            "universe": {"source": source, "count": count, "as_of": as_of, "errors": []}}


def test_message_mentions_fallback_only_when_used():
    assert "נאסד" not in daily_scan.format_message(_res("nasdaq"))
    msg = daily_scan.format_message(_res("sp500"))
    assert "נאסד\"ק לא החזיר" in msg and "515" in msg
    assert "2026-12-21" in daily_scan.format_message(_res("snapshot", as_of="2026-12-21"))


def test_scan_failure_sends_notice(monkeypatch):
    sent = []
    monkeypatch.setattr(daily_scan, "build_candidates",
                        lambda as_of=None: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(daily_scan, "send_via_relay", lambda text, subject, log=None: sent.append(text))
    monkeypatch.setattr("sys.argv", ["daily_scan.py"])
    with pytest.raises(SystemExit) as ex:
        daily_scan.main()
    assert ex.value.code == 1 and sent and "boom" in sent[0]
