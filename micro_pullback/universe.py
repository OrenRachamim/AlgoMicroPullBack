"""Stock universes for backtesting.

Static lists of liquid, large/mid-cap US stocks (survivorship bias applies, as
with any static list — noted in the README).
"""

from __future__ import annotations

import json
import os
import re
import time

import requests


# Small universe for quick tests / first backtest pass.
SMALL_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD",
    "AVGO", "CRM", "NFLX", "COST", "JPM", "UNH", "V", "LLY",
    "XOM", "HD", "MRK", "ADBE",
]

# Nasdaq-100 constituents (2025 membership; static list — survivorship bias
# applies). Foreign private issuers (6-K filers) have no 8-K earnings history,
# so the earnings filter is inactive for them.
NASDAQ_UNIVERSE = sorted(set(SMALL_UNIVERSE + [
    "GOOG", "PEP", "CSCO", "TMUS", "INTC", "INTU", "QCOM", "TXN", "AMAT",
    "CMCSA", "HON", "AMGN", "ISRG", "BKNG", "VRTX", "ADP", "SBUX", "GILD",
    "MU", "ADI", "PANW", "REGN", "LRCX", "MDLZ", "KLAC", "SNPS", "CDNS",
    "MELI", "CRWD", "MAR", "PYPL", "ORLY", "CSX", "ABNB", "MRVL", "NXPI",
    "ROP", "FTNT", "WDAY", "ADSK", "PCAR", "DXCM", "CHTR", "MNST", "KDP",
    "AEP", "ROST", "PAYX", "CPRT", "ODFL", "FAST", "KHC", "GEHC", "DDOG",
    "IDXX", "EA", "VRSK", "EXC", "CTSH", "XEL", "CSGP", "BKR", "ON", "TTWO",
    "ZS", "FANG", "DLTR", "WBD", "MDB", "CDW", "BIIB", "SMCI", "CEG", "TEAM",
    "APP", "PLTR", "AXON", "LULU", "MCHP", "TER", "SWKS", "EBAY", "ANSS",
]))

# Extended universe: ~S&P 100 + liquid growth names.
EXTENDED_UNIVERSE = sorted(set(SMALL_UNIVERSE + [
    "ABBV", "ABT", "ACN", "AIG", "AMAT", "AMGN", "AMT", "AXP", "BA", "BAC",
    "BK", "BKNG", "BLK", "BMY", "C", "CAT", "CB", "CI", "CL", "CMCSA",
    "COF", "COP", "CSCO", "CVS", "CVX", "DE", "DHR", "DIS", "DUK", "EMR",
    "ETN", "FDX", "GD", "GE", "GILD", "GM", "GS", "HON", "IBM", "INTC",
    "INTU", "ISRG", "JNJ", "KO", "LIN", "LMT", "LOW", "LRCX", "MA", "MCD",
    "MDLZ", "MDT", "MET", "MMC", "MMM", "MO", "MS", "MU", "NEE", "NKE",
    "NOW", "ORCL", "PEP", "PFE", "PG", "PGR", "PLTR", "PM", "PANW", "QCOM",
    "RTX", "SBUX", "SCHW", "SHOP", "SO", "SPGI", "T", "TGT", "TJX", "TMO",
    "TMUS", "TXN", "UBER", "UNP", "UPS", "USB", "VRTX", "VZ", "WFC", "WMT",
    "ANET", "APP", "CRWD", "DDOG", "DELL", "KLAC", "MRVL", "NET", "SMCI", "SNOW",
]))

# Full universe: S&P 100 extension + Nasdaq-100 (~176 liquid US names).
FULL_UNIVERSE = sorted(set(EXTENDED_UNIVERSE) | set(NASDAQ_UNIVERSE))


# --- broad universe with fallbacks -------------------------------------------
# The daily scan gets its ~600 names from the NASDAQ screener API. That API
# sometimes stops answering (2026-12-18: read timeouts for minutes), and the
# scan used to crash with nothing sent. Fallback order:
#   1. NASDAQ screener (3 attempts with backoff)        -> source "nasdaq"
#   2. local cache data_cache/broad_universe.json        -> source "cache"
#   3. S&P 500 constituents CSV (GitHub datasets) + FULL_UNIVERSE -> "sp500"
#   4. committed snapshot micro_pullback/universe_snapshot.json  -> "snapshot"
#   5. static FULL_UNIVERSE (~176 names)                 -> source "static"
# Step 2 is tried first when present (as before), unless refresh=True.

NASDAQ_SCREENER_URL = "https://api.nasdaq.com/api/screener/stocks"
SP500_CSV_URL = ("https://raw.githubusercontent.com/datasets/"
                 "s-and-p-500-companies/main/data/constituents.csv")
SNAPSHOT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "universe_snapshot.json")
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)",
            "Accept": "application/json, text/plain, */*"}
_PLAIN = re.compile(r"[A-Z]{1,5}")
NASDAQ_WAITS = (0, 20, 60)  # seconds before attempt 1, 2, 3


def _normalize(sym: str) -> str | None:
    """Plain common-stock symbol in Yahoo form, or None (units/warrants/prefs)."""
    sym = sym.strip().upper().replace(".", "-")
    base, _, cls = sym.partition("-")
    if _PLAIN.fullmatch(base) and (not cls or cls in ("A", "B")):
        return sym
    return None


def _fetch_nasdaq(waits=None, sleep=None) -> list[str]:
    waits = NASDAQ_WAITS if waits is None else waits
    sleep = sleep or time.sleep
    last_err: Exception | None = None
    for wait in waits:
        if wait:
            sleep(wait)
        try:
            r = requests.get(
                NASDAQ_SCREENER_URL,
                params={"tableonly": "true", "limit": "1500", "marketcap": "mega|large"},
                headers=_HEADERS,
                timeout=(10, 45),
            )
            r.raise_for_status()
            rows = r.json()["data"]["table"]["rows"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            last_err = e
            continue

        def cap(row):
            try:
                return float(str(row["marketCap"]).replace(",", ""))
            except (ValueError, KeyError):
                return 0.0

        rows.sort(key=cap, reverse=True)
        # plain common-stock symbols only (skip units/warrants/preferreds like BRK/A, ABC^W)
        tickers = [row["symbol"].strip() for row in rows
                   if _PLAIN.fullmatch(str(row.get("symbol", "")).strip())]
        if len(tickers) >= 100:
            return tickers
        last_err = ValueError(f"only {len(tickers)} symbols returned")
    raise RuntimeError(f"NASDAQ screener failed after {len(waits)} attempts: {last_err}")


def _fetch_sp500() -> list[str]:
    import csv
    import io

    r = requests.get(SP500_CSV_URL, headers=_HEADERS, timeout=(10, 30))
    r.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(r.text)))
    syms = [s for s in (_normalize(row.get("Symbol", "")) for row in rows) if s]
    if len(syms) < 400:
        raise ValueError(f"S&P 500 list has only {len(syms)} symbols")
    return syms


def _merge(primary: list[str]) -> list[str]:
    seen, out = set(), []
    for s in list(primary) + list(FULL_UNIVERSE):
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _load_snapshot(path: str | None = None) -> tuple[list[str], str | None]:
    with open(path or SNAPSHOT_PATH) as f:
        snap = json.load(f)
    tickers = [s for s in snap["tickers"] if isinstance(s, str) and s]
    if len(tickers) < 100:
        raise ValueError(f"snapshot has only {len(tickers)} symbols")
    return tickers, snap.get("as_of")


def get_broad_universe(limit: int = 600, refresh: bool = False,
                       with_info: bool = False):
    """Dynamic broad universe: top-`limit` US mega/large-cap stocks by market
    cap from the NASDAQ screener API, cached to data_cache/broad_universe.json.
    Falls back to other lists when NASDAQ does not answer (see above).

    Note: this is the CURRENT membership — survivorship bias applies to
    backtests, as with the static lists.

    with_info=True returns (tickers, info) where info = {"source", "as_of",
    "count", "errors"}; source is one of nasdaq/cache/sp500/snapshot/static.
    """
    from .data import CACHE_DIR

    errors: list[str] = []

    def done(tickers, source, as_of=None):
        tickers = tickers[:limit]
        info = {"source": source, "as_of": as_of, "count": len(tickers),
                "errors": errors}
        return (tickers, info) if with_info else tickers

    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "broad_universe.json")
    if os.path.exists(path) and not refresh:
        try:
            with open(path) as f:
                cached = json.load(f)
            if len(cached) >= 100:
                return done(cached, "cache")
        except (OSError, ValueError):
            pass

    try:
        tickers = _fetch_nasdaq()
        with open(path, "w") as f:
            json.dump(tickers, f)
        return done(tickers, "nasdaq")
    except Exception as e:  # noqa: BLE001 - any failure -> next source
        errors.append(f"nasdaq: {e}")

    if os.path.exists(path):  # stale cache still beats a smaller list
        try:
            with open(path) as f:
                cached = json.load(f)
            if len(cached) >= 100:
                return done(cached, "cache")
        except (OSError, ValueError):
            pass

    try:
        return done(_merge(_fetch_sp500()), "sp500")
    except Exception as e:  # noqa: BLE001
        errors.append(f"sp500: {e}")

    try:
        tickers, as_of = _load_snapshot()
        return done(_merge(tickers), "snapshot", as_of)
    except Exception as e:  # noqa: BLE001
        errors.append(f"snapshot: {e}")

    return done(list(FULL_UNIVERSE), "static")
