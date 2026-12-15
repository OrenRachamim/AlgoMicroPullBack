"""Send the daily scan to Telegram (and optionally e-mail) without any middleman.

Configuration is by environment variables only (never stored in the repo):

* Telegram, direct (preferred): ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID``.
  The message goes straight to the Telegram Bot API.
* Telegram, Val Town relay (legacy, until Val Town shuts down on 2027-01-10):
  ``VALTOWN_NOTIFY_SECRET``. Used only when the direct variables are absent.
* E-mail (optional, SMTP): ``SMTP_USER``, ``SMTP_PASSWORD`` (for Gmail: an app
  password), optionally ``SMTP_HOST`` (default smtp.gmail.com), ``SMTP_PORT``
  (default 587) and ``REPORT_EMAIL_TO`` (default = SMTP_USER).

A channel whose variables are missing is skipped with a note.
"""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import Dict, List, Optional

import requests

TELEGRAM_LIMIT = 4000
RELAY_URL = "https://orenbot--a8852f06893911f1b1a21607ee4eb77e.web.val.run"


def chunks(text: str, limit: int = TELEGRAM_LIMIT) -> List[str]:
    """Split on line boundaries into parts of at most ``limit`` characters."""
    out: List[str] = []
    cur = ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > limit and cur:
            out.append(cur)
            cur = ""
        while len(line) > limit:
            out.append(line[:limit])
            line = line[limit:]
        cur += line
    if cur:
        out.append(cur)
    return out


def telegram_direct_configured() -> bool:
    return bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))


def send_telegram(text: str, timeout: int = 30) -> int:
    """Send ``text`` straight to the Bot API, split into parts. Returns the number of messages sent."""
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set")
    sent = 0
    for part in chunks(text):
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat_id, "text": part, "disable_web_page_preview": True},
                          timeout=timeout)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200 or not body.get("ok"):
            # never echo the URL: it holds the token
            raise RuntimeError(f"telegram sendMessage failed ({r.status_code}): {body.get('description', '')}")
        sent += 1
    return sent


def send_email(subject: str, text: str) -> Optional[str]:
    """Send ``text`` by SMTP when configured; returns the recipient, or None when not configured."""
    user, password = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    to = os.getenv("REPORT_EMAIL_TO") or user
    if not user or not password or not to:
        return None
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(text)
    with smtplib.SMTP(os.getenv("SMTP_HOST", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", "587")), timeout=60) as s:
        s.starttls()
        s.login(user, password)
        s.send_message(msg)
    return to


def send_via_relay(text: str, subject: str, log: Optional[dict] = None) -> Dict:
    """Legacy path: the Val Town relay (Telegram + e-mail + blob archive). Works until 2027-01-10."""
    secret = os.getenv("VALTOWN_NOTIFY_SECRET")
    if not secret:
        return {"telegram": False, "email": False, "logged": False, "note": "no Telegram configuration"}
    payload = {"text": text, "secret": secret, "email_subject": subject}
    if log is not None:
        payload["log_key"] = f"retest-scan-{log.get('scan_date', 'unknown')}"
        payload["log_json"] = log
    r = requests.post(RELAY_URL, json=payload, timeout=60)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200 or not body.get("ok"):
        raise RuntimeError(f"relay failed ({r.status_code}): {body}")
    return {"telegram": True, "email": bool(body.get("emailed")), "logged": bool(body.get("logged")),
            "note": body.get("email_error") or body.get("log_error") or "", "via": "valtown"}


def deliver(text: str, subject: str, log: Optional[dict] = None) -> Dict:
    """Direct Telegram (+ SMTP e-mail when configured); the Val Town relay only when direct is not configured."""
    if not telegram_direct_configured():
        return send_via_relay(text, subject, log=log)
    sent = send_telegram(text)
    st: Dict = {"telegram": True, "messages": sent, "email": False, "logged": False, "note": "", "via": "direct"}
    try:
        st["email"] = send_email(subject, text) is not None
        if not st["email"]:
            st["note"] = "e-mail not configured"
    except Exception as exc:  # noqa: BLE001 - e-mail must never block the Telegram delivery
        st["note"] = f"e-mail failed: {exc}"
    return st
