"""Regex PII redaction. Runs before anything is stored."""

import re

# Order matters: emails and keys first, then cards (Luhn-checked) before phones,
# so long digit runs are not half-eaten.
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
KEY = re.compile(
    r"\b(?:sk|pk|rk|api|key|tok)[-_][A-Za-z0-9_-]{12,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bBearer\s+[A-Za-z0-9._-]{16,}"
)
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
IP = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}\b")


def luhn(digits):
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def _card(m):
    digits = re.sub(r"\D", "", m.group())
    return "[CARD]" if 13 <= len(digits) <= 19 and luhn(digits) else m.group()


def redact(text):
    """Return (redacted_text, {kind: count})."""
    if not text:
        return text or "", {}
    hits = {}

    def sub(kind, rx, repl):
        nonlocal text
        before = text
        text, n = rx.subn(repl, text)
        if kind == "CARD":  # subn counts unchanged non-Luhn matches too
            n = text.count("[CARD]") - before.count("[CARD]")
        if n:
            hits[kind] = hits.get(kind, 0) + n

    sub("EMAIL", EMAIL, "[EMAIL]")
    sub("KEY", KEY, "[KEY]")
    sub("CARD", CARD, _card)
    sub("IP", IP, "[IP]")
    sub("PHONE", PHONE, "[PHONE]")
    return text, hits
