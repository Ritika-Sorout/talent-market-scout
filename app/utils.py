from datetime import datetime, timezone
import re
from typing import Any

_CORP_SUFFIX_RE = re.compile(
    r"\b(pvt|private|ltd|limited|inc|incorporated|llc|llp|plc|corp|corporation|gmbh|co)\b\.?",
    re.IGNORECASE,
)


def normalise_text(value: Any) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def normalise_company(name: Any) -> str:
    text = normalise_text(name)
    if not text:
        return ""
    cleaned = _CORP_SUFFIX_RE.sub("", text)
    cleaned = re.sub(r"[^\w\s&+-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_utc_datetime(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
