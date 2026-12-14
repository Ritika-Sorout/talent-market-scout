import pytest

from app.config import require_env


def test_require_env_fails_fast_when_keys_missing(monkeypatch):
    for name in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="Missing required environment variables"):
        require_env()
