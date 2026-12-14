from typing import Any
from langgraph.store.memory import InMemoryStore

PREF_KEY = "defaults"


def make_memory_store() -> InMemoryStore:
    return InMemoryStore()


def load_preferences(store: Any, user_id: str = "default") -> dict[str, Any]:
    if store is None:
        return {}
    try:
        item = store.get(("preferences", user_id), PREF_KEY)
        if item is None:
            return {}
        val = getattr(item, "value", item)
        return dict(val) if isinstance(val, dict) else {}
    except Exception:
        return {}


def save_preferences(
    store: Any,
    user_id: str = "default",
    *,
    default_country: str | None = None,
    default_currency: str | None = None,
    salary_period: str = "annual",
) -> dict[str, Any]:
    if store is None:
        return {}
    current = load_preferences(store, user_id)
    updated = {
        "default_country": default_country or current.get("default_country"),
        "default_currency": default_currency or current.get("default_currency"),
        "salary_period": salary_period or current.get("salary_period", "annual"),
    }
    store.put(("preferences", user_id), PREF_KEY, updated)
    return updated


def clear_preferences(store: Any, user_id: str = "default") -> None:
    if store is None:
        return
    try:
        store.delete(("preferences", user_id), PREF_KEY)
    except Exception:
        pass
