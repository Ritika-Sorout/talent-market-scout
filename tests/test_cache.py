from app.tools import AdzunaClient


class FakeResponse:
    status_code = 200

    def json(self):
        return {"count": 1, "results": [{"id": "1", "title": "Data Analyst",
                "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"},
                "description": "SQL", "salary_is_predicted": 1}]}


class CountingClient:
    def __init__(self):
        self.calls = 0

    def get(self, url, params=None):
        self.calls += 1
        return FakeResponse()


def test_second_identical_search_uses_cache(tmp_path):
    http = CountingClient()
    client = AdzunaClient(app_id="SECRET_ID", app_key="SECRET_KEY", client=http, cache_dir=tmp_path)
    first = client.search(country="in", what="Data Analyst", where="Bangalore", results_per_page=50)
    second = client.search(country="in", what="Data Analyst", where="Bangalore", results_per_page=50)
    assert http.calls == 1
    assert first["log"]["cache_hit"] is False
    assert second["log"]["cache_hit"] is True
    assert second["postings"][0]["salary_is_predicted"] is True
    cached_files = list(tmp_path.glob("*.json"))
    assert len(cached_files) == 1
    assert "SECRET" not in cached_files[0].name
    assert "SECRET" not in cached_files[0].read_text()


def test_different_search_misses_cache(tmp_path):
    http = CountingClient()
    client = AdzunaClient(app_id="x", app_key="y", client=http, cache_dir=tmp_path)
    client.search(country="in", what="Data Analyst", where="Bangalore")
    client.search(country="in", what="Data Engineer", where="Bangalore")
    assert http.calls == 2
