import httpx
import pytest

# A small stand-in for https://simonw.github.io/llm-prices/current-v1.json,
# so the tests never fetch the real price list.
FAKE_PRICES = {
    "prices": [
        {"id": "gpt-4o-mini", "vendor": "openai", "input": 0.15, "output": 0.6},
        {"id": "gpt-4o", "vendor": "openai", "input": 2.5, "output": 10.0},
    ]
}


@pytest.fixture(autouse=True)
def no_network_pricing(monkeypatch):
    def fake_get(url, *args, **kwargs):
        return httpx.Response(200, json=FAKE_PRICES, request=httpx.Request("GET", url))

    monkeypatch.setattr("datasette_llm_accountant.pricing.httpx.get", fake_get)
