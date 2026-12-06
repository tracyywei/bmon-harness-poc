import pytest

from bmon import anthropic_api


@pytest.fixture(autouse=True)
def no_live_anthropic(monkeypatch):
    def refuse():
        raise RuntimeError("tests must not call the Anthropic API: pass a fake client")
    monkeypatch.setattr(anthropic_api, "make_client", refuse)
