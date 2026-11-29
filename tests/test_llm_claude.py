"""Offline check that the adapter builds the request we expect. No API call is made."""
from types import SimpleNamespace

import pytest

anthropic = pytest.importorskip("anthropic")
from dsa.llm_claude import make_call_llm  # noqa: E402


class FakeClient:
    def __init__(self, stop_reason="end_turn"):
        self.sent = None
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent = kwargs
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text='{"a": 1}')])


def test_adapter_request_shape():
    client = FakeClient()
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
              "additionalProperties": False}
    call = make_call_llm(system="be terse", schema=schema, client=client)
    assert call("hi") == '{"a": 1}'
    sent = client.sent
    assert sent["model"] == "claude-opus-5-5" and sent["system"] == "be terse"
    assert sent["output_config"]["format"]["schema"] == schema
    assert sent["fallbacks"] == "default"


def test_adapter_raises_on_refusal():
    with pytest.raises(RuntimeError):
        make_call_llm(client=FakeClient(stop_reason="refusal"))("hi")
