import math

import pytest

from matchmaker.llm import (
    FakeChatModel,
    FakeEmbeddingModel,
    LLMOutputError,
    chat_json,
    get_chat_model,
    get_embedding_model,
)
from matchmaker.llm.openai_compat import MissingAPIKeyError, OpenAICompatChatModel, OpenAICompatEmbeddingModel

MSG = [{"role": "user", "content": "x"}]


def test_chat_json_strips_fences_and_prose():
    m = FakeChatModel(['好的，结果如下：\n```json\n{"a": 1}\n```'])
    assert chat_json(m, [{"role": "user", "content": "x"}]) == {"a": 1}


def test_chat_json_plain_fence_and_trailing_text():
    m = FakeChatModel(['```\n{"a": {"b": [1, 2]}}\n```\n以上。'])
    assert chat_json(m, MSG) == {"a": {"b": [1, 2]}}


def test_chat_json_retries_then_succeeds():
    assert chat_json(FakeChatModel(["乱码", "还是乱码", '{"ok": true}']), MSG) == {"ok": True}


def test_chat_json_gives_up():
    with pytest.raises(LLMOutputError):
        chat_json(FakeChatModel(["x", "y", "z"]), MSG)


def test_chat_json_calls_with_json_mode_and_counts_attempts():
    seen = []

    def respond(messages):
        seen.append(messages)
        return "[1, 2]"            # 合法 JSON 但不是对象，也算失败

    with pytest.raises(LLMOutputError):
        chat_json(FakeChatModel(respond), MSG, retries=1)
    assert len(seen) == 2
    m = FakeChatModel(['{"a": 1}'])
    chat_json(m, MSG)
    assert m.calls[0]["json_mode"] is True


def test_fake_chat_model_runs_out_of_responses():
    m = FakeChatModel(["{}"])
    m.chat(MSG)
    with pytest.raises(RuntimeError):
        m.chat(MSG)


def test_fake_embedding_is_deterministic_unit_vector():
    e = FakeEmbeddingModel()
    a, b, c = e.embed(["我喜欢爬山", "我喜欢爬山", "我喜欢看书"])
    assert a == b and a != c
    assert len(a) == 16
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)
    assert FakeEmbeddingModel(dim=8).embed(["x"])[0] == FakeEmbeddingModel(dim=8).embed(["x"])[0]


def test_registry_returns_fake_and_rejects_unknown():
    assert isinstance(get_chat_model("fake"), FakeChatModel)
    assert isinstance(get_embedding_model("fake"), FakeEmbeddingModel)
    with pytest.raises(KeyError):
        get_chat_model("no-such-model")
    with pytest.raises(KeyError):
        get_embedding_model("no-such-model")


def test_registry_builds_openai_compat_without_request(monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "test-key")
    m = get_chat_model("example-openai-compat")
    assert isinstance(m, OpenAICompatChatModel) and m.name == "example-openai-compat"


def test_openai_compat_requires_api_key_env(monkeypatch):
    monkeypatch.delenv("EXAMPLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="EXAMPLE_API_KEY"):
        get_chat_model("example-openai-compat")
    with pytest.raises(MissingAPIKeyError, match="SOME_EMBED_KEY"):
        OpenAICompatEmbeddingModel(name="e", base_url="https://example.invalid/v1", model="m",
                                   api_key_env="SOME_EMBED_KEY")


class _FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        msg = type("M", (), {"content": self.content})()
        choice = type("C", (), {"message": msg})()
        return type("R", (), {"choices": [choice]})()


class _FakeEmbeddings:
    def create(self, **kwargs):
        self.kwargs = kwargs
        items = [type("E", (), {"embedding": [float(i), 1.0]})() for i, _ in enumerate(kwargs["input"])]
        return type("R", (), {"data": items})()


class _FakeClient:
    def __init__(self, content='{"a": 1}'):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _FakeCompletions(content)
        self.embeddings = _FakeEmbeddings()


def test_openai_compat_passes_json_mode(monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "test-key")
    client = _FakeClient()
    m = OpenAICompatChatModel(name="x", base_url="https://example.invalid/v1", model="model-id",
                              api_key_env="EXAMPLE_API_KEY", client=client)
    assert m.chat(MSG, json_mode=True) == '{"a": 1}'
    kw = client.chat.completions.kwargs
    assert kw["response_format"] == {"type": "json_object"}
    assert kw["model"] == "model-id" and kw["messages"] == MSG and kw["temperature"] == 0.0
    m.chat(MSG)
    assert "response_format" not in client.chat.completions.kwargs


def test_openai_compat_client_gets_base_url_and_key(monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "test-key")
    m = OpenAICompatChatModel(name="x", base_url="https://example.invalid/v1", model="model-id",
                              api_key_env="EXAMPLE_API_KEY")
    assert str(m.client.base_url).startswith("https://example.invalid/v1")
    assert m.client.api_key == "test-key"


def test_openai_compat_embedding(monkeypatch):
    monkeypatch.setenv("K", "test-key")
    client = _FakeClient()
    e = OpenAICompatEmbeddingModel(name="e", base_url="https://example.invalid/v1", model="emb",
                                   api_key_env="K", client=client)
    assert e.embed(["a", "b"]) == [[0.0, 1.0], [1.0, 1.0]]
    assert client.embeddings.kwargs == {"model": "emb", "input": ["a", "b"]}
