"""The answering LLM can run locally (Ollama) or on the BUas LLM server. No network or model is used here."""

import json
import os

import httpx2
import pytest
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_ollama import ChatOllama

import ragapp.generate as generate
import ragapp.llm as llm
from ragapp import config

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def fresh_models():
    """Every test builds its own chat model from the config it sets."""
    llm._build.cache_clear()
    yield
    llm._build.cache_clear()


def test_ollama_backend_settings(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "LLM_MODEL", "qwen3:8b")
    model = llm.chat_model()
    assert isinstance(model, ChatOllama) and model.model == "qwen3:8b"
    assert model.temperature == 0 and model.reasoning is False and model.num_ctx == 8192


def test_chat_returns_the_stripped_reply_text(monkeypatch):
    seen = []
    fake = type("Fake", (), {"invoke": lambda self, messages: seen.append(messages) or AIMessage(content=" answer ")})
    monkeypatch.setattr(llm, "chat_model", lambda: fake())
    assert llm.chat(MESSAGES) == "answer"
    assert convert_to_openai_messages(seen[0]) == MESSAGES


@pytest.fixture
def buas(monkeypatch):
    """The BUas backend with the HTTP layer replaced: returns respond(status, body), which records what was sent."""
    monkeypatch.setattr(config, "LLM_BACKEND", "buas")
    monkeypatch.setattr(config, "LLM_MODEL", "Some-Model")
    monkeypatch.setattr(config, "BUAS_LLM_BASE_URL", "https://llm.example/v1/")
    monkeypatch.setattr(config, "BUAS_LLM_API_KEY", "test-key")

    def respond(status: int, body: dict) -> dict:
        sent = {}

        def send(self, request, **kwargs):
            sent.update(url=str(request.url), auth=request.headers.get("authorization"),
                        json=json.loads(request.content))
            return httpx2.Response(status, json=body, request=request)

        monkeypatch.setattr(httpx2.Client, "send", send)
        return sent

    return respond


def test_buas_backend_sends_the_same_openai_style_request(buas):
    sent = buas(200, {"choices": [{"message": {"role": "assistant", "content": " answer "}}]})
    assert llm.chat(MESSAGES) == "answer"
    assert sent["url"] == "https://llm.example/v1/chat/completions"
    assert sent["auth"] == "Bearer test-key"
    body = sent["json"]
    assert body["model"] == "Some-Model" and body["messages"] == MESSAGES and body["temperature"] == 0
    assert body["max_tokens"] == 1024 and "max_completion_tokens" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}  # same choice as reasoning=False locally
    assert body["reasoning_effort"] == "low"


def test_buas_empty_content_is_an_empty_answer(buas):
    buas(200, {"choices": [{"message": {"role": "assistant", "content": None}}]})
    assert llm.chat(MESSAGES) == ""


def test_buas_error_is_raised_not_hidden(buas):
    """A model the server is not running must fail loudly, never fall back to another model quietly."""
    buas(404, {"detail": "No active server provides model 'Some-Model'"})
    with pytest.raises(RuntimeError, match="404.*No active server"):
        llm.chat(MESSAGES)


def test_buas_without_a_key_says_where_to_put_it(buas, monkeypatch):
    monkeypatch.setattr(config, "BUAS_LLM_API_KEY", "")
    with pytest.raises(RuntimeError, match=r"\.env"):
        llm.chat(MESSAGES)


def test_unknown_backend(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "cloud")
    with pytest.raises(ValueError, match="LLM_BACKEND"):
        llm.chat(MESSAGES)


def test_generate_sends_system_and_user_messages(monkeypatch):
    seen = []
    monkeypatch.setattr(generate.llm, "chat", lambda messages, on_token=None: seen.append(convert_to_openai_messages(messages)) or "It is due Friday [1].")
    answer = generate.generate("when is it due", [{"title": "T", "text": "due Friday"}])
    assert answer == "It is due Friday [1]."
    assert [m["role"] for m in seen[0]] == ["system", "user"]
    assert seen[0][0]["content"] == generate.system_prompt()


def test_env_file_is_read_without_overriding_real_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# a comment\n\nRAG_TEST_A=one\nRAG_TEST_B = "two"\nRAG_TEST_C=three=3\nnot a setting\n')
    monkeypatch.setenv("RAG_TEST_A", "already set")
    monkeypatch.delenv("RAG_TEST_B", raising=False)
    monkeypatch.delenv("RAG_TEST_C", raising=False)
    config.load_env_file(env)
    assert os.environ["RAG_TEST_A"] == "already set"
    assert os.environ["RAG_TEST_B"] == "two"
    assert os.environ["RAG_TEST_C"] == "three=3"
    monkeypatch.delenv("RAG_TEST_B")
    monkeypatch.delenv("RAG_TEST_C")


def test_missing_env_file_is_fine(tmp_path):
    config.load_env_file(tmp_path / "nothing.env")


def test_without_calendar_facts_the_plain_prompt_is_sent(monkeypatch):
    seen = []
    monkeypatch.setattr(generate.llm, "chat", lambda messages, on_token=None: seen.append(convert_to_openai_messages(messages)) or "ok")
    generate.generate("which week is it", [{"title": "T", "text": "x"}], student="Today is ...")
    assert seen[0][0]["content"] == generate.SYSTEM_PROMPT


def test_lecturer_backend_uses_its_own_address_and_key(buas, monkeypatch):
    monkeypatch.setattr(config, "LECTURER_LLM_BASE_URL", "https://other.example/v1/")
    monkeypatch.setattr(config, "LECTURER_LLM_API_KEY", "other-key")
    sent = buas(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
    assert llm.chat_model_for("lecturer", "Other-Model").invoke(MESSAGES).content == "ok"
    assert sent["url"] == "https://other.example/v1/chat/completions"
    assert sent["auth"] == "Bearer other-key" and sent["json"]["model"] == "Other-Model"


def test_lecturer_backend_without_settings_says_where_to_put_them(monkeypatch):
    monkeypatch.setattr(config, "LECTURER_LLM_BASE_URL", "")
    with pytest.raises(RuntimeError, match="LECTURER_LLM_BASE_URL"):
        llm.chat_model_for("lecturer", "Other-Model")


def test_chat_streams_pieces_and_returns_the_full_text(monkeypatch):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import ragapp.llm as llm

    fake = GenericFakeChatModel(messages=iter([AIMessage(content="Friday the 4th [1]")]))
    monkeypatch.setattr(llm, "chat_model", lambda: fake)
    pieces = []
    assert llm.chat([{"role": "user", "content": "when?"}], on_token=pieces.append) == "Friday the 4th [1]"
    assert len(pieces) > 1 and "".join(pieces) == "Friday the 4th [1]"
