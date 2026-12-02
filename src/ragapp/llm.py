"""The answering LLM, in one place: local Ollama, or the BUas LLM server (an OpenAI-compatible chat API).

Both are LangChain chat models (ChatOllama, ChatOpenAI), so the rest of the code calls one interface:
model.invoke(messages) -> an AIMessage with the reply text and its token counts (usage_metadata).
Both run at temperature 0 and without "thinking", so answers are repeatable and fast. Choose with LLM_BACKEND /
LLM_MODEL (config.py). Errors are raised, never hidden: if the server does not run the chosen model, the call fails
instead of quietly answering with another one.
"""

import json
from functools import lru_cache

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import convert_to_messages, convert_to_openai_messages
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from ragapp import config
from ragapp.tracing import record, tracer


def chat_model() -> BaseChatModel:
    """The chat model LLM_BACKEND / LLM_MODEL choose (one per setting per process: it keeps its HTTP connection)."""
    return chat_model_for(config.LLM_BACKEND, config.LLM_MODEL)


def chat_model_for(backend: str, model: str) -> BaseChatModel:
    """A chat model other than the answering one (e.g. the course map's labellers, course_links.py).
    backend "lecturer": the lecturer's OpenAI-compatible server, called like the BUas one."""
    if backend == "lecturer":
        if not (config.LECTURER_LLM_BASE_URL and config.LECTURER_LLM_API_KEY):
            raise RuntimeError("backend 'lecturer' needs LECTURER_LLM_BASE_URL and LECTURER_LLM_API_KEY in .env")
        return _build("buas", model, config.LECTURER_LLM_BASE_URL, config.LECTURER_LLM_API_KEY)
    return _build(backend, model, config.BUAS_LLM_BASE_URL, config.BUAS_LLM_API_KEY)


@lru_cache(maxsize=4)
def _build(backend: str, model: str, base_url: str, api_key: str) -> BaseChatModel:
    if backend == "ollama":
        # reasoning=False: qwen3 can "think" first; off = faster answers.
        # One num_ctx everywhere, so Ollama doesn't reload the model.
        return ChatOllama(model=model, temperature=0, num_ctx=8192, reasoning=False)
    if backend == "buas":
        if not (base_url and api_key):
            raise RuntimeError("LLM_BACKEND=buas needs BUAS_LLM_BASE_URL and BUAS_LLM_API_KEY in the .env file")
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=0,
            timeout=120,
            # Fields for this vLLM-style server, sent as they are. (ChatOpenAI would rename max_tokens to OpenAI's
            # newer max_completion_tokens; extra_body keeps the request the server has always received.)
            extra_body={
                "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False},  # as reasoning=False locally
                "reasoning_effort": "low",  # for models that always reason (from the server's example)
            },
        )
    raise ValueError(f"Unknown LLM_BACKEND {backend!r}: use 'ollama' or 'buas'")


def chat(messages, on_token=None) -> str:
    """Send chat messages (LangChain messages, or [{"role": ..., "content": ...}]) and return the reply text.
    on_token(text): called with each piece of the reply as the model writes it (streaming); the full text is
    still returned at the end.

    Traced as one "generation" step: the model and the token counts the backend reports (the prompt and the reply
    only with TRACE_CONTENT=1)."""
    with tracer.start_as_current_span("llm") as span:
        span.set_attribute("langfuse.observation.model.name", config.LLM_MODEL)
        span.set_attribute("gen_ai.request.model", config.LLM_MODEL)
        messages = convert_to_messages(messages)
        record(span, "generation", input=convert_to_openai_messages(messages), content=True, backend=config.LLM_BACKEND)
        try:
            if on_token:  # stream: the chunks add up to the same message invoke() returns
                reply = None
                for chunk in chat_model().stream(messages):
                    if chunk.content:
                        on_token(chunk.content)
                    reply = chunk if reply is None else reply + chunk
            else:
                reply = chat_model().invoke(messages)
        except openai.APIStatusError as error:  # the SDK's message is only "Error code: 404": add what the server said
            raise RuntimeError(f"BUas LLM server: {error.status_code} {error.response.text[:300]}") from error
        text = (reply.content or "").strip() if reply else ""
        usage = reply.usage_metadata if reply else None  # None when the backend reports no token counts
        if usage:
            span.set_attribute("langfuse.observation.usage_details",
                               json.dumps({"input": usage["input_tokens"], "output": usage["output_tokens"]}))
            span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
            span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
        record(span, output=text, content=True)
        return text
