import json

import httpx
import pytest

from llm import ToolCall, Usage, chat


def openai_reply_with_tool_call() -> httpx.Response:
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_customer",
                                "arguments": '{"customer_id": "CUST-001"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 7},
    }
    return httpx.Response(200, json=body)


async def test_chat_sends_tools_in_request_body():
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return openai_reply_with_tool_call()

    tools = [{"type": "function", "function": {"name": "get_customer", "parameters": {}}}]
    await chat([{"role": "user", "content": "who is CUST-001?"}], tools, transport=httpx.MockTransport(handler))

    sent_body = json.loads(seen_requests[0].content)
    assert sent_body["tools"] == tools


async def test_chat_parses_tool_calls_with_decoded_arguments():
    def handler(request: httpx.Request) -> httpx.Response:
        return openai_reply_with_tool_call()

    reply = await chat(
        [{"role": "user", "content": "who is CUST-001?"}], [], transport=httpx.MockTransport(handler)
    )

    [tool_call] = reply.tool_calls
    assert tool_call == ToolCall(id="call_1", name="get_customer", arguments={"customer_id": "CUST-001"})


async def test_chat_exposes_finish_reason():
    def handler(request: httpx.Request) -> httpx.Response:
        return openai_reply_with_tool_call()

    reply = await chat(
        [{"role": "user", "content": "who is CUST-001?"}], [], transport=httpx.MockTransport(handler)
    )

    assert reply.finish_reason == "tool_calls"


async def test_chat_exposes_token_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        return openai_reply_with_tool_call()

    reply = await chat(
        [{"role": "user", "content": "who is CUST-001?"}], [], transport=httpx.MockTransport(handler)
    )

    assert reply.usage == Usage(prompt_tokens=42, completion_tokens=7)


async def test_chat_raises_http_status_error_on_non_2xx():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limit exceeded"}})

    with pytest.raises(httpx.HTTPStatusError) as excinfo:
        await chat([], [], transport=httpx.MockTransport(handler))

    assert excinfo.value.response.status_code == 429


@pytest.fixture
def configured_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://fake-host:9999/v1")
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")


async def test_chat_posts_to_env_configured_base_url(configured_env):
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return openai_reply_with_tool_call()

    await chat([], [], transport=httpx.MockTransport(handler))

    assert str(seen_requests[0].url) == "http://fake-host:9999/v1/chat/completions"


async def test_chat_requests_env_configured_model(configured_env):
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return openai_reply_with_tool_call()

    await chat([], [], transport=httpx.MockTransport(handler))

    assert json.loads(seen_requests[0].content)["model"] == "fake-model"


async def test_chat_sends_env_configured_api_key_as_bearer(configured_env):
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return openai_reply_with_tool_call()

    await chat([], [], transport=httpx.MockTransport(handler))

    assert seen_requests[0].headers["authorization"] == "Bearer fake-key"
