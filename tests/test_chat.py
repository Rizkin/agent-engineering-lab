import json

import httpx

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
