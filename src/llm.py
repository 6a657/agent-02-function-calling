"""
LLM 后端 — 原生 Function Calling 支持。

面试要点：
- 与项目 1 的文本 ReAct 不同，这里模型直接返回结构化的 tool_calls 字段
- tool_choice: 控制模型是否必须调用工具
  - "auto": 模型自行决定（默认）
  - "required": 强制调用至少一个工具
  - "none": 禁止调用工具
  - {"type": "function", "function": {"name": "xxx"}}: 强制调用特定工具
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def build_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
    )


def chat_with_tools(
    messages: list[dict],
    tools: list[dict],
    model: str = "deepseek-chat",
    tool_choice: str = "auto",
) -> dict:
    """
    发送 Chat Completion 请求，返回模型响应。

    返回格式:
    {
        "content": str | None,        # 文本内容（可能为 None）
        "tool_calls": list[dict] | None,  # 工具调用列表
        "finish_reason": str,          # stop | tool_calls | length
    }
    """
    client = build_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        temperature=0,
    )
    choice = response.choices[0]
    msg = choice.message

    tool_calls = None
    if msg.tool_calls:
        import json
        tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "arguments": json.loads(tc.function.arguments),
            }
            for tc in msg.tool_calls
        ]

    return {
        "content": msg.content,
        "tool_calls": tool_calls,
        "finish_reason": choice.finish_reason,
    }
