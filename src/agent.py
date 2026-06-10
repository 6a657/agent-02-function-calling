"""
原生 Function Calling Agent。

面试要点：
- 与项目 1 的文本 ReAct 不同，这里使用 OpenAI/DeepSeek 原生的 tool_calls API
- 核心流程: LLM 推理 → 检查 finish_reason → 执行工具 → 回传 tool 消息 → 循环

关键区别（对比项目 1 文本 ReAct）:
┌──────────────────┬─────────────────────────┬──────────────────────────┐
│                  │ 项目 1: 文本 ReAct       │ 项目 2: Function Calling   │
├──────────────────┼─────────────────────────┼──────────────────────────┤
│ 工具定义          │ 文本拼入 Prompt          │ JSON Schema 传入 API      │
│ 工具调用解析      │ 正则提取 Thought/Action  │ 模型直接返回 tool_calls    │
│ 工具结果回传      │ "Observation: ..." 文本  │ {"role":"tool", ...} 消息  │
│ 并行调用          │ 不支持                   │ 原生支持                  │
│ 兼容性            │ 任何 LLM                 │ 需 API 支持               │
└──────────────────┴─────────────────────────┴──────────────────────────┘
"""

import json
from dataclasses import dataclass, field

from src.llm import chat_with_tools
from src.tools import ToolRegistry


@dataclass
class ToolCallRecord:
    """单次工具调用记录。"""
    tool_name: str
    arguments: dict
    result: str


@dataclass
class AgentStep:
    """单步执行记录。"""
    step_num: int
    thought: str | None          # 模型的文本思考
    tool_calls: list[ToolCallRecord] | None
    is_final: bool


@dataclass
class AgentResult:
    answer: str
    steps: list[AgentStep]
    total_llm_calls: int
    total_tool_calls: int
    success: bool


SYSTEM_PROMPT = """你是一个具备工具调用能力的 AI Agent。你可以使用提供的工具来完成用户的任务。

重要规则:
1. 遇到需要外部信息或计算的任务时，必须调用对应工具
2. 工具返回结果后，基于结果继续分析
3. 如果工具调用失败，分析原因并尝试修正
4. 最终给用户的回答要清晰完整，引用工具返回的实际数据
5. 如果一次需要查询多个信息，可以同时调用多个工具"""


class FunctionCallingAgent:
    """原生 Function Calling Agent。"""

    def __init__(
        self,
        tools: ToolRegistry,
        model: str = "deepseek-chat",
        max_steps: int = 10,
        verbose: bool = True,
    ):
        self.tools = tools
        self.model = model
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, question: str) -> AgentResult:
        """执行 Agent 循环。"""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        tool_schemas = self.tools.list_schemas()
        steps: list[AgentStep] = []
        llm_calls = 0
        total_tool_calls = 0

        for i in range(1, self.max_steps + 1):
            if self.verbose:
                print(f"\n{'='*50}")
                print(f"Step {i}/{self.max_steps}")
                print(f"{'='*50}")

            # ── 调用 LLM ──
            response = chat_with_tools(
                messages, tool_schemas, model=self.model, tool_choice="auto"
            )
            llm_calls += 1

            if self.verbose:
                print(f"[finish_reason]: {response['finish_reason']}")
                if response["content"]:
                    print(f"[content]: {response['content']}")
                if response["tool_calls"]:
                    for tc in response["tool_calls"]:
                        print(f"[tool_call]: {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False)})")

            # ── 判断终止条件 ──
            # finish_reason == "stop" 表示模型认为不需要更多工具调用
            if response["finish_reason"] == "stop" and response["content"]:
                steps.append(AgentStep(
                    step_num=i,
                    thought=response["content"],
                    tool_calls=None,
                    is_final=True,
                ))
                if self.verbose:
                    print(f"\n✅ Agent 完成，{llm_calls} 次 LLM 调用，{total_tool_calls} 次工具调用")
                return AgentResult(
                    answer=response["content"],
                    steps=steps,
                    total_llm_calls=llm_calls,
                    total_tool_calls=total_tool_calls,
                    success=True,
                )

            # ── 无工具调用但也没有文本 ──
            if not response["tool_calls"]:
                # 追加 assistant 消息并提示继续
                assistant_msg = {"role": "assistant", "content": response["content"] or ""}
                messages.append(assistant_msg)
                messages.append({
                    "role": "user",
                    "content": "请继续。如果需要调用工具获取信息，请调用工具。"
                    "如果已有最终答案，请直接回答。",
                })
                steps.append(AgentStep(
                    step_num=i,
                    thought=response["content"],
                    tool_calls=None,
                    is_final=False,
                ))
                continue

            # ── 执行工具调用 ──
            tool_records = []
            assistant_msg = {
                "role": "assistant",
                "content": response["content"],
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in response["tool_calls"]
                ],
            }
            messages.append(assistant_msg)

            for tc in response["tool_calls"]:
                result = self._execute_tool(tc["name"], tc["arguments"])
                total_tool_calls += 1
                tool_records.append(ToolCallRecord(
                    tool_name=tc["name"],
                    arguments=tc["arguments"],
                    result=result,
                ))

                if self.verbose:
                    print(f"[result]: {result}")

                # 每个工具结果以 tool 角色消息回传
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                })

            steps.append(AgentStep(
                step_num=i,
                thought=response["content"],
                tool_calls=tool_records,
                is_final=False,
            ))

        return AgentResult(
            answer="Agent 在最大步数内未能完成任务。",
            steps=steps,
            total_llm_calls=llm_calls,
            total_tool_calls=total_tool_calls,
            success=False,
        )

    def _execute_tool(self, tool_name: str, args: dict) -> str:
        tool = self.tools.get(tool_name)
        if tool is None:
            return f"工具 '{tool_name}' 不存在。可用: {self.tools.tool_names}"
        return tool.run(**args)
