"""
Function Calling Agent 使用示例 — 展示多工具并行调用。

运行方式：
    python examples/multi_tool_agent.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import FunctionCallingAgent
from src.tools import create_default_registry


def main():
    tools = create_default_registry()
    agent = FunctionCallingAgent(tools, max_steps=10, verbose=True)

    questions = [
        # 单工具调用
        "北京今天天气怎么样？",

        # 多工具并行：同时查多个城市天气
        "帮我同时查一下北京、上海、深圳三个城市的天气。",

        # 工具 + 推理
        "杭州现在的温度是多少摄氏度？如果换算成华氏度，是多少？",

        # 计算 + 翻译组合
        "计算 2 的 10 次方，然后把这个结果用英文表达。",

        # 复杂组合
        "上海和杭州哪个城市现在更暖和？请告诉我各自的气温和最终结论。",
    ]

    for q in questions:
        print(f"\n{'#'*60}")
        print(f"# {q}")
        print(f"{'#'*60}")
        result = agent.run(q)
        print(f"\n📝 最终答案: {result.answer}")
        print(f"📊 LLM 调用: {result.total_llm_calls} | 工具调用: {result.total_tool_calls}")


if __name__ == "__main__":
    main()
