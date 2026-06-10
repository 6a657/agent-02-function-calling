"""
工具系统 — 原生 Function Calling 版本。

面试要点：
- JSON Schema 参数类型系统更严格：string / number / integer / boolean / object / array / enum
- required 字段让模型知道哪些参数必须提供
- description 是工具选择的关键信号——模型根据 description 决定调用哪个工具
- enum 约束可以限制参数的可选值，减少错误

与项目 1 的核心区别：
- 项目 1: 工具描述以文本形式拼入 Prompt，模型输出自然语言 Action
- 项目 2: 工具以 JSON Schema 传入 tools 参数，模型输出结构化 tool_calls
"""

import json
import math
from typing import Any, Callable


class Tool:
    """精确定义的工具，包含严格 JSON Schema。"""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict,  # {"param_name": {"type": "...", "description": "...", "enum": [...]}}
        required: list[str],
        func: Callable,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.required = required
        self.func = func

    def to_openai_schema(self) -> dict:
        """转换为 OpenAI/DeepSeek Function Calling 格式。"""
        properties = {}
        for pname, pdef in self.parameters.items():
            prop = {"type": pdef["type"], "description": pdef["description"]}
            if "enum" in pdef:
                prop["enum"] = pdef["enum"]
            properties[pname] = prop

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": self.required,
                },
            },
        }

    def run(self, **kwargs) -> str:
        try:
            return str(self.func(**kwargs))
        except Exception as e:
            return f"工具执行错误: {e}"


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_schemas(self) -> list[dict]:
        return [t.to_openai_schema() for t in self._tools.values()]

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())


# ═══════════════════════════════════════════
# 内置工具
# ═══════════════════════════════════════════

def _calculator(expression: str) -> str:
    builtins_allowed = {
        "abs": abs, "round": round, "pow": pow,
        "min": min, "max": max, "sum": sum,
    }
    math_allowed = {
        "sqrt", "sin", "cos", "tan",
        "log", "log10", "log2", "exp",
        "pi", "e", "ceil", "floor",
    }
    safe_globals = {"__builtins__": {}}
    safe_globals.update(builtins_allowed)
    for name in math_allowed:
        safe_globals[name] = getattr(math, name)
    try:
        return f"{eval(expression, safe_globals, {})}"
    except Exception as e:
        return f"计算错误: {e}"


def _weather(city: str, unit: str = "celsius") -> str:
    """模拟天气查询。生产环境替换为真实天气 API。"""
    weather_db = {
        "北京": {"celsius": "5°C 晴", "fahrenheit": "41°F 晴"},
        "上海": {"celsius": "12°C 多云", "fahrenheit": "54°F 多云"},
        "深圳": {"celsius": "22°C 小雨", "fahrenheit": "72°F 小雨"},
        "杭州": {"celsius": "15°C 阴", "fahrenheit": "59°F 阴"},
        "成都": {"celsius": "10°C 雾", "fahrenheit": "50°F 雾"},
    }
    city_info = weather_db.get(city)
    if not city_info:
        return f"暂无 {city} 的天气数据。支持城市: {', '.join(weather_db.keys())}"
    return f"{city}: {city_info.get(unit, city_info['celsius'])}"


def _translate(text: str, target_lang: str) -> str:
    """模拟翻译。"""
    mock_db = {
        ("你好", "english"): "Hello",
        ("谢谢", "english"): "Thank you",
        ("人工智能", "english"): "Artificial Intelligence",
        ("Hello", "chinese"): "你好",
        ("Thank you", "chinese"): "谢谢",
    }
    result = mock_db.get((text, target_lang.lower()))
    if result:
        return result
    return f"[将 '{text}' 翻译为 {target_lang} 的模拟结果]"


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(Tool(
        name="calculator",
        description="执行数学计算。支持四则运算、幂运算、三角函数、对数等。",
        parameters={
            "expression": {
                "type": "string",
                "description": "数学表达式，如 '2**10 + sqrt(144)'",
            }
        },
        required=["expression"],
        func=_calculator,
    ))

    registry.register(Tool(
        name="get_weather",
        description="查询指定城市的当前天气。",
        parameters={
            "city": {
                "type": "string",
                "description": "城市名称，如 北京、上海、深圳、杭州、成都",
            },
            "unit": {
                "type": "string",
                "description": "温度单位",
                "enum": ["celsius", "fahrenheit"],
            },
        },
        required=["city"],
        func=_weather,
    ))

    registry.register(Tool(
        name="translate",
        description="将文本翻译为目标语言。",
        parameters={
            "text": {
                "type": "string",
                "description": "要翻译的文本",
            },
            "target_lang": {
                "type": "string",
                "description": "目标语言（english 或 chinese）",
                "enum": ["english", "chinese"],
            },
        },
        required=["text", "target_lang"],
        func=_translate,
    ))

    return registry
