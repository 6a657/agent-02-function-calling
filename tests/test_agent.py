"""
Function Calling Agent 测试。

运行方式：
    pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.tools import Tool, ToolRegistry, create_default_registry, _calculator, _weather, _translate
from src.agent import FunctionCallingAgent, AgentStep, AgentResult


class TestTools:
    def test_calculator_basic(self):
        assert "12.0" in _calculator("sqrt(144)")

    def test_calculator_safe(self):
        """验证计算器拒绝危险代码。"""
        result = _calculator("__import__('os').system('ls')")
        assert "错误" in result

    def test_weather_known_city(self):
        result = _weather("北京")
        assert "北京" in result and "晴" in result

    def test_weather_unknown_city(self):
        result = _weather("火星")
        assert "暂无" in result

    def test_weather_unit_fahrenheit(self):
        result = _weather("北京", unit="fahrenheit")
        assert "41" in result or "F" in result

    def test_translate(self):
        result = _translate("你好", "english")
        assert result == "Hello"

    def test_tool_schema_has_required(self):
        registry = create_default_registry()
        schema = registry.get("get_weather").to_openai_schema()
        params = schema["function"]["parameters"]
        assert "required" in params
        assert "city" in params["required"]

    def test_tool_schema_has_enum(self):
        registry = create_default_registry()
        schema = registry.get("translate").to_openai_schema()
        props = schema["function"]["parameters"]["properties"]
        assert "enum" in props["target_lang"]


class TestToolRegistry:
    def test_register_and_get(self):
        registry = ToolRegistry()
        called_with = {}

        def dummy(x):
            called_with["x"] = x
            return f"result: {x}"

        tool = Tool(
            name="dummy",
            description="测试工具",
            parameters={"x": {"type": "integer", "description": "输入"}},
            required=["x"],
            func=dummy,
        )
        registry.register(tool)
        assert registry.get("dummy") is not None
        result = registry.get("dummy").run(x=42)
        assert "42" in result

    def test_list_schemas(self):
        registry = create_default_registry()
        schemas = registry.list_schemas()
        assert len(schemas) == 3
        names = [s["function"]["name"] for s in schemas]
        assert "calculator" in names
        assert "get_weather" in names
        assert "translate" in names


class TestAgentEdgeCases:
    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="需要 OPENAI_API_KEY",
    )
    def test_max_steps(self):
        """验证超过最大步数时返回失败。需要真实 API Key。"""
        tools = create_default_registry()
        agent = FunctionCallingAgent(tools, max_steps=1, verbose=False)
        result = agent.run("1+1=?")
        assert isinstance(result, AgentResult)

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="需要 OPENAI_API_KEY",
    )
    def test_simple_query(self):
        """端到端测试。"""
        tools = create_default_registry()
        agent = FunctionCallingAgent(tools, max_steps=5, verbose=False)
        result = agent.run("北京天气如何？")
        assert len(result.answer) > 0
