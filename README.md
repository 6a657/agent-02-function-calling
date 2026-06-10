# 原生 Function Calling Agent

Agent 开发训练项目 02 — 使用 DeepSeek 原生 `tool_calls` API 的 Agent，对比文本 ReAct 的演进。

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env  # 填入 DeepSeek API Key
python examples/multi_tool_agent.py
pytest tests/ -v
```

---

## 项目 1 vs 项目 2：核心区别

```
项目 1（文本 ReAct）                    项目 2（Function Calling）
─────────────────────────              ─────────────────────────
Prompt 中包含工具描述文本               tools 参数传入 JSON Schema
模型输出自然语言 Action                 模型输出结构化 tool_calls
正则解析 Thought/Action                直接从 response 字段读取
"Observation: ..." 追加到对话            tool role 消息回传结果
不依赖特定 API                         需 API 支持 Function Calling
所有 LLM 通用                           更可靠、更少解析错误
```

## 架构

```
用户问题
    │
    ▼
┌──────────────────────────────────────┐
│  1. 构建 messages + tools Schema      │
│     System Prompt + User Question     │
│     + [工具1 JSON Schema, 工具2, ...] │
└──────────┬───────────────────────────┘
           │ chat_with_tools()
           ▼
┌──────────────────────────────────────┐
│  2. LLM 推理                          │
│     返回 finish_reason:                │
│     "stop" → 最终答案                 │
│     "tool_calls" → 需要调用工具       │
└──────────┬───────────────────────────┘
           │
     ┌─────┴─────────────┐
     │                   │
  "stop"           "tool_calls"
     │                   │
     │                   ▼
     │   ┌──────────────────────────┐
     │   │ 3. 执行每个 tool_call     │
     │   │    并行执行多个工具        │
     │   │    结果封装为 tool 消息    │
     │   └──────────┬───────────────┘
     │              │
     │              ▼
     │   ┌──────────────────────────┐
     │   │ 4. 回传 tool 消息         │
     │   │    {"role": "tool",       │
     │   │     "tool_call_id": id,   │
     │   │     "content": result}    │
     │   │    返回步骤 2             │
     │   └──────────────────────────┘
     │
     ▼
┌──────────────────────────────────────┐
│  返回最终答案                         │
└──────────────────────────────────────┘
```

---

## 面试核心知识点

### Q1: Function Calling 的原理是什么？模型是真的"调用"了函数吗？

**回答框架**：

Function Calling 不是模型直接执行代码，而是一种**输出格式约束**。流程：

1. 开发者通过 `tools` 参数传入 JSON Schema 定义的工具列表
2. 模型在推理时，如果判断需要调用工具，会输出结构化的 `tool_calls`（包含函数名和 JSON 参数）
3. **开发者代码**（不是模型）解析 `tool_calls`，执行对应的 Python/JS 函数
4. 执行结果以 `tool` 角色消息回传给模型
5. 模型基于结果继续推理或生成最终答案

类比：模型是"大脑"，它决定要做什么、参数是什么；开发者代码是"手"，实际执行操作。

### Q2: 文本 ReAct 和原生 Function Calling 各有什么优劣？

**回答框架**：

| 维度 | 文本 ReAct | Function Calling |
|------|-----------|------------------|
| **可靠性** | 需要正则解析，可能失败 | 结构化返回，100% 可解析 |
| **并行调用** | 不支持 | 原生支持多个 tool_call |
| **参数校验** | 无，模型可能生成非法参数 | JSON Schema 约束 + enum |
| **兼容性** | 所有 LLM 通用 | 需 API 支持 |
| **灵活性** | 可以自定义任意格式 | 受限于 API 格式 |
| **调试** | 文本可读性好 | 结构化日志方便追踪 |

实际工程中选型：如果调用的是 OpenAI/DeepSeek 等主流 API，用 Function Calling；如果是本地模型或不支持 FC 的 API，降级为文本 ReAct。

### Q3: `tool_choice` 参数有什么作用？

**回答框架**：

- `"auto"`（默认）：模型自行决定是否调用工具、调用哪个工具
- `"required"`：强制模型至少调用一个工具。适用于"必须先获取数据再回答"的场景
- `"none"`：禁止调用工具。适用于纯对话
- `{"type": "function", "function": {"name": "xxx"}}`：强制调用指定工具。适用于确定性的工作流（比如第一步必须查天气）

### Q4: 如何处理 Function Calling 中的错误？

**回答框架**（对照 `agent.py` 实现）：

1. **工具不存在**：返回错误消息给模型，让模型选择其他工具
2. **参数格式错误**：JSON Schema 已在源头约束，模型不会生成非法 JSON；但如果参数语义错误（如城市名不存在），工具返回具体错误，模型看到后会修正
3. **工具执行异常**：catch 异常并返回错误描述，模型会自动重试
4. **循环检测**：`max_steps` 上限防止无限循环

### Q5: 什么时候需要并行调用多个工具？

**回答框架**：

- 多个独立查询：如"同时查北京、上海、深圳的天气"
- 交叉验证：如"查天气 API A 和 API B，对比结果"
- 多步计算的前置数据收集：先并行获取所有数据，再做综合分析

并行调用减少 LLM 调用次数，降低延迟和成本。

### Q6: 如何从文本 ReAct 迁移到 Function Calling？

**回答框架**：

关键改动只有 3 处：

1. **工具定义**：从文本描述 → JSON Schema（`to_openai_schema()`）
2. **LLM 请求**：从 `chat(messages)` → `chat(messages, tools=[...])`
3. **响应解析**：从正则提取 → 读取 `response.choices[0].message.tool_calls`

对话消息结构也变了：
- 文本 ReAct：追加 `{"role": "user", "content": "Observation: ..."}`
- Function Calling：追加 `{"role": "tool", "tool_call_id": id, "content": "..."}`

---

## 关键代码路径

| 文件 | 关键函数 | 说明 |
|------|---------|------|
| `src/llm.py` | `chat_with_tools()` | 发送带 tools 的请求，返回结构化响应 |
| `src/tools.py` | `Tool.to_openai_schema()` | 工具定义 → OpenAI FC Schema |
| `src/agent.py` | `FunctionCallingAgent.run()` | 主循环：调用 LLM → 检查 finish_reason → 执行工具 |
| `src/agent.py` | 第 120-127 行 | 工具结果以 `tool` 角色消息回传 |
