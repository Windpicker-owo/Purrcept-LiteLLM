# 决策端点

LiteLLMDecisionBackend 实现 Core 的 DecisionBackend，使用
`litellm.adecisions(input=..., questions=...)`。所有供应商共享 Core 请求与响应，
Jev 的 System One wire format 由 LiteLLM 转换。该能力从 LiteLLM 1.104.2 起可用，
本仓库锁定并离线验证该稳定版本。

```python
from purrcept_core.models import DecisionModel
from purrcept_litellm import LiteLLMDecisionBackend

backend = LiteLLMDecisionBackend(timeout=30)
jev = DecisionModel(backend, "typesafe/jev-latest")
luna = DecisionModel(backend, "openai/gpt-6-luna")
```

供应商凭据默认由 LiteLLM 从 TYPESAFE_API_KEY 或 OPENAI_API_KEY 读取，也可以显式传入
api_key / api_base。若两个供应商使用不同显式凭据，应构造不同 Backend。
配置只包括连接参数与 default_options，没有聊天的缓存、流式、续接或生成设置。

## 能力与限制

- 三类问题统一为 predicate、choice、score，并保留 per-question refusal。
- 每次最多 128 个问题；Choice 最多 255 项，Score 最多 10 个等级，图片最多 128 张。
- 图文输入编译为一个 user 消息；URL 原样保留，ImageBytes 转为 data URL。
  alt_text 是额外文字证据，不替代原始图片。
- OpenAI 支持图片；当前 Jev 不支持图片时，LiteLLM 会在发出 HTTP 请求前拒绝。
- Core 区分 `True` 与 `"true"`，但 LiteLLM 当前不允许同一问题同时使用这两个值；
  `False` / `"false"` 同理。适配器明确拒绝碰撞，不静默改名或强制转换。
- 返回的 score 保持零基等级范围，不转为百分制；confidence 不重新计算。

参数放在 `provider_options={"purrcept_litellm": {...}}`，单次选项覆盖 default_options。
例如 `safety_identifier`、`custom_llm_provider`、`extra_headers`。模型、输入、问题、
凭据、timeout、metadata、流式和 callback 字段由 Backend 拥有，不能通过 options 改写。
request.metadata 传给 LiteLLM 的观测系统，不增加供应商业务请求字段。

## 观测与生命周期

可向聊天和决策 Backend 注入同一组 Runtime 拥有的 callbacks。每次调用都复制 callback
列表，默认 SDK 路径等待自身的终止回调完成，取消时释放自己的等待信号。
Runtime 在所有调用完成后负责 force_flush 和 shutdown，Backend 不注册全局回调。

现有 create_opentelemetry_callback 同时支持决策。NO_CONTENT 不导出输入、问题或答案
正文；SPAN_ONLY 的 input.value 记录证据及问题，output.value 记录完整标准化答案。
LiteLLM 的决策响应不提供聊天回调依赖的 get 方法，因此观测层只转换自身读取的视图。

## 已知标准化边界

LiteLLM 1.109.1 会把部分缺失或类型不匹配的上游答案转为 refusal，但不会为 TypeSafe
缺失的 choice 概率项补零；不完整的分布会被 Core 拒绝。Core 与适配器能验证 SDK
返回的值域和对应关系，无法恢复被丢弃的原始信息。
`tests/test_decision_sdk.py` 使用真实 SDK 和模拟 HTTP 固定这些行为，不访问真实供应商。

可注入 `decision=` 异步 callable 进行离线测试，它须返回 OpenAI Decisions 形状。
自定义 callable 自行负责回调调度；Backend 不等待它未承诺执行的 SDK 回调。

## 示例

```powershell
$env:PURRCEPT_DECISION_MODEL = "typesafe/jev-latest"
uv run python examples/03_decisions.py
uv run python examples/04_image_decision.py ./product.png
```

文本示例需要供应商对应的环境变量密钥；图片示例默认使用 OpenAI，支持 PNG/JPEG/WebP/GIF。
真实集成测试需显式设置 PURRCEPT_LITELLM_RUN_INTEGRATION=1 及 PURRCEPT_DECISION_MODEL，
默认离线测试不会调用外部服务。
