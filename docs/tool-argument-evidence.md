# Tool argument observation semantics

For a non-streaming return value, `LiteLLMBackend.generate` emits
`ModelStreamStarted` and available `ToolCallDelta` values before the existing
single JSON repair and response validation. A valid response then emits text,
usage and `ModelStreamCompleted`, without repeating tool parameters. Actual
streams retain incremental observations and repair only after assembly.
Provider-declared truncated tool parameters remain non-executable.

For string-shaped input, `ToolCallDelta.arguments_delta` preserves the text
LiteLLM handed to the adapter, including whitespace and malformed syntax.
Object-shaped input emits its JSON projection, not invented provider-authored
source text. Neither representation promises unnormalized HTTP bytes.

Successful `provider_metadata.purrcept_tool_arguments` includes
`source="litellm"` and tool-indexed `calls`. Records contain the index,
execution call ID, provider call ID, input form, available parameters and
`generation_complete`. Input forms distinguish `string`, `object`, `null`,
`missing` and `unsupported`; mixed stream forms use `mixed`. Stream parameters
are the joined observations for that tool. `generation_complete` only denotes
whether the provider reported `length`; it cannot prove the provider or LiteLLM
performed no other normalization or clipping.

Non-streaming start events carry the same evidence namespace, so repair,
length and structural failures still leave acquired material with observers.
Neither failures nor observer cancellation emit a successful terminal event.
Observer exceptions propagate. Unsupported but JSON-representable scalar or
array parameters remain in start metadata, without becoming an executable
object or tool fragment. Non-JSON, non-finite, cyclic or missing values instead
have an `unavailable_reason`; no `repr` is fabricated as source material.
Executable parameters and tool order retain existing conversion rules.

Non-streaming tool observations now precede response text. This observable
change replaces events synthesized from already repaired tool objects.
Applications save events and pair original parameters with final objects per
attempt, owning evidence limits, failure reasons and retry isolation. The SDK
does not write application storage, decide retries or inject audit material
into model history. Hidden upstream content is outside this evidence contract.
