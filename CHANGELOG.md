# Changelog

All notable changes to `purrcept_litellm` are documented here.

## 0.2.3 - 2026-12-15

- Expose request and decision compilation without contacting a provider.
  Callers can use the compiler identity to invalidate cached estimates.
- Forward audio from tool results in a user media message alongside images.
- Require LiteLLM 1.109.1 and update the validated SDK lock.
- Add backend-level `cache_mode`. Non-AUTO request policies override this default;
  AUTO no longer injects explicit cache breakpoints unless the backend opts in.
  DISABLED omits adapter hints without promising to disable provider-side implicit
  caching. PREFER and EXPLICIT retain stable instruction, tool and history markers.
- Reject strict AUTO caching without an explicit cache policy instead of promising
  provider-side implicit cache behavior that the adapter cannot enforce.
- Validate the updated TypeSafe SDK behavior: missing choice probabilities remain
  incomplete and are rejected by Core instead of being silently filled with zero.

## 0.2.0 - 2026-10-21

- Resolve Core from PyPI in development and distribution installs; remove the sibling
  editable source override so clean environments use the same dependency contract.

- Add LiteLLMDecisionBackend, typed decision conversion, and decision-aware OTel summaries.
- Require Core 0.6.0 and LiteLLM 1.104.2; lock the validated SDK and share callback lifecycle
  ownership across chat and decisions. Add mocked-HTTP SDK tests and text/image examples.

- Normalize DeepSeek's native `prompt_cache_hit_tokens` when standard cache
  counters are unavailable, for both final responses and streamed usage. Preserve
  explicit standard zero counts and avoid counting cache hits twice in input totals.

## 0.1.3 - 2026-09-08

- Publish validated wheel and source distributions automatically when a GitHub Release
  is published, using PyPI Trusted Publishing and an isolated publishing job.

- Remove obsolete non-streaming and pre-image-split cache/error branches; cover
  cache fallback past assistant tool calls without marking dynamic reminders.
- Require LiteLLM 1.100.0 for upstream DeepSeek vision forwarding (#38397).
  Verify tool-result image bytes at a loopback HTTP receiver after the real SDK
  transformations; retain native DeepSeek routing without local provider patches.
- Map images in Core tool results to a labelled user media message after the complete
  adjacent tool-response group. Chat Completions tool messages remain text-only;
  original Core history, tool-call identities, errors and reminder ordering are preserved.

- Emit Core `ReasoningDelta` events for readable provider reasoning while preserving
  the final `ReasoningBlock` and keeping assistant text on its own channel. Requires Core 0.5.1.

- Serialize Core `SystemReminder` values as Chat Completions `user` messages.
  Only `SystemInstruction` remains `system`. `INSTRUCTIONS` placement still
  precedes history; `TAIL` / `AUTO` follow it. Emitting reminders as `system`
  let gateways hoist them into the prompt prefix and truncate prefix cache.
- Treat `cache="auto"` as `prefer`: mark the stable instruction, last tool, and
  growing transcript. Never attach `cache_control` to reminder messages.
- Always send `stream=true`. Callers without an event sink still receive the
  assembled `ModelResponse`; non-streaming completions were timing out on long
  generations.

## 0.1.0 - 2026-07-28

- Add a LiteLLM-backed implementation of the `purrcept_core.models.ModelBackend`
  protocol.
- Map text, images, tool calls, tool results, settings, usage, reasoning data,
  provider metadata, and streaming events.
- Preserve Core prompt-control ordering and reminder lifecycle semantics.
- Add namespaced LiteLLM options, immutable backend configuration, prompt-cache
  hints, and normalized provider errors.
- Add Core provider-conformance coverage, offline unit tests, runnable examples,
  and an opt-in real-provider integration test.
- Add OpenInference LLM classification, compact request/response summaries, and
  structured tool schemas so Phoenix can render role-grouped prompts and Span Replay.
