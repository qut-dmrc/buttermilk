# Archival 0.x Design Note: PR #435 Cross-Provider Prompt Caching

> **Archival 0.x Context**: Historical design analysis for outgoing 0.x `litellm` prompt caching. Preserved strictly for historical context and superseded for v2.0 by [v2 Architecture](../specs/v2-architecture.md) and [ADR-0002](../adr/0002-llm-client-and-batch-strategy.md).

- **Historical Status**: Design for PR #435 (supersedes the single-system-breakpoint implementation initially proposed on PR #435)
- **Historical Scope**: `buttermilk/_core/llms.py`, `buttermilk/templates/prompt/score.jinja2`, tests. Wrapper simplification was explicitly scoped out (see Wrapper Simplification below).
- **Code Anchor**: References `_add_anthropic_cache_control`, `to_litellm_messages`, and `_create_client` from the 0.x `litellm` caching branch history.

This archival note evaluates four review assumptions and captures the cross-provider structural finding: **one byte-identical leading system block with a `cache_control` breakpoint works across providers**, whereas splitting each template variable into its own turn **breaks Gemini implicit prefix caching**.

---

## The Four Assumptions, Checked Against Live Evidence

The four review assumptions were checked against (a) the live cache-variant matrix on PR #432 (`tests/test_prompt_cache_variants.py`), (b) provider caching documentation, and (c) the `litellm` 1.83 source.

### Assumption One: Splitting each template variable into its own turn enables incremental caching

**Disproven (proposed split is actively harmful).** Tested live on PR #432 (`>5000`-token prefix clearing every floor, three variants):

| Variant              | Structure                                          | gpt-5-nano  | gemini-3.1-flash-lite | claude-haiku-4.5 |
| -------------------- | -------------------------------------------------- | ----------- | --------------------- | ---------------- |
| A (stuffed)          | reused + variable in one UserMessage               | 5632 cached | **0**                 | 0                |
| **B (system block)** | reused as one leading SystemMessage, variable last | 5632 cached | **4071 cached (HIT)** | 0                |
| C (same-role split)  | reused split across consecutive user messages      | 5632 cached | **0**                 | 0                |

Caching is a **token-level prefix match**, not per-turn. Splitting one variable per message does not make each message independently cacheable; worse, variant C **zeroes Gemini's cache**, which matched only when reused content formed a _single_ leading SystemMessage (variant B).

**Conclusion**: Message-splitting must not be adopted; the lever is _variant B_ (reused content as a single leading system block).

### Assumption Two: `cache_control` should be added at each variable boundary

**Half right.** `cache_control` is required for Anthropic, and `litellm` translates it, but it marks a **prefix breakpoint** (Anthropic allows max 4) rather than per-turn caches. Gemini and OpenAI ignore the field harmlessly and cache implicitly from prefix position, so the single useful breakpoint sits on the _stable system block_.

### Assumption Three: `litellm` already offers a declarative upstream mechanism

**Partly true, with a code-quality win.** `litellm` 1.83 provides `AnthropicCacheControlHook` + declarative `cache_control_injection_points=[{"location": "message", "role": "system"}]` (`litellm/integrations/anthropic_cache_control_hook.py`), deleting ~40 lines of custom string/list-content helper logic while retaining 0.x Anthropic gating.

### Assumption Four: Strip model-specific wrappers into minimal routing

**Auth plumbing, not caching, and scoped out.** `_create_client()` branches in 0.x `llms.py` handled GCP auth wiring (`vertex_project`/`vertex_location`, access-token injection, token refresh). Consolidating those branches carries full-roster regression risk and belongs in its own task.

---

## Cross-Provider Design

**Assemble the large reused content (instructions + criteria) as one byte-identical leading system block, place per-record variable content in trailing turns, and stamp `cache_control: ephemeral` on the system block.**

- **Gemini / Vertex-Gemini**: caches the leading system block implicitly (`cache_control` ignored harmlessly).
- **OpenAI / Vertex-OpenAI**: caches the common prefix implicitly.
- **Anthropic / Anthropic-Vertex**: `cache_control` is required and translated by `litellm`.
- **Llama / DeepSeek / Mistral-Vertex**: no provider prefix caching applies; excluded from cache assertions.

```text
[ system: instructions + CRITERIA ]   <-- cache_control breakpoint   (constant across calls, ~21k tok)
[ user:   RECORD / article ]                                         (per-record variable, ~840 tok, last)
```

`judge.jinja2` already matches this shape, placing instructions and criteria inside `# System:` and `{{record}}` in a trailing turn.

---

## Template Fix: `score.jinja2`

`score.jinja2` interleaved constant instructions with per-record `{{ source }}` and `{{ expected }}` inside `# System:`. Moving `{{ source }}` and `{{ expected }}` after the system block restores a clean constant prefix:

```text
# System:
  reviewer role + {{ instructions }}    <-- cache_control breakpoint   (constant)
# User:
  {{ source }}                                                       (per-record)
# User:
  {{ expected }}
  {{ answers }}                                                      (variable, last)
```

---

## Breakpoint Budget

Anthropic allows 4 breakpoints; PR #435 spent **one** (end of the instructions/criteria system block), leaving 3 spare. A second breakpoint after the record turn was deferred because its payoff depended on downstream study run-order (record-contiguous expansion or 1h TTL).

---

## Summary of Proposed 0.x Code Changes

1. Replace hand-rolled `_add_anthropic_cache_control()` with `cache_control_injection_points=[{"location": "message", "role": "system"}]` under Anthropic gating.
2. Keep `client_type` Anthropic gating (in 0.x PR #435).
3. Restructure `score.jinja2` per the template layout above.
4. Add a prefix floor warning when below model cache floors (4096 tokens for Opus/Haiku-4.5; 2048 tokens for Sonnet-4.6).
5. Test that no per-call tokens (`run_number`, timestamps, UUIDs, agent IDs) appear ahead of breakpoint 1.
6. Defer `messages.py` multi-part content-typing widening (tracked separately as prompt-assembly architectural debt).

---

## Wrapper Simplification and Content-Typing Debt

Consolidating Vertex auth arms in `_create_client()` was deferred to a standalone task requiring full-roster smoke verification.

### Prompt-Assembly Content-Typing Debt

`UserMessage.content` was typed `Union[str, list[str]]` (`buttermilk/_core/messages.py:56`) and `to_litellm_messages()` (`buttermilk/_core/llms.py:582`) emitted one dict per message without multi-part objects. Templates whose semantics prohibit reordering variable inputs ahead of static suffixes require widening that content typing.

---

## Scope Kept vs. Changed on PR #435

- **Keep**: Anthropic-only gating, `TestAnthropicCacheControlInCreate` test scaffold (retargeted to `cache_control_injection_points`), Gemini/OpenAI no-op tests, and follow-up live ADC verification.
- **Change**: Use `cache_control_injection_points`, restructure `score.jinja2`, and add floor-guard and prefix-invalidator checks.
- **Drop**: Per-variable message splitting (breaks Gemini caching).

---

## Revised Acceptance Criteria and Open Notes

1. Reused instructions/criteria delivered as one byte-identical leading system block across `judge` and `score`.
2. Anthropic sets breakpoint 1 via `cache_control_injection_points`.
3. Floor guard warns when the cached prefix falls below model minimum token thresholds (2048 or 4096 tokens).
4. Prefix-invalidator test forbids per-call tokens ahead of breakpoint 1.
5. Gemini/OpenAI unregressed; Llama/DeepSeek/Mistral excluded from cache-hit assertions.
6. Cost-reachability sizes verified with a real tokenizer rather than `char/4` estimates for floor-straddling criteria sets.
7. Live verification confirms `cache_read_input_tokens > 0` on Claude and `cached_tokens > 0` on Gemini.
8. Wrapper consolidation and `messages.py` content-typing widening remain tracked as separate follow-ups.

### Open Implementation Notes

- Confirm floor-straddling criteria token counts with an actual provider tokenizer.
- Pin `litellm >= 1.83` in 0.x so `cache_control_injection_points` cannot silently disappear on downgrade.
- Smoke-test `cache_control_injection_points` wire translation specifically on Vertex-Anthropic alongside direct Anthropic.
