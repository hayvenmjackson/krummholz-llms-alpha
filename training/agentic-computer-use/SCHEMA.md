# `agentic-sft-v1` schema for the agentic computer-use dataset

This dataset uses the trainer's `agentic-sft-v1` schema with one approved extension: a row with `meta.kind == "next_action"` may end on an assistant `tool_calls` turn with no following `tool` response. Full-trajectory rows (`meta.kind == "trajectory"`) follow the strict contract and end with an assistant text message.

The authoritative implementation is `training/minicpm5-1b-lora24/data_contract.py` in `krummholz-llms-alpha`.

## Top level

```json
{
  "id": "guiwm-step-438e5c7546fd6a",
  "schema_version": 1,
  "messages": [...],
  "tools": [...],
  "meta": {...}
}
```

- `id`: stable unique row id.
- `schema_version`: `1`.
- `messages`: ordered chat messages.
- `tools`: the five available tool definitions. Present when any assistant turn has `tool_calls`.
- `meta`: provenance, license, split, app, task and trajectory identifiers, outcome, slice and table-compaction fields.

## Messages

Allowed roles: `system`, `user`, `assistant`, `tool`.

| Role | Fields | Notes |
| --- | --- | --- |
| `system` | `role`, `content` | One fixed Ubuntu computer-use system prompt. |
| `user` | `role`, `content` | The task, prior actions and the current compact accessibility table. |
| `assistant` | `role`, `content`, optional `reasoning_content`, optional `tool_calls` | For next-action rows, `content` is empty and `tool_calls` carries the target action. For a final assistant turn, `content` is a short summary and there are no tool calls. `reasoning_content` comes only from the open-weight Qwen3.8-27B `action_nl`. |
| `tool` | `role`, `name`, `content` | Tool result. Only the one full trajectory and a few validation rows with history contain tool responses. |

Tool-call arguments are JSON objects (dicts), not JSON-encoded strings. A tool call has the OpenAI shape:

```json
{
  "type": "function",
  "function": {
    "name": "click_element",
    "arguments": {"element_id": "e021"}
  }
}
```

## Tools

All rows expose the same five tools:

| Tool | Arguments | Description |
| --- | --- | --- |
| `click_element` | `element_id` (string), optional `clicks` (1, 2 or 3) | Click a named element from the accessibility table. |
| `click_at` | `x` (int), `y` (int), optional `clicks` | Click screen coordinates for canvas, map, document or an area with no matching element. |
| `type_text` | `text` (string) | Type into the focused field. |
| `press_keys` | `keys` (string, e.g. `"ctrl+s"` or `"enter"`) | Press one key or a chord. |
| `scroll` | `x` (int), `y` (int), `amount` (int) | Scroll at a point. |

## Meta fields

Required or recommended fields:

- `source`, `source_url`, `license`, `license_url`
- `split` (`train` or `val`), `split_source` (`publisher` or `app_family_holdout`)
- `category` (`desktop_a11y`), `task_type` (`next_action` or `trajectory`), `kind`
- `app`, `task_id`, `trajectory_id`
- `actions` (full ordered tool-name list), `n_steps` (tool-call count)
- `provenance`, `policy_model` (`Qwen3.8-27B`), `outcome` (`success`, `partial`, `failure`), `judged_behaviour` (`reasonable`, `unreasonable`)
- `action_source`, `candidate_origin`, `training_slice`, `source_split`, `source_shard`, `source_transition_id`, `walker_version`, `collection_round`
- `table_rows_total`, `table_rows_kept`, `table_truncated`, `prefix_actions`, `prefix_complete`
- `converted_at`, `converter`, `schema_version`

## Next-action extension

A next-action row ends with an assistant message that has `tool_calls` and no following `tool` message:

```json
{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "click_element", "arguments": {"element_id": "e021"}}}], "reasoning_content": "..."}
```

The trainer allows this only when `meta.kind == "next_action"`. A full trajectory row must end with assistant text, or with a finish-style tool call as allowed by the trainer.

## Rendering and labels

- Rows are rendered with the official MiniCPM5-1B `chat_template.jinja`. Do not pass `has_tool_sep`; the template's `<tool_sep>` path is broken.
- Only assistant tokens are supervised. System, user, tool and role headers are masked.
- All assistant turns in the row are supervised, including reasoning and tool calls.
- The maximum sequence length is 4,096; rows are filtered at 4,000 tokens during conversion and are never truncated by the trainer.
- All rows carry reasoning and render `<think>`; the trainer's generation check uses no-think mode. Decide the runtime mode before the second run.

## Validation

The validator checks roles, tool-call/tool-response round trips, assistant masking, token lengths, duplicate content, train/validation leakage, coverage and light PII signals. Final result: 2,713 train rows, 536 validation rows, 0 errors, 0 warnings, 0 overlong, 0 leakage, 2,790/2,790 and 546/546 tool calls round-trip, 34/34 tool responses.

See `DATASET_CARD.md` for counts and limitations.
