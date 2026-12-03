# Card record format (`--record-dir`)

`inky serve --record-dir DIR` writes one JSON object per request to `DIR/cards-YYYYMMDD.jsonl` (UTC date,
numbered segments `.jsonl.1`, `.2`, ... past `--record-max-bytes`). Files are mode `0600` in a `0700`
directory. Auth headers and auth-style request keys are never written. Records stay on the machine that
served the request; nothing uploads them. They hold prompts, tool results and, from schema v2, the model's
reasoning: treat them as sensitive (see [FLEET-SPRINT.md](FLEET-SPRINT.md)).

The writer is `src/record.rs`. It serializes on the request thread after the reply has gone out and writes
from its own thread through a bounded queue; a full queue drops the row and counts it, it never blocks a
request or the scheduler.

## Versions

| `schema_version` | Written by | Adds |
|---|---|---|
| 1 | inky before record v2 | request and response metrics |
| 2 | inky now | `output`, `sampling`, `adapter_id` |

Readers take both. A v1 row has none of the v2 keys; every v2 key is optional on read, so a reader keys
on the field, not the version. Old inky binaries also read v2 rows (they ignore the new keys), so a record
directory that spans an upgrade repairs and replays cleanly either way.

## Fields (v1 and v2)

| Key | Meaning |
|---|---|
| `schema_version` | 1 or 2 |
| `recorded_at_ms` | Unix ms when the row was written |
| `card_id`, `turn_index` | `X-Inky-Card-Id` (sanitized) and its per-card turn ordinal; anonymous requests get `card-<nonce>-<n>`, turn 0 |
| `endpoint` | `/v1/chat/completions` or `/v1/messages` |
| `request` | the request body as sent (messages, tools, `reasoning_effort`, ...) minus auth-style keys |
| `response` | metrics: tokens, phase timings, `finish_reason`, `status_code`, `generation_finish_reason`, `delivery_status`, reuse, thinking counts, tool-call counters. See `ResponseMetrics` in `src/record.rs` |

## v2 fields

`adapter_id`: the LoRA adapter the turn ran under. Always written on v2 rows; `null` is the base model
(the only value today).

`sampling` (absent on rejected requests, which never sampled):

| Key | Meaning |
|---|---|
| `temperature`, `top_p` | as the sampler ran them, after defaults |
| `top_k` | `0` is no top-k cut |
| `seed` | the u64 seed the turn sampled with |
| `seed_source` | `request` (the request's `seed`), `exact` (`--exact`'s hash of prompt and settings) or `fresh` (random per request) |
| `max_tokens` | the generation cap after the context clamp |

`output` (present when the turn generated: status 200, or 499 with tokens already generated; absent on
rejections):

| Key | Meaning |
|---|---|
| `content` | the answer text, all text parts joined |
| `reasoning` | the thinking text, all thinking parts joined |
| `tool_calls` | `[{"name", "arguments"}]` in order. `arguments` is the parsed JSON object. When the model's tool body did not parse (the client got `{"_unparsed": ...}`), `arguments` is `null` and `arguments_raw` holds the raw body |
| `truncated_tool_call` | only when a length stop cut a tool body off: `{"name", "arguments": null, "arguments_raw"}`. It was never sent as a call |
| `finish_reason` | the generation's own reason (as `response.generation_finish_reason`); `null` when the turn was cancelled before it finished |
| `token_ids` | every generated token id in order, control tokens included (thinking/text/tool channel markers, end tokens), the prompt not included. Forced think-budget close tokens are in the stream; `response.think_budget_hit` marks such turns |

`content`, `reasoning` and `tool_calls` are the same reading of the tokens the chat reply makes
(`serve::reply::parse`); `token_ids` is the exact sequence, the one to train on. The prompt's token ids are
not recorded: re-render `request` with the same tokenizer and effort.

Example (wrapped):

```json
{"schema_version":2,"recorded_at_ms":1795543200123,"card_id":"sb-42","turn_index":3,
 "endpoint":"/v1/chat/completions","request":{"messages":[...],"tools":[...],"reasoning_effort":"low"},
 "response":{"prompt_tokens":9120,"completion_tokens":412,"finish_reason":"tool_calls","status_code":200,...},
 "adapter_id":null,
 "sampling":{"temperature":0.7,"top_p":0.95,"top_k":64,"seed":1234,"seed_source":"fresh","max_tokens":8192},
 "output":{"content":"","reasoning":"The failing assert is on line 3...","finish_reason":"tool_calls",
   "tool_calls":[{"name":"read_file","arguments":{"path":"src/lib.rs"}},
                 {"name":"run_test","arguments":null,"arguments_raw":"{\"name\":\"run_test\",\"args\":"}],
   "token_ids":[200005,...]}}
```

## Cost and size

Building `output` reads the turn's tokens once more (the same walk the reply makes) and only when
`--record-dir` is on. Measured on a CPU-only probe (`--profile ci`, byte tokenizer, a 48 KB request body):
v1 row serialization 32 µs; v2 adds about 25 µs at 300 generated tokens, 125 µs at 2,000 and 440 µs at
8,000, on the request thread after the reply has been sent. A turn that generates 8,000 tokens decodes for
minutes, so the cost is below measurement on serving.

A v2 row grows by about 11 bytes per generated token: 6.5 for the id in `token_ids` (ids up to 6 digits)
and about 4 for its text in `content`/`reasoning`. A turn of 300 generated tokens adds about 3.5 KB, 2,000
tokens about 22 KB, 8,000 tokens about 85 KB. A card of 20 turns at 500 generated tokens adds about 110 KB.
That is small next to v1's `request`, which repeats the whole history every turn (20 turns at a 10K-token
average prompt is about 0.8 MB per card).

Rows are written as plain JSONL; the writer does not compress, so torn-tail repair, rotation and every
reader stay as they are. Closed segments compress well: `zstd -19 --long=27` takes
`tests/replay/recorded_cards.jsonl` (multi-turn, repeated history) from 46 KB to 3 KB. Compress segments
after a run if disk matters; nothing in inky reads `.zst` files.
