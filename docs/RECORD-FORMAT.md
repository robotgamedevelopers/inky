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

`adapter_id`: the LoRA adapter the turn ran under, read from the lane the scheduler admitted the turn to
(the lane's adapter id; after a preemption, the lane it ran on last). Always written on v2 rows:

- `null`: the base model (lane adapter id 0), and any row no lane took (a request rejected or cancelled
  before admission; such rows never train).
- otherwise `"<dir>@<fingerprint>"`, e.g. `"inkling-pi@0123456789abcdef"`: the basename of the adapter's
  directory (`INK_LORA`'s directory, or a weights file's parent) and the adapter's 64-bit fingerprint (scale
  and every weight; the identity the prefix and spill caches key on) as 16 lowercase hex digits. The
  fingerprint alone identifies the weights; two adapters with one name and different weights differ, and a
  renamed copy of one adapter differs only before the `@`. See `lora::record_id`.

`sampling` (absent on rejected requests, which never sampled):

| Key | Meaning |
|---|---|
| `temperature`, `top_p` | as the sampler ran them, after defaults |
| `top_k` | `0` is no top-k cut |
| `seed` | the u64 seed the turn sampled with |
| `seed_source` | `request` (the request's `seed`), `exact` (`--exact`'s hash of prompt and settings) or `fresh` (random per request) |
| `max_tokens` | the generation cap after the context clamp |

`output` (present when the turn generated anything or finished, whatever its status: a 499 cancel or a
mid-reply 500 keeps the tokens it got to, with `finish_reason` null; absent on rejections):

| Key | Meaning |
|---|---|
| `content` | the answer text, all text parts joined |
| `reasoning` | the thinking text, all thinking parts joined |
| `tool_calls` | `[{"name", "arguments"}]` in order. `arguments` is the parsed JSON object. When the model's tool body did not parse (the client got `{"_unparsed": ...}`), `arguments` is `null` and `arguments_raw` holds the raw body |
| `truncated_tool_call` | only when a length stop cut a tool body off: `{"name", "arguments": null, "arguments_raw"}`. It was never sent as a call |
| `finish_reason` | the generation's own reason (as `response.generation_finish_reason`); `null` when the turn was cancelled before it finished |
| `token_ids` | every generated token id in order, as the client received it: control tokens included (message, thinking/text/tool channel markers, end tokens, the stop token), the prompt not included. Tokens accepted from DSpark or prompt-lookup drafts are in it like any other; drafts that were rejected are not |
| `server_inserted` | `[{"start", "len", "cause"}]`: runs of `token_ids` the server put in the reply in place of what the model sampled, in order. Today one cause, `think_budget_close`: the forced thinking close (`think_cap`: the optional bridge, `<\|end_message\|>`, `<\|message_model\|>`) when a turn hits its thinking budget. `[]` when the model sampled every token. Always written; lenient readers (replay, metrics) accept a row without it, training does not (below) |

`content`, `reasoning` and `tool_calls` are the same reading of the tokens the chat reply makes
(`serve::reply::parse`); `token_ids` is the exact sequence, the one to train on. The prompt's token ids are
not recorded: re-render `request` with the same tokenizer and effort.

## Training on records

- Read strictly: a v2 row with `output`, `output.server_inserted` present (`[]` or spans), status 200, a
  non-null `output.finish_reason`, and `response.think_budget_hit` true exactly when a `think_budget_close`
  span is there. Refuse anything else rather than default it: a row that lost `server_inserted` would
  otherwise train on a forced close as the model's own. `RecordEntry::training_sample` in `src/record.rs` is
  the reference reader and returns the ids with their loss mask and the row's `adapter_id`.
- Keep base and adapter trajectories apart by `adapter_id` (`null` = base): an adapter's samples are
  on-policy for that adapter, not for the base model or another adapter.
- Train on `token_ids`, with the loss over the assistant tokens only, and mask out every `server_inserted`
  run: the model did not choose those tokens. The tokens after a forced close are the model's own again.
- A null `finish_reason` is a cancel, a timeout or an error, cut wherever it stopped: never training data.
- Sampling constraints are not insertions: the `<|content_thinking|>` ban after a cap, the tool-call JSON
  grammar and the `<|endoftext|>` mask narrow what the model could sample, but every token outside
  `server_inserted` is one it sampled.
- Rendering an output back: the assistant message `{"role": "assistant", "reasoning_content": reasoning
  (omitted when empty), "content": content, "tool_calls": [{"type": "function", "function": {"name",
  "arguments": <arguments as JSON text>}}]}` renders through inky's chat template to exactly `token_ids`
  when the model wrote the template's own shape: one thinking message, then one text message, then its tool
  calls, each tool header the call's name, compact JSON with sorted keys, canonical tokenization, then the stop
  token (`serve::reply` test `recorded_output_renders_back_through_the_chat_template_to_its_token_ids`).
  It is not exact when the model interleaved messages in another order or wrote several of one kind (they
  are joined), wrote arguments in another key order or spacing, wrote a header other than the name, split
  text into non-canonical tokens, or wrote a call that did not parse (`arguments: null`). Those are exactly
  the cases where only `token_ids` says what the model produced; the next turn's `request` holds the client's
  re-rendered copy, not these tokens.
- `sampling.temperature` and `top_p` are the request's values; the sampler runs them as `f32`.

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
   "token_ids":[200005,...],"server_inserted":[]}}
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
