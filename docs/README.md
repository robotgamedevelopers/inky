# inky

> The engine's full guide, written by its original author, Eris, for [inkling](https://github.com/Eriskii/erisinky), with the program renamed inky. Results measured on real card work are in [PERFORMANCE.md](PERFORMANCE.md), the design for many lanes is [DESIGN.md](DESIGN.md), and the work in progress is [ROADMAP.md](ROADMAP.md).

## Sprint presets

On main after v3.0.4, `inky serve`, `inky run` and `inky chat` select Flash by default. Flash uses hidden-state LoopCD at 0.3 with adaptive logit guidance and prompt lookup off. Flash uses a 196,608-token context, low effort and a ten-minute server response timeout. Pro currently uses the same context, max effort and a one-hour server response timeout. Select Pro with `--pro`. Each tier can be tuned independently. With v3.0.6, Flash disables shifted-span KV stitching. Use `inky serve --flash --kv-stitch` to enable it. Pro enables stitching by default. See the [Fast 24 results](releases/v3.0.6.md).

Place overrides after a named preset. For example, `inky serve --pro -c 131072 --effort high` changes Pro's context and effort. `inky serve --flash --prompt-lookup` enables lookup alongside hidden-state LoopCD. Add `--lookup-min3 --packed-verify-head` to select the four-token packed verification experiment. Use `--no-prompt-lookup` to disable lookup and its dependent options. On main, `--no-preset` selects the underlying fast configuration. Explicit `--exact`, `--kv4`, `--kv-disk` and `--no-mpp` configurations keep their own behavior when no tier is named.

## Target hardware and tuning

**The target is the Apple M5 Max MacBook Pro with 128 GB of memory**: inky is tuned and measured on it. The next target is an M5 Ultra Mac Studio. inky targets the M5 family specifically: its fast paths use the M5 GPU's neural accelerators (Metal 4), and the published performance numbers are measured on an M5 Max unless a table names another machine. Other Apple silicon Macs run inky on fallback kernels (CI and development use an M3 Ultra), but they are not tuned, benchmarked or supported targets.

**The weights are used as the GGUF ships them.** No quantization beyond the GGUF's own (for example, the published `Q4_K_M` weights) and no int8 activations. **inky has two modes:** `--exact`: lossless and fully deterministic. Default: fast and lossy, with no determinism guarantee (the same request can give a different answer). Without a Sprint preset, `serve`, `chat` and `run` compress keys and values to 4 bits, retrieve the most relevant full-attention blocks past 64K tokens of context, reuse shifted K/V spans on `serve`, and run prefill attention on the M5 tensor cores; passing `--exact` keeps a 16-bit K/V cache over every token and runs the lossless deterministic prefill path. The speed comes from many lanes in one step, which turns many small operations into a few wide ones, from using everything the hardware offers, and from a cache small enough to hold many long contexts at once.

**Give the GPU the memory.** macOS lets the GPU wire about 107.5 GiB of a 128 GB Mac by default. More memory is more lanes at long context, so raise the limit:

```sh
sysctl iogpu.wired_limit_mb                  # 0 = the macOS default
sudo sysctl iogpu.wired_limit_mb=118000      # about 115 GiB for the GPU, about 13 GB left for macOS
sudo sysctl iogpu.wired_limit_mb=0           # back to the default
```

The setting lasts until the next reboot. With it, Metal's recommended working set on the 128 GB MacBook Pro is 115.2 GiB. inky does this itself in inky mode (docs/DESIGN.md). Install the helper once:

```sh
sudo inky tune-memory           # starting inky now raises the limit; stopping it restores the limit it found
sudo inky tune-memory --undo    # remove it
```

The value comes from this machine's tuning (`tunings/`; `m5-max-128gb` sets 118000).

**Memory per lane.** With the 4-bit cache, a lane's K/V is about 41 MiB for the sliding-window layers plus about 8.5 KiB per token of context for the full-attention layers (8.25 KiB of keys and values and 0.27 KiB of retrieval sketch). With `--exact` it is 160 MiB plus 32 KiB per token. After the 17.5 GB of weights and a few GB of scratch, about 90 GiB is left for lanes:

| context | cache per lane (default) | cache per lane (`--exact`) | lanes in about 90 GiB (default) |
|---:|---:|---:|---:|
| 16K | 0.2 GiB | 0.7 GiB | 64 or more |
| 64K | 0.6 GiB | 2.2 GiB | 64 or more |
| 131,072 | 1.1 GiB | 4.2 GiB | 64 or more |
| 262,080 | 2.2 GiB | 8.2 GiB | about 40 |

The current GPU addressing limit is 262,080 tokens per lane. Context settings round up to a multiple of 64. Larger contexts, including 262,144 and 1 million tokens, require wider GPU cache offsets.

**Watch for swapping.** Swapping ruins every measurement and slows the whole Mac. Check `vm_stat | grep Swapouts` before and after a run; the count must not grow.

## Serving: inky as a provider

Run `inky serve` on an Apple M5 Mac and an Inkling 2 Mini GGUF. Claude Code 2.1.330 uses the Anthropic Messages API through the nova-sprint v2.0.58 worker key proxy. OpenAI clients can use Chat Completions on the same server. Both APIs share the inference lanes and prompt cache.

### Build and choose a tuning

Build the release binary from the inky checkout.

```sh
cargo build --locked --release
```

The default model file is `~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf`. Pass `-m /path/to/model.gguf` to use another location.

Inky selects a compiled-in [tuning](../tunings/) by the Mac's chip and unified memory. The shipped M5 Max 128 GB tuning sets the inky-mode wired-memory limit to 118000 MB. Other Macs use a memory-derived default that leaves the greater of 8 GiB or 10% of RAM for macOS. Size lanes and context for the host and its other workloads. Each active lane needs its own KV cache.

To enable inky mode, the Mac's owner installs the memory helper once from the checkout.

```sh
sudo ./target/release/inky tune-memory
```

The helper runs as a LaunchDaemon and raises the GPU wired-memory limit while inky is connected. It restores the prior limit after the last inky process disconnects. If the helper restarts or is reinstalled (`sudo inky tune-memory`), it restores any saved limit at startup and running processes automatically reconnect (including `inky serve` processes started before the helper came online) to raise the limit again. Inky runs under the owner's account and logs when it enters, loses, establishes, or regains its connection. Without the helper, the server uses the macOS default limit. To remove it, run `sudo ./target/release/inky tune-memory --undo`.

### Start the server

Export a nonempty bearer secret in `INKY_SERVE_KEY` for both the server and client processes, and start `inky serve`:

```sh
INKY_SERVE_KEY="$YOUR_SECRET" \
  ./target/release/inky serve --bind 127.0.0.1:8096 \
  --key-env INKY_SERVE_KEY --lanes 64 -c 65536 --queue 64
```

| Flag | Default | What it controls |
|---|---|---|
| `-m PATH` | LM Studio path above | Model GGUF |
| `--bind ADDR` | `127.0.0.1:8090` | Loopback or private-network listen address (`127.0.0.0/8`, `::1`, RFC 1918, RFC 6598, RFC 4193). |
| `--key-env NAME` (`--api-key-env NAME`) | unset | Reads a nonempty key from the named environment variable. Accepts Bearer authorization or `x-api-key`. |
| `--allow-unauthenticated-non-loopback` | off | Explicitly allows a private non-loopback listen address without a key. |
| `--lanes N` | Machine tuning (32 on M5 Pro 64 GB, 128 on M3 Ultra 512 GB, otherwise 64) | Concurrent requests, subject to the memory budget and at most the prefill chunk |
| `-c CTX` | 131072 on Macs with 32 GiB or more, otherwise 32768 | Context per lane, rounded up to a multiple of 64 tokens, with a maximum of 262,080 |
| `--queue N` | 64 | Waiting requests beyond the active lanes. A full queue returns HTTP 429 with `Retry-After: 5`. |
| `--response-timeout SECS` | 3600 | Most time one response may take, from the server reading the request to the last byte written, including time waiting in the queue. A response still unfinished at the limit is cut off. |
| `--effort E` | `low` | Default model thinking effort |
| `--loopcd OMEGA` | `0` (disabled) | Default adaptive `LoopCD-Logits` contrast weight $\omega_{\max} \in [0, 4]$; overridable per request via JSON `loopcd_omega` |
| `--isolate-cache` | off | Give every request a distinct cache namespace (disables cross-request prefix reuse and cache-timing/count inference) |
| `--hide-cached-tokens` | off | Report `0` cached prompt tokens in HTTP usage fields while keeping internal server prefix reuse |
| `--exact` | off | Lossless and fully deterministic inference (16-bit K/V cache, full attention, deterministic prefill). Omit for the default fast, lossy mode, which makes no determinism guarantee. |
| `--ikv-dir DIR` | unset | Mount pre-compiled `.ikv` K/V cartridges from `DIR` at startup. Requires `--ikv-key-env NAME`, an environment variable holding an HMAC-SHA256 key of at least 32 bytes. |
| `--thinking-budget N` | 0 (unlimited) | Hard cap on thinking tokens per reply |
| `--dspark PATH` | unset | DSpark drafter GGUF for speculative decoding; `--draft-k N` (3) sets draft tokens per verify step, 1 to 4 |
| `--no-mpp` | off | Use the Metal 3 kernels instead of the Metal 4 tensor kernels |
| `--spill-dir DIR` | unset | Optional NVMe SSD spill directory for evicted `ServeBlockCache` checkpoints (`--max-spill-bytes` caps disk usage) |
| `--record-dir DIR` | unset | Optional private (`0700`) JSONL card-turn recording directory (`--record-max-bytes` caps per-file rotation); schema v2 also records the generated output, reasoning, token ids and sampling settings ([RECORD-FORMAT.md](RECORD-FORMAT.md)) |
| `-n MAX` | 16384, or half of `-c` when `-c` is 16384 or less | Positive default reply budget for Chat Completions. Messages requires `max_tokens` in the request. |

An unkeyed server binds only to loopback by default. A private non-loopback address requires `--key-env` or `--allow-unauthenticated-non-loopback`; public routable bind addresses are refused. If you pass `--key-env`, startup requires a usable key in the named variable.

`inky serve` shares sealed 64-token K/V blocks zero-copy across lanes through Layer 3 `ServeBlockCache` (`EntryTree` + `BlockPools`), saving recurrent convolution checkpoints at periodic 2,048/4,096-token boundaries and at each prompt's last 64-token boundary, coalescing simultaneous cold turn-1 prefills via singleflight follower rebinding, and optionally spilling cold checkpoints to SSD (`--spill-dir` with SHA-256 verification on restore). Decode writes stay in private unsealed blocks and never overwrite retained prompt checkpoints. (`inky xcopy` separately verifies the standalone Layer 2 `Engine::copy_lane_prefix` primitive against cold prefill.)

Cache lookups and singleflight coalescing are scoped by `(credential, X-Inky-Namespace)`: workers sharing a fleet key reuse prefixes across cards, while requests presenting a different credential or distinct `X-Inky-Namespace` header ( up to 128 printable ASCII bytes) observe zero cross-principal hits or SSD restores. Pass `--isolate-cache` to isolate every request even under one shared key, or `--hide-cached-tokens` to report `0` in `cached_tokens` / `cache_read_input_tokens`. Both `/v1/chat/completions` and `/v1/messages` also accept an optional finite `loopcd_omega` in `[0, 4]` to override `--loopcd` per request (`0` disables LoopCD for that request).

`GET /health` is available without a key. `GET /v1/models` lists `inkling-2-mini` and `inky/inkling-2-mini`. Both report the served lane context as `context_length` and the longest reply as `max_output_tokens` (`-n`, or the context less 3 when pool sizing clamped the lane below it); each `/v1/models` entry also carries the same limits as `max_model_len`, `max_input_tokens`, `max_output_length`, `max_completion_tokens` and `limit: {context, output}`, and `/health` reports the commit the binary was built from as `build_sha` (`INKY_BUILD_SHA` at build time, else the checkout's `git rev-parse HEAD`, else `unknown`). A prompt too long for the lane is refused before any response starts, in the shape each harness compacts on: `/v1/messages` returns HTTP 400 `invalid_request_error` with `prompt is too long: N tokens > M maximum`, and `/v1/chat/completions` returns HTTP 400 with `error.code` `context_length_exceeded`, `error.type` `invalid_request_error`, `error.param` `messages` and OpenAI's `maximum context length is N tokens ... Please reduce the length of the messages` wording. On a lane of 8,192 tokens or more both keep at least 4,096 tokens (or all of a smaller `max_tokens`) for the reply: a budget that does not fit is clamped to what does, and a prompt that leaves less than that is refused rather than answered with a stub. A reply cut off by its token limit inside a tool call keeps the standard wire reason (`length` or `max_tokens`, or `tool_calls`/`tool_use` when an earlier call completed), is recorded with `finish_reason` `tool_call_dropped_at_length` (the wire reason in `generation_finish_reason`), and is counted as `tool_call_dropped_at_length` in `/health` and `tool_call_dropped_at_length_total` in `/metrics`. `POST /v1/messages` supports streaming, thinking effort mapping, and tool turns, and `POST /v1/messages/count_tokens` counts the rendered input without generating a reply. A Messages reply carries the model's thinking as `thinking` blocks (streamed as `thinking_delta` events, so a client sees a long think making progress); each carries a signature over its text, and a thinking block sent back in a history with that signature and its text unchanged is rendered into the prompt where it stood (as Chat Completions renders `reasoning_content`), so the next turn's prompt matches the K/V kept from the reply to its last token; an unsigned, edited or redacted thinking block is ignored. OpenAI-compatible clients can use `POST /v1/chat/completions` with `http://127.0.0.1:8096/v1` as their base URL, `stream_options.include_usage: true`, model `inkling-2-mini` or `inky/inkling-2-mini`, and the server key. On a cache hit, Messages reports reused prompt tokens in `cache_read_input_tokens` and Chat Completions reports them in `usage.prompt_tokens_details.cached_tokens`.

Both generation endpoints support automatic tool selection. Omit `tool_choice` or use `"auto"` for Chat Completions and `{"type":"auto"}` for Messages. When `tools` are supplied on a request, generated tool-call JSON bodies (`<|content_invoke_tool_json|>` through `<|end_message|>`) are constrained token-by-token by a byte-level RFC 8259 pushdown grammar (including declared parameter `required` keys and basic `properties` types) while ordinary text and thinking are sampled as the request's `temperature`, `top_k` and `top_p` ask. Requests that disable or force tools, disable parallel tool use, or supply custom stop strings (`stop` or `stop_sequences`) receive HTTP 400 before generation starts.

**Seeds and diverse attempts.** Both generation endpoints accept an optional 64-bit integer `seed`. In the default mode a request without `seed` samples with a fresh random seed, so sending the same request N times at a `temperature` above 0 gives N independent attempts to review and choose from (best-of-N). A request with `seed` is sampled from that seed, so sending N copies with distinct seeds (for example 1 to N) also gives N diverse attempts, and resending one seed asks for that attempt again; only `--exact` promises the same bits back. With `--exact`, a request without `seed` derives its seed from the rendered prompt and sampling settings, so an identical request always returns an identical answer; for N diverse attempts in `--exact`, give each attempt its own `seed`. `GET /health` reports the server's mode as `"mode": "exact"` or `"mode": "default"`. The CLI behaves the same way: `inky run` and `inky chat` pick a fresh seed unless `--seed` is given, and with `--exact` they derive it from the command's inputs (prompt, system prompt, effort and sampling settings), so the same command gives the same output.

Each completed request logs its queue wait (`queue_ms`), prefill time (`prefill_ms`), decode time (`decode_ms`), and occupied lanes at admission (`lanes_busy_start`), records them in `--record-dir` JSONL entries, and exposes them on non-streaming responses via `X-Inky-Queue-Ms`, `X-Inky-Prefill-Ms`, and `X-Inky-Decode-Ms`. Once a minute, including idle periods, the server logs a time-weighted utilization summary (`lanes_busy_avg`, `input_tok_s`, `output_tok_s`, `queue_depth`).

A recording directory keeps active `cards-YYYYMMDD.jsonl` files and their numbered rotated segments (`.jsonl.1`, `.jsonl.2`, and so on) without deleting older segments. Directory replay reads every segment. Requests with an `X-Inky-Card-Id` retain that identifier across turns. In default fast mode, a chat or messages request that sends `X-Inky-Card-Id` (the conversation id, on every turn, at most 128 bytes) with non-empty `tools` also resumes its own approximate saved work, within its auth namespace; auxiliary `X-Inky-Card-Id` requests without tools use exact starts only (recorded as `hit_side_call` or `miss_side_call`) without displacing the card's prior turn or lease, and requests without `X-Inky-Card-Id` or with a longer id use exact starts only. The card id separates honest clients sharing a key and namespace; it is not a security boundary between them. Anonymous requests receive a fresh single-turn ID, including after a recorder restart. The `--record-max-bytes` cap includes the terminating newline. An oversized row is dropped before rotation and increments `record_dropped` in `/health`.

New recordings include `response.delivery_status`, `response.headers_sent`, `response.request_id`, and optional `response.client_request_id` and `response.error_reason`. A `delivery_status` of `written` means the server finished writing and flushing the response, and `failed` marks a disconnect, write failure, or mid-stream error after `200 OK` SSE headers were sent. `response.headers_sent` is `true` if and only if the HTTP response status and headers were written and flushed to the socket before completion or cancellation, and `false` otherwise. `response.request_id` records the monotonic server ordinal echoed in `X-Inky-Request-Id` and `"inky_request_id"`. When a request sends a valid `X-Client-Request-Id` (`1..=128` printable ASCII bytes after trimming outer spaces), `response.client_request_id` records it; absent or invalid values are omitted. `response.error_reason` records the diagnostic message on rejected (`400`, `413`, `429`, `503`), `500`, and `response_timeout` rows, and is omitted on plain `499` client-close cancellations. When the handler receives the completed generation, it also records `response.generation_finish_reason`, even if the final response write fails. The existing `status_code` and `finish_reason` continue to describe the overall request. Older recordings omit the new fields and their delivery outcome is unknown.

The server accepts at most `--lanes` plus `--queue` generation jobs at a time, up to the 512-connection limit. Each job holds its slot from before rendering until the scheduler finishes or discards it. Generation allows up to `max(effective_lanes, 4)` concurrent prompt processors, where `effective_lanes` is the memory-clamped lane count (`max_admitted_lanes` in `/health`; for example, 64 concurrent prompt processors on a 64-lane server, or 4 on a 1–4 lane server). Token counting (`/v1/messages/count_tokens`) uses one dedicated `count_preprocess` slot independent of generation admission and rendering. When a generation or count processor is unavailable, the server returns HTTP 429 with `Retry-After: 5`. Wait at least that many seconds before retrying.

Generation prompt rendering stops early once the applicable token limit is exceeded. A prompt token count reported for an early rejection is a lower bound. To get the exact rendered count for a Messages request, use `count_tokens`, which can count past the lane context up to 262,144 rendered tokens. The count route accepts up to 1 MiB of JSON. A full output buffer pauses its own lane, and a socket write that stalls for five seconds closes the connection and cancels any remaining generation. The server allows 128 simultaneous connections per peer IP, including clients behind a shared proxy address. A connection has 10 seconds to send its headers and 60 seconds from acceptance to complete the request upload.

Each completed request logs its queue wait (`queue_ms`), the time spent readying its lane after admission (`prep_ms`: prefix match/restore, reset, kept state, and prompt upload) and the number of occupied lanes at admission, including its own (`lanes_busy_start`). Prefill and generation times sum the wall time of the engine batches that served the lane. Each participating lane receives the full batch duration. Prefill tokens/s counts newly evaluated prompt tokens. Generation tokens/s counts steps after the first output token. With LoopCD enabled, the final prompt token runs through guided decode and counts toward prefill time. Its KV stays private to the current request. A one-token response has zero generation time and rate.

Once a minute, including idle periods, the summary reports the time-weighted mean occupied lanes, newly prefilled and sampled output tokens per second over the whole interval, and the number of requests currently waiting for a lane. Use these interval-wide rates to distinguish slow inference from idle time between tool turns.

### Route Claude Code or OpenAI-compatible workers

Point Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:8096`, `ANTHROPIC_API_KEY="$INKY_SERVE_KEY"`, model `inkling-2-mini`) or an OpenAI-compatible client/proxy (`http://127.0.0.1:8096/v1`, Bearer `$INKY_SERVE_KEY`, model `inkling-2-mini` or `inky/inkling-2-mini`) at the server origin, sizing client concurrency to match `--lanes`:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8096 \
ANTHROPIC_API_KEY="$INKY_SERVE_KEY" \
  claude -p --model inkling-2-mini "Run the test suite and summarize any failures."
```

### Troubleshoot

- **Connection refused.** Run `curl --fail http://127.0.0.1:8096/health` on the host. Inky loads the model before listening. Check its startup log for the model path and bind address.
- **HTTP 404 on Messages.** Check the inky revision for Messages support and verify the client route points to the server origin (`Claude Code` appends `/v1/messages`).
- **HTTP 401 from inky or HTTP 503 with “missing API key” from a proxy.** Check that both server and client carry the same secret value in the variable named by `--key-env`.
- **HTTP 400 for context.** The rendered prompt, requested output budget, and two reserved tokens must fit the lane's context. Shorten the prompt or output budget, or raise `-c` if the Mac has room.
- **Worker probe times out.** The v2.0.58 worker holds the row if its Claude Code startup probe exceeds the launch timeout. Inspect the worker's probe log. On a shared M5 Pro, the probe reached Inky and generated a tool call before hitting the 20-second limit. A healthy server can still have a held worker.
- **HTTP 429 or memory pressure.** For sustained 429s, lower the worker load or add lanes if memory permits. For memory pressure, reduce lanes or context and check the inky-mode line in the startup log.

A from-scratch inference engine for **Thinking Machines' Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active MoE)
on Apple M5 Macs: Rust host + hand-fused Metal kernels, reading the LM Studio GGUF directly (zero-copy mmap).

## Results

Correct cards per hour on real coding cards: see [PERFORMANCE.md](PERFORMANCE.md).

**Correctness.** Logits are checked against llama.cpp (`tools/ref_logits.cpp` dumps the reference; `tests/ci.sh` enforces exact argmax agreement and worst KL <= 0.01 via `inky check`):
58/58 argmax agreement on the short prompt's decode path, 24/24 across the checked positions after a batched
2380-token prefill on the long prompt (identical results whether the prompt is one chunk or several; the long prompt's token-by-token decode path is not gated position-by-position, see [DESIGN.md](DESIGN.md)), and 58/58 on the short prompt's `encode_decode` decode-step path. The tokenizer matches `llama-tokenize` token-for-token on 74K tokens of code/markdown.

## Usage

```sh
cargo build --release
./target/release/inky chat                       # interactive, multi-turn (KV cache reused across turns)
./target/release/inky run -p "Explain RoPE in one paragraph" --effort low
./target/release/inky run -f prompt.txt --greedy  # greedy = fully GPU-pipelined, fastest
./target/release/inky bench -f prompt.txt -n 256  # prefill + decode throughput
```
Options: `--exact` (lossless and fully deterministic; omit for the default fast, lossy mode, which makes no determinism guarantee),
`--effort low|medium|high|max` (0, 0.33, 0.66, 0.99 respectively), `--temp/--top-p/--top-k/--seed`, `--system`, `-c CTX`,
`--hide-thinking`, `--raw`, `--loopcd OMEGA` (0 to 4, starting with the first output token),
`-m model.gguf` (default: LM Studio's Inkling-2-Mini Q4_K_M). Requires macOS with Metal 4
(M5 neural accelerators are used for prefill GEMMs and prefill attention).

## The model (what had to be implemented)

Inkling 2 Mini is not a standard transformer. Per token: 24 physical layers, of which the middle 12 run **3 times**
(48 layer executions, 48 KV/conv cache slots), and every layer has:
- **block attention residuals**: layer inputs are a learned softmax mix (over the RMS-normalized outputs of earlier blocks);
- **no RoPE**: a learned relative-position bias `r·B[d]` (16-dim query-dependent projection, clip-normalized), plus
  per-head **attention sinks** projected from the input, QK norm *clipping*, log-scaled temperature for long contexts;
- **causal short convolutions** (width 4) on K, V (input-dependent taps on full-attention layers) and on both residual
  branch outputs, with recurrent state;
- sigmoid **output gate** on attention, sliding window (1024) on 5 of every 6 layers;
- 128-expert top-8 **MoE** with sigmoid routing + selection bias and the **SiTU** activation
  (`β·tanh(g/β)·σ(g) · λ·tanh(u/λ)`);
- in loop passes 2 and 3, **low-rank loop controllers** gate the inputs with "messages" mixed from the previous pass.

## How it is fast

Decode is memory-bound: ~3.2 GB of weights per token (top-8 experts x 48 layer executions + a 380 MB lm_head), so the
floor at the measured ~290 GB/s is ~11 ms/token.

- **Everything stays on the GPU.** One command buffer per token (~530 dependent dispatches), no CPU round trips: routing/top-k,
  attention split-combine, norms and argmax run on the GPU; greedy decoding chains tokens GPU-to-GPU with two steps in
  flight (exact: the in-flight step always consumes a real token, so stopping never corrupts the recurrent state).
- **Fusion where the model's op soup lived.** llama.cpp builds thousands of tiny graph nodes per token for the mixes,
  clips, convolutions and controllers. Here: one depth-mix kernel (all states, all queries, optional norm, normalized
  copies for the controllers), one segmented matvec for q/gate/k/v/rel/sink/conv-taps, one attention kernel that also does
  the K/V convolution + state update + clipping + norms + relative bias + sinks, matvec epilogues that apply the post
  convolutions and residuals, MoE kernels with the activation and weighted expert sum fused in.
- **Bandwidth-tuned quantized matvecs** (Q4_K/Q6_K/Q8_0/Q5_0/bf16): x read straight from cache (no threadgroup staging,
  no barriers), tuned rows-per-simdgroup: ~285 GB/s in isolation (98% of measured peak). Dense f32 router/controller
  matrices are stored as bf16 — bit-exact, since they are bf16-representable — halving their traffic.
- **Barrier-free decode attention**: each simdgroup runs its own online softmax over 8-key blocks (4 lanes per key,
  shuffle reductions), merged once per threadgroup; adaptive split-K across threadgroups.
- **GPU page pre-wiring**: a one-time GPU pass over the mmapped weights at load. Without it, the first use of every
  rarely-used expert page takes a GPU page fault mid-generation (measured: MoE kernel 122-206 GB/s cold vs 283 warm).
- **Memory sized by need.** Metal commits a buffer in full the first time it is used (and that first use costs ~20 ms per GiB),
  so every byte of capacity is real memory. Besides the mmapped weights the engine now holds:
  - *the K/V cache* (fp16, not quantized), sized to the context. The 40 sliding-window layer executions keep exactly their
    window: a ring of 1024 keys each (160 MiB once the context reaches 1024 tokens; the ring is linear until then, so it grows
    like everything else). A prefill batch attends through a scratch copy [window history | batch keys] and leaves the last
    window in the ring. The 8 full-attention executions keep every key: 32 KiB per token. Both buffers grow in small steps
    (at most 6% headroom, in steps of 64 positions): 24 MiB for a short chat (it was 36 with a 64-position minimum headroom), 240 MiB at 2.4K tokens, ~300 MiB at 4K, ~430 MiB at 8K, 672 MiB at 16K. It was
    a fixed 832 MiB. Growing in the middle of a pipelined generation is exact (the GPU is drained first).
  - *the prefill arena* (activations of a batch, ~0.4 MiB per token) only while a prefill runs; it is released when generation
    starts. It used to be 2.8 GiB allocated at load. One-shot runs allocate and map it while they still know nothing but the
    prompt length (`Engine::prepare`), so the first-use cost stays out of the prefill; in a chat, a large paste pays it (~2%).
  Process footprint beyond the weights: ~0.38 GB for a short chat (was 3.6 GB), 1.6 GB at the peak of a 2.4K-token prefill.
- **Prefill on the M5 neural accelerators** (MetalPerformancePrimitives `matmul2d`, the whole prompt as one batch up to 4096
  tokens). What sped it up, roughly in order of size:
  - *One tile shape for every GEMM, one tensor op per simdgroup.* A threadgroup stages a 64-row x 32-k weight tile per k-step
    (dequantized to fp16, double-buffered) and each of its simdgroups runs its own `matmul2d` on its own 16 tokens, activations
    streamed as fp16 from device memory, accumulators in registers: ~30 TFLOPs of the ~33 the hardware does with no dequant at
    all. Simdgroups whose tokens do not exist skip the matmul, so the ragged per-expert token counts of the MoE cost
    16-token granularity instead of whole padded tiles (routing on the GPU: counting sort + tile lists + indirect dispatch).
  - *Dispatch order is a cache policy.* Metal sweeps the grid's y axis fastest. Tiles that share activations must be
    neighbours in y, or every threadgroup re-reads its input from DRAM: with the axes the wrong way round, a GEMM whose
    activations outgrow the cache drops from 28 to 16 TFLOPs (bound by memory bandwidth, not by the tensor units), which is
    what had made batches larger than 1024 tokens slower instead of faster.
  - *Whole-prompt batches.* The MoE is the bulk of the work and its efficiency is tokens-per-expert: 2394 tokens give each
    expert ~150 instead of ~64 at the old 1024-token chunks.
  - *Short-latency weight staging.* Every simdgroup of a tile waits for the staging of the next weight tile, so what matters
    is its dependency chain, not its op count: the Q4_K block header is kept in registers and a k-step is one 16-byte load.
  - *Tensor results belong in registers.* A `matmul2d` that writes to threadgroup memory is ~2x slower than the same op into
    register accumulators followed by a store; attention went from 88 to 53 ms per 1024 tokens with that alone. The
    relative-position bias is one more small tensor op (R.B^T for all distances a tile can see) and a skewed lookup.
  - *Epilogues in registers.* The accumulator layout is fixed (verified at load), so SiTU x routing weight, the half
    conversions, the attention gate and the loop controllers' gain/forget apply all happen on the accumulators before
    anything is written; the mix and controller kernels emit their fp16 outputs directly (no conversion passes).
  - *The last layer only matters for the last tokens.* Nothing downstream reads it except the final logits and 3 rows of
    conv state, so its queries, attention, output projection and FFN run for 8 tokens instead of all (K/V still for all).
  Probabilities are carried in fp16 pre-scaled by e^8 — without that, small probabilities underflow fp16 and the first-token
  KL vs llama.cpp was 0.04; with it, 0.0001.

### Things tried that did not help (kept out of the hot path)
- **Megakernel-style fusion** (inspired by [mvm](https://github.com/Bobliuuu/mvm)): "last threadgroup finishes the job"
  (atomic completion counter + device-scope fences; verified coherent on M5 over 20K dispatches) to fold the attention
  combine, router top-k and controller norms into their producers. Correct, but no measurable gain: on Metal,
  dependent dispatches in one concurrent encoder cost ~1.5 us; the remaining small-kernel time is genuine serial
  latency, which fusion cannot remove. (mvm's own README reports the same for decode: 0.97x vs CUDA graphs.)
- **Cross-phase weight prefetch into the system-level cache** (it is ~24-32 MB and serves 330-370 GB/s when warm):
  concurrent "touch" kernels steal bandwidth and the barriers wait for them; every variant was slower.
- **Aligned repack of the Q8_0/Q5_0 expert down-projections** (lossless, on the GPU at load): ~1.5% slower — the
  odd-sized blocks were never the bottleneck.

## Where the limits are (measured)

- **Decode floor.** ~3.2 GB of weights must be read per token; the M5 Pro reads ~290 GB/s, so exact single-stream
  decode cannot go below ~11 ms/token (~90 tok/s). We are at ~15.9 ms: ~12.5 ms of weight streaming plus ~3 ms of
  inherently serial small-kernel latency (depth mixes, controllers, attention at short context).
- **Speculative decoding** is the only way past that floor, and this MoE makes it expensive: routing is strongly
  correlated between neighbouring tokens (a 4-token verification pass touches 19.5 experts/layer vs 29 if random), but a
  4-token pass still costs ~1.85x a single step in bytes. Free prompt-lookup drafts accept too rarely on this model's
  reasoning text (simulated best case 1.02-1.12x); even perfect drafts cap at ~2.2x. A trained draft model (EAGLE-style)
  would be needed — not done here.
- **Prefill.** The GEMMs are 8.9 TFLOP per 1024 tokens (20.8 TFLOP for the 2394-token prompt). The tensor units do
  ~30 TFLOPs of fp16 with no weight staging at all and one op call per tile (`inky kpeak`), 33 with the weights in
  threadgroup memory: so the GEMMs alone cannot take less than ~270 ms per 1024 tokens (~3800 tok/s with everything else
  free). The engine takes ~455 ms: dense GEMM tiles at 29-30 TFLOPs (at the ceiling), the ragged MoE at 24-26 (one weight
  staging per expert tile, partially filled last tile), attention ~37 ms, and ~70 ms of memory-bound glue (depth mixes,
  gathers, expert sum, convolutions). There is no faster exact mode: `relaxed_precision` changes neither speed nor
  results, fp16 accumulators are slower and 0.1% off (`inky kmode`).
  Things that measured well in isolation and lost in the kernel:
  - *the tensor units reading the quantized weights directly* (fp16 x packed 4-bit / int8 straight from the GGUF: 32 TFLOPs
    at any tile size, exact). Q4_K scales change every 32 weights per row, so every k-step needs its partial products pulled
    out of the accumulators and rescaled; that extraction costs more than dequantizing (23 vs 30 TFLOPs);
  - int8 x int8 (57-61 TOPS raw): needs quantized activations (inexact) and the same per-block rescale;
  - wider tiles (256+ tokens per staging), larger k-steps, static extents, spreading the dequantization over more
    threads, pre-touching weight rows, reading MoE inputs through the routing permutation instead of a gathered copy.
- **K/V cache.** The payload cannot shrink without changing its numbers: the cached fp16 keys and values carry 13.7 bits of
  entropy per 16-bit value (mantissas are uniform noise, there are no zeros; xz saves 10%; `inky kvdump` writes the payload
  out). The floor for this model is min(context, 1024) x 160 KiB + context x 32 KiB, and the cache is now within 6% of it.
  A buffer cannot be left partly unbacked either: Metal makes a no-copy buffer over untouched anonymous memory resident
  in full the first time the GPU uses it (`inky lazytest`: 1 GiB resident after a one-word write), and the process
  footprint does not count those pages, so footprint numbers for such a buffer would look smaller than the memory used.
  Nothing exact gets near half of that: split into bytes, the low byte of every cached value (8 mantissa bits, exactly half
  the cache) does not compress at all (xz: 100.0%), nor do the 2 mantissa bits above it, so 10 of every 16 bits are
  irreducible and any exact store is above 62.5%; sign and exponent bring the practical floor to 85%. Every key dimension is
  read by a query head (`inky qclip`: no zero query scales), so no dimension can be left out. Also measured and ruled out: the three loop passes' K/V differ by 50-106% (no sharing);
  K and V are full rank (a rank-64 subspace loses 5-20% of the energy); the full-attention layers really use their history
  (bounding it to the last 2048 / 1024 / 512 keys leaves 22 / 18 / 17 of 25 next-token choices intact); attention there is
  diffuse (`inky kvscreen`: 69% of all keys score within 12 logits of the best one, 96% within 17), so no exact scheme can
  skip keys either.
- **Dropping keys instead of bits (measured, not in the engine yet).** `inky kvprune -f prompt.txt` prefills a prompt,
  decodes with the whole cache, then decodes the same tokens again with only a share of the full-attention layers' far keys
  (older than one window; they carry no position information, so they are an unordered set): the ones that received the
  most attention from a sample of the prompt's own queries. At 14.5K tokens, keeping half of them takes the cache from 614 to
  404 MiB with KL 0.003 mean / 0.016 worst and 64/64 next-token choices unchanged; a quarter takes it to 298 MiB (KL 0.009 /
  0.071, 63/64). On a 16.2K-token source file half costs 3-4 of 64 next-token choices (KL 0.002 / 0.03). Decode gets 3-8%
  faster (fewer keys). Random eviction is 10x worse, scores from distant queries matter most, and nothing is saved below
  ~1K tokens, where every key is inside the window.
- **`--kv-disk` halves the cache's memory without touching a number, and pays for it in generation speed.** Since the
  values cannot be made smaller, half of them are moved out of memory: while generating, each of the 48 cache slots keeps
  only its newest keys in a ring, and every older key a layer still attends to lives in an exclusively created, locked,
  unlinked temporary file (4 KiB per position and slot, mode `0600`, uncached I/O) and is read back for every token into a
  small staging buffer, two halves in turn so the GPU works on one while the next reads land in the other (`--kv-disk` keeps
  the exact fp16 cache and is refused with `--kv8`). Memory = hot rings + staging <= half of the in-memory cache above the
  one-split ring floor (process footprint while generating at 15K tokens: 952 -> 622 MB). Because each hot ring holds at
  least one attention split plus pipelining headroom and the file runs one split ahead of the ring, a split boundary always
  lies where both have the keys, so every partial sum covers the same keys in the same order: logits are bit-identical
  (`inky check` prints a hash of all logit bits, gated against in-memory decode in `tests/golden.sh` and `tests/ci.sh`), and
  greedy, sampled and multi-turn outputs are byte-identical to the in-memory engine. (`INK_TIER_HOT=n` is a test-only
  override that forces sub-split rings where sums group differently and warns on stderr.) The cost is the SSD: half the cache
  is read per token at 7-9 GiB/s.

  | context | in memory | `--kv-disk` memory | decode in memory | decode `--kv-disk` |
  |---|---|---|---|---|
  | 2.5K tokens | 246 MiB | 118 MiB | 58.7 tok/s | 36.3 tok/s |
  | 5.5K tokens | 336 MiB | 164 MiB | 57.4 tok/s | 30.8 tok/s |
  | 15K tokens | 642 MiB | 314 MiB | 53.2 tok/s | 17.8 tok/s |

  Not covered: a prefill brings the whole cache back into memory for its duration (it sits next to the 1-1.6 GB prefill
  scratch then) and prefill speed is unchanged; every generated token writes its 192 KiB of K/V to the SSD once.
- **`--kv8`, the half-size cache, is a quantized cache.** It stores one signed byte per value and a per-vector scale that takes
  no space (its 8 bits ride in the lowest bits of the vector's first 8 bytes), so it is exactly half at every context length
  (120 instead of 240 MiB at 2.4K tokens, 336 instead of 672 MiB at 16K) at unchanged speed (the tensor units take int8
  operands natively). It is off by default because it is not the model's numbers any more. Against the llama.cpp reference
  logits: KL 0.0013 mean / 0.012 worst after a short prompt (fp16: 0.00001 / 0.00014), 0.0030 / 0.023 after a 2.4K-token
  prompt (fp16: 0.0008 / 0.0069); all 66 checked next-token choices agree; a greedy generation departs from the fp16 one
  after about 20 tokens and stays coherent. This model reacts to cache precision more than the usual 8-bit-cache experience
  suggests: the same check run token by token flips one prediction inside the prompt (KL 2.9), and in simulation
  (`INK_KVQ=kbits,vbits inky check`, which rounds the fp16 cache in place) even 12 bits per value flip two of 61.
- Multi-sequence batching would roughly double aggregate decode throughput at ~16 concurrent streams (not implemented:
  this engine targets single-stream latency).

## Layout

```
src/main.rs           CLI (chat / run / bench / check + dev tools: prof, prof_pf, kbench, kmoe, bw, debug)
src/session.rs        context management, chunked prefill, pipelined greedy decode, sampling, output rendering
src/engine.rs         weight binding, GPU memory layout, per-token decode schedule and batched prefill schedule
src/kernels.metal     decode kernels
src/prefill.metal     batched / tensor-core prefill kernels
src/bench_kernels.metal  matvec variants for micro-benchmarks
src/tokenizer.rs      byte-level BPE + hand-written GPT-4o pre-tokenizer
src/gguf.rs           zero-copy GGUF reader
tools/ref_logits.cpp  llama.cpp reference-logit dumper (validation oracle)
```

## Releasing

A pushed tag vX.Y.Z releases inky (`.github/workflows/release.yml`). The workflow checks that the tag, less its v, equals the Cargo.toml version and that `docs/releases/<tag>.md` exists, then builds `inky_<tag>_darwin_arm64` on a GitHub-hosted Apple silicon runner, packs `tunings/` as `inky_<tag>_tunings.tar.gz`, writes `SHA256SUMS` and creates the release as a normal release marked Latest with that file as its notes. It then runs `cargo publish` for the crate `inky-engine` (installed with `cargo install inky-engine`; the binary is `inky`) once the `CRATES_IO_TOKEN` Actions secret exists, and skips that step with a log line until it does.

1. Bump `version` in Cargo.toml.
2. Add `docs/releases/<tag>.md`: what ships, what you get, how to start.
3. Merge to main.
4. Push the tag from main: `git tag vX.Y.Z && git push origin vX.Y.Z`.
5. Nothing more: the release is published as Latest directly, not as a prerelease.

## License

Copyright (C) 2026 Eris

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](../LICENSE) for the full text.

The license covers this engine's source code only. The Inkling 2 Mini weights are not part of this repository and
remain under their own terms.
