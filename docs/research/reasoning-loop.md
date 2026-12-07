# Reasoning loop experiment

`inky serve --reasoning-loop observe` records the first sustained exact repetition in a generated thinking message. `--reasoning-loop close` enables the same detector and can end the thinking message early. The default is `off`, including with the Flash and Pro presets.

A match requires at least 256 consecutive tokens following one exact period of 1 to 512 tokens, with at least four copies of the period. Each thinking message starts a fresh history. Prompt tokens, tool calls and answers are outside the detector. The enabled detector uses about 3 KiB per lane and compares at most 512 earlier token IDs per reasoning token until the first alarm.

Close mode keeps the token that completed the repetition. If the next model token continues the same reasoning span, the server substitutes its configured thinking-close sequence, then resumes generation. Natural channel transitions pass through. The usual thinking cap takes precedence. The server skips intervention when the remaining output or context budget cannot hold the close and at least one further token. The original deadline still applies. The detector acts at most once per generation.

The live metrics `reasoning_loop_alarms_total` and `reasoning_loop_closes_total` count detections and actual interventions separately. The optional per-request record fields `response.reasoning_loop_alarm_at` and `response.reasoning_loop_close_at` use one-based positions in the entire generated output. `response.reasoning_loop_period` counts tokens. An inserted sequence has the cause `reasoning_loop_close` in `output.server_inserted` and is masked when reading the record for training.

For Fast 24, pair off, observe and close with the same build, card order, seeds and solver deadline. Measure successful cards/hour and retain the native grade for every attempt. Inspect calls with alarms for lost solves, newly recovered solves and time saved. If neither enabled arm detects a loop, those runs measure the cost of observing, and give no recovery-rate estimate. A second seed or a wider panel can provide independent evidence.

An alternate-seed retry needs a turn boundary where the runner can guarantee that already delivered output and executed tools will never be replayed. It also needs a nonzero sampling temperature to change a greedy trajectory. This experiment leaves retry to a separate arm.
