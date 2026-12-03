#!/usr/bin/env python3
"""Write the refcheck prompt set (chat requests as `/v1/chat/completions` bodies) into OUT_DIR.

usage: make_prompts.py REPO_DIR OUT_DIR

The long prompts quote this repository's own source as a tool result, so the set is fixed by the commit. Each long
prompt is cut to a character count that renders to about 2K, 8K and 16K tokens (about 2.3 characters a token for
this Rust source).
"""
import json
import os
import sys

repo, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                         "end": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_shell", "description": "Run a shell command in the workspace and return stdout and stderr.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                                                         "timeout_s": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "apply_patch", "description": "Apply a unified diff to the workspace.",
        "parameters": {"type": "object", "properties": {"patch": {"type": "string"}}, "required": ["patch"]}}},
]

SYSTEM = ("You are a coding agent working in a Rust repository. Use the tools to inspect files and run commands. "
          "Make the smallest correct change and explain it briefly.")


def src(path, chars):
    with open(os.path.join(repo, path), encoding="utf-8") as f:
        return f.read()[:chars]


def write(name, req):
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(req, f, ensure_ascii=False, indent=1)


# 1. code: a plain coding question, no tools
write("code", {"messages": [{"role": "user", "content":
    "Write a Rust function `fn median(xs: &mut [f64]) -> Option<f64>` that returns the median of a slice, "
    "handling empty input and NaN values (NaNs sort last). Include unit tests.\n\n"
    "Here is the module it goes into:\n```rust\n" + src("src/sampler.rs", 2400) + "\n```"}]})

# 2. agent: tool definitions, a tool call, a tool result, a second call, its result, then the model's turn
write("agent", {"tools": TOOLS, "messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "The tokenizer test `encode_roundtrip` fails on CJK input. Find the cause and fix it."},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "run_shell", "arguments": json.dumps({"command": "cargo test --bins encode_roundtrip 2>&1 | tail -20"})}}]},
    {"role": "tool", "tool_call_id": "call_1", "content":
        "running 1 test\ntest tokenizer::tests::encode_roundtrip ... FAILED\n\nfailures:\n\n---- tokenizer::tests::"
        "encode_roundtrip stdout ----\nthread 'tokenizer::tests::encode_roundtrip' panicked at src/tokenizer.rs:412:9:\n"
        "assertion `left == right` failed\n  left: \"日本語のテキスト\"\n right: \"日本語のテキス\"\n\nfailures:\n"
        "    tokenizer::tests::encode_roundtrip\n\ntest result: FAILED. 0 passed; 1 failed"},
    {"role": "assistant", "content": "The last character is dropped. Let me read the encoder.", "tool_calls": [
        {"id": "call_2", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "src/tokenizer.rs", "start": 300, "end": 420})}}]},
    {"role": "tool", "tool_call_id": "call_2", "content": src("src/tokenizer.rs", 5200)},
]})

# 3. long context: source quoted as a tool result, then a question about it
for name, chars in (("long2k", 4700), ("long8k", 19900), ("long16k", 36900)):
    body = src("src/engine.rs", chars)
    write(name, {"tools": TOOLS, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Explain how the decode step chooses its attention kernel, and name one risk."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "src/engine.rs"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": body},
    ]})
