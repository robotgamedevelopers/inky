#!/usr/bin/env python3
"""Compare opt-in Inky v2.0.4 JSONL records from one recorder process, offline.

    python3 tools/record_prefix.py --serial-card-ids ids.txt < recording.jsonl

ids.txt contains one confirmed X-Inky-Card-Id per line. Each must identify one
serial conversation exclusively, including across retries and rotated input
segments. Omit shared gateway, anonymous and unverified IDs. The recording
alone cannot establish this provenance. No path discovery, network or replay.

Reports exact leading whole-message matches in canonical JSON (sorted object
keys, preserved array order, compact UTF-8). Bytes sum the matched objects,
excluding array delimiters. Tokenized prefixes and hardware cache
reuse cannot be reconstructed from this representation. When the recorder
includes visible exact-prefix token credit, the report summarizes it separately.
The return_gaps table compares tool-result and ordinary user-text appends by
estimated return delay and recorded other-card completions during that delay.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import sys


METRICS = ("prompt_tokens", "completion_tokens", "ttft_ms", "total_ms", "queue_ms",
           "prefill_ms", "decode_ms")
COMPONENTS = ("model", "system", "tools", "tool_choice")
ENDPOINTS = ("/v1/chat/completions", "/v1/messages")
GAP_MS = (0, 1_000, 10_000, 60_000)
OTHER_COMPLETIONS = (0, 1, 8, 32)


def fingerprint(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).digest(), len(data)


def number(value):
    return type(value) is int and value >= 0


@dataclass
class Turn:
    endpoint: str
    end_ms: int
    metrics: dict
    messages: tuple
    components: dict
    finish: str
    last_tool_result: int
    ends_with_user_text: bool

    @property
    def start_ms(self):
        return self.end_ms - self.metrics["total_ms"]


def has_tool_result(endpoint, message):
    if endpoint == "/v1/chat/completions":
        return message.get("role") == "tool"
    blocks = message.get("content")
    return (message.get("role") == "user" and isinstance(blocks, list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks))


def read_turn(row):
    endpoint, req, resp = row.get("endpoint"), row.get("request"), row.get("response")
    if endpoint not in ENDPOINTS or not isinstance(req, dict) or not isinstance(resp, dict):
        return None
    if resp.get("status_code") != 200 or resp.get("delivery_status") != "written":
        return None
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
        return None
    if not number(row.get("recorded_at_ms")) or not number(resp.get("total_ms")):
        return None
    if resp["total_ms"] > row["recorded_at_ms"]:
        return None
    credit = resp.get("cached_tokens")
    if credit is not None and not (number(credit) and number(resp.get("prompt_tokens"))
                                   and credit <= resp["prompt_tokens"]):
        raise ValueError("invalid recorded cache credit")
    metrics = {k: resp[k] for k in METRICS if number(resp.get(k))}
    if credit is not None:
        metrics["cached_tokens"] = credit
        metrics["prompt_tokens_with_known_credit"] = resp["prompt_tokens"]
    # Wrap named fields to keep a missing field distinct from an explicit null.
    comps = {k: fingerprint({k: req[k]} if k in req else {}) for k in COMPONENTS}
    comps["system_or_developer_messages"] = fingerprint(
        [m for m in msgs if m.get("role") in ("system", "developer")])
    comps["other_request_fields"] = fingerprint(
        {k: v for k, v in req.items() if k not in COMPONENTS and k != "messages"})
    is_chat = endpoint == "/v1/chat/completions"
    finish = resp.get("finish_reason")
    if finish == ("tool_calls" if is_chat else "tool_use"):
        finish = "tool"
    elif finish == ("stop" if is_chat else "end_turn"):
        finish = "stop"
    else:
        finish = "other"
    content = msgs[-1].get("content")
    user_text = msgs[-1].get("role") == "user" and (
        isinstance(content, str) and bool(content)
        or isinstance(content, list) and any(isinstance(block, dict) and block.get("type") == "text"
                                            and isinstance(block.get("text"), str) and block["text"]
                                            for block in content)
    )
    last_result = next((i for i in reversed(range(len(msgs))) if has_tool_result(endpoint, msgs[i])), -1)
    return Turn(endpoint, row["recorded_at_ms"], metrics, tuple(fingerprint(m) for m in msgs),
                comps, finish, last_result, user_text)


def compare(a, b):
    shared = 0
    for left, right in zip(a.messages, b.messages):
        if left != right:
            break
        shared += 1
    if shared == len(a.messages):
        relation = "identical" if shared == len(b.messages) else "appended"
    else:
        relation = "truncated" if shared == len(b.messages) else "diverged"
    changed = tuple(k for k in a.components if a.components[k] != b.components[k])
    numbers = {
        "previous_messages": len(a.messages), "current_messages": len(b.messages),
        "leading_equal_messages": shared,
        "previous_message_object_bytes": sum(size for _, size in a.messages),
        "current_message_object_bytes": sum(size for _, size in b.messages),
        "leading_equal_message_object_bytes": sum(size for _, size in a.messages[:shared]),
        **b.metrics,
    }
    if "prompt_tokens" in a.metrics and "prompt_tokens" in b.metrics:
        numbers["prompt_tokens_delta"] = b.metrics["prompt_tokens"] - a.metrics["prompt_tokens"]
    return (relation, changed), numbers


def return_gap_report(cards, ambiguous, pairs):
    # One shared chronological index. With verified nonoverlap, a card cannot
    # have one of its own completions strictly inside an adjacent return gap.
    events = sorted((turn.end_ms, turn.metrics.get("prompt_tokens", 0), "prompt_tokens" in turn.metrics)
                    for card, turns in cards.items() if card not in ambiguous
                    for turn in turns.values() if turn is not None)
    ends = [end for end, _, _ in events]
    prompt_sums, prompt_counts = [0], [0]
    for _, tokens, known in events:
        prompt_sums.append(prompt_sums[-1] + tokens)
        prompt_counts.append(prompt_counts[-1] + known)

    cells = {(kind, g, c): Counter() for kind in ("tool_result", "user_text")
             for g in GAP_MS for c in OTHER_COMPLETIONS}
    for kind, prev, curr in pairs:
        gap = curr.start_ms - prev.end_ms
        lo = bisect_right(ends, prev.end_ms)
        hi = max(lo, bisect_left(ends, curr.start_ms))
        n_other = hi - lo
        gap_min = GAP_MS[bisect_right(GAP_MS, gap) - 1]
        other_min = OTHER_COMPLETIONS[bisect_right(OTHER_COMPLETIONS, n_other) - 1]
        cell = cells[kind, gap_min, other_min]
        cell["n"] += 1
        cell["other_turns"] += n_other
        cell["other_prompt_tokens"] += prompt_sums[hi] - prompt_sums[lo]
        cell["other_turns_with_prompt_tokens"] += prompt_counts[hi] - prompt_counts[lo]
        credit = curr.metrics.get("cached_tokens")
        if credit is None:
            cell["unknown"] += 1
        else:
            cell["positive" if credit else "zero"] += 1
            prompt = curr.metrics["prompt_tokens"]
            if prompt:
                cell["fraction_sum"] += credit / prompt
                cell["fraction_n"] += 1

    rows = []
    for (kind, g, c), cell in cells.items():
        rows.append({
            "return_type": kind, "min_gap_ms": g, "min_other_completions": c, "n": cell["n"],
            "positive_credit": cell["positive"], "zero_credit": cell["zero"], "unknown_credit": cell["unknown"],
            "fraction_n": cell["fraction_n"],
            "mean_credited_fraction": cell["fraction_sum"] / cell["fraction_n"] if cell["fraction_n"] else None,
            "other_completions_sum": cell["other_turns"],
            "other_prompt_tokens_sum": cell["other_prompt_tokens"],
            "other_completions_with_prompt_tokens": cell["other_turns_with_prompt_tokens"],
        })
    return {
        "scope": "unchanged request components and appended message history. tool_result requires a preceding "
                 "tool-call finish and an appended tool result. user_text requires a preceding ordinary stop "
                 "and an append ending in user text with no appended tool result. Other shapes are excluded.",
        "time": "gap_ms = current recorded_at_ms - current total_ms - previous recorded_at_ms; millisecond estimate",
        "brackets": "lower bounds inclusive, next lower bound exclusive; last bracket unbounded",
        "observed_work": "completions strictly between the two gap endpoints from other confirmed unambiguous cards "
                         "with usable written 200 records; ties at either endpoint are excluded",
        "limits": "incomplete recordings, unconfirmed IDs, failures and still-running work are excluded; a counted "
                  "request may have started before the gap, and one completion may enter multiple cards' gaps. "
                  "Completion counts and prompt lengths cannot establish scheduler occupancy, physical reuse or eviction.",
        "fraction": "unweighted mean of current cached_tokens / prompt_tokens over known credit and positive prompt size",
        "indexed_completions": len(events), "eligible_pairs": len(pairs), "cells": rows,
    }


def diagnose(lines, serial_ids):
    # Only in-memory fingerprints and numeric measurements survive parsing each line.
    cards = defaultdict(dict)
    ambiguous = set()
    counts = Counter()
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("schema_version")) is not int or row["schema_version"] != 1:
                raise ValueError
            counts["records"] += 1
            card = row.get("card_id")
            if not isinstance(card, str) or not card or card not in serial_ids:
                counts["records_without_confirmed_link"] += 1
                continue
            idx = row.get("turn_index")
            if not number(idx):
                ambiguous.add(card)
                counts["records_without_valid_index"] += 1
                continue
            if idx in cards[card]:
                ambiguous.add(card)
                counts["duplicate_indices"] += 1
                continue
            turn = read_turn(row)
            if turn is None:
                counts["unusable_records"] += 1
            cards[card][idx] = turn
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ValueError(f"invalid recorder input at line {line_no}") from None

    groups = defaultdict(lambda: defaultdict(list))
    stable_returns = []
    for card, turns in cards.items():
        ordered = sorted(turns)
        valid = [turns[i] for i in ordered if turns[i] is not None]
        # recorded_at_ms is the completion timestamp. total_ms comes from the
        # request's monotonic elapsed timer. An apparent overlap contradicts
        # the declared serial source, so discard this card conservatively.
        if any(b.start_ms < a.end_ms for a, b in zip(valid, valid[1:])):
            ambiguous.add(card)
        if card in ambiguous:
            continue
        if len(ordered) == 1:
            counts["single_record_cards"] += 1
        for i, j in zip(ordered, ordered[1:]):
            a, b = turns[i], turns[j]
            if j != i + 1:
                counts["index_gaps"] += 1
            elif a is None or b is None or a.endpoint != b.endpoint:
                counts["incompatible_or_unusable_pairs"] += 1
            else:
                key, numbers = compare(a, b)
                if key == ("appended", ()):
                    new_result = b.last_tool_result >= len(a.messages)
                    if a.finish == "tool" and new_result:
                        stable_returns.append(("tool_result", a, b))
                    elif a.finish == "stop" and b.ends_with_user_text and not new_result:
                        stable_returns.append(("user_text", a, b))
                for name, value in numbers.items():
                    groups[key][name].append(value)
                counts["compared_pairs"] += 1
    counts["excluded_ambiguous_cards"] = len(ambiguous)
    counts["compared_pairs"] += 0
    grouped = []
    for (history, changed), values in sorted(groups.items()):
        stats = {}
        for name, items in values.items():
            ordered = sorted(items)
            stats[name] = {"n": len(items), "sum": sum(items),
                           "p50": ordered[(len(items) - 1) // 2]}
        pairs = len(values["current_messages"])
        credited = values.get("cached_tokens", [])
        known_input = sum(values.get("prompt_tokens_with_known_credit", []))
        credit_summary = {
            "known_pairs": len(credited),
            "unavailable_pairs": pairs - len(credited),
            "fraction_of_known_prompt_tokens": sum(credited) / known_input if known_input else None,
        }
        grouped.append({"message_history": history, "changed_request_components": changed,
                        "pairs": pairs, "measurements": stats, "cache_credit": credit_summary})
    return {
        "scope": "only confirmed serial card IDs, adjacent turn indices, written 200 responses",
        "prefix_unit": "whole canonical JSON message objects and their UTF-8 bytes; object key order ignored",
        "timing": "current recorded response, milliseconds; each measurement reports its own sample count",
        "cache_credit": "server-reported exact-prefix tokens; old rows and hidden credit are unavailable",
        "unavailable": ["rendered token prefix", "physical cache reuse"],
        "coverage": dict(counts), "groups": grouped,
        "return_gaps": return_gap_report(cards, ambiguous, stable_returns),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial-card-ids", required=True, metavar="FILE",
                        help="private list of confirmed unique IDs, one per line")
    args = parser.parse_args(argv)
    try:
        with open(args.serial_card_ids, encoding="utf-8") as ids:
            labels = {line.rstrip("\r\n") for line in ids if line.strip()}
        if not labels or any(len(s.encode("utf-8")) > 128 or s != s.strip()
                             or any(ord(c) < 32 or ord(c) == 127 for c in s) for s in labels):
            print("invalid serial card ID list", file=sys.stderr)
            return 2
        report = diagnose(sys.stdin.buffer, labels)
    except OSError:
        print("could not read the selected input", file=sys.stderr)
        return 2
    except UnicodeError:
        print("invalid input encoding", file=sys.stderr)
        return 2
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
