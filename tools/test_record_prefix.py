import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from record_prefix import diagnose


def record(card, index, messages, **controls):
    return {
        "schema_version": 1, "recorded_at_ms": 1000 + 100 * index,
        "card_id": card, "turn_index": index, "endpoint": "/v1/chat/completions",
        "request": {"model": "private-model-name", "messages": messages, **controls},
        "response": {"status_code": 200, "delivery_status": "written",
                     "total_ms": 50, "ttft_ms": 20, "prompt_tokens": 100 + 7 * index,
                     "completion_tokens": 15, "prefill_ms": 18, "decode_ms": 25},
    }


def run(rows, ids=("private-card",)):
    return diagnose([json.dumps(row) for row in rows], set(ids))


class PrefixTest(unittest.TestCase):
    msg = {"role": "user", "content": "private unicode é payload"}
    tool = {"type": "function", "function": {"name": "private-tool-name"}}

    def test_append_uses_actual_consecutive_indices_and_canonical_utf8_objects(self):
        a = record("private-card", 0, [self.msg], tools=[self.tool])
        b = record("private-card", 1, [{"content": self.msg["content"], "role": "user"},
                                      {"role": "assistant", "content": "ok"}], tools=[self.tool])
        b["response"]["prefill_ms"] = 0
        result = run([b, a])
        group, = result["groups"]
        self.assertEqual(group["message_history"], "appended")
        self.assertFalse(group["changed_request_components"])
        measurements = group["measurements"]
        expected = len('{"content":"private unicode é payload","role":"user"}'.encode())
        self.assertEqual(measurements["leading_equal_message_object_bytes"]["sum"], expected)
        self.assertEqual(measurements["leading_equal_messages"]["sum"], 1)
        self.assertEqual(measurements["prompt_tokens_delta"]["sum"], 7)
        self.assertEqual(measurements["prefill_ms"], {"n": 1, "sum": 0, "p50": 0})
        self.assertNotIn("queue_ms", measurements)
        for secret in ("private-card", self.msg["content"], "private-tool-name", "private-model-name"):
            self.assertNotIn(secret, json.dumps(result, ensure_ascii=False))

    def test_credit_correlates_only_with_known_current_responses(self):
        rows = [record("private-card", i, [self.msg]) for i in range(4)]
        rows[0]["response"]["cached_tokens"] = 80  # initial response is not in a pair
        rows[1]["response"]["cached_tokens"] = 0
        rows[3]["response"]["cached_tokens"] = 50
        group, = run(rows)["groups"]
        self.assertEqual(group["cache_credit"], {"known_pairs": 2, "unavailable_pairs": 1,
                                                  "fraction_of_known_prompt_tokens": 50 / (107 + 121)})
        self.assertEqual(group["measurements"]["cached_tokens"], {"n": 2, "sum": 50, "p50": 0})
        self.assertEqual(group["measurements"]["prompt_tokens_with_known_credit"]["sum"], 228)
        del rows[1]["response"]["cached_tokens"]
        rows[3]["response"]["cached_tokens"] = None
        group, = run(rows)["groups"]
        self.assertEqual(group["cache_credit"], {"known_pairs": 0, "unavailable_pairs": 3,
                                                  "fraction_of_known_prompt_tokens": None})
        self.assertNotIn("cached_tokens", group["measurements"])

    def test_refuses_invalid_credit_without_echoing_data(self):
        for invalid in (-1, True, "private raw value", 101):
            row = record("private-card", 0, [self.msg])
            row["response"]["cached_tokens"] = invalid
            with self.assertRaisesRegex(ValueError, "^invalid recorder input at line 1$"):
                run([row])

    def test_changed_prompt_components_and_diverging_message_history(self):
        a = record("private-card", 8, [{"role": "system", "content": "A"}, self.msg],
                   tools=[self.tool], stream=True)
        b = record("private-card", 9, [{"role": "system", "content": "B"}, self.msg],
                   tools=[], stream=False, tool_choice=None)
        group, = run([a, b])["groups"]
        self.assertEqual(group["message_history"], "diverged")
        self.assertEqual(set(group["changed_request_components"]),
                         {"tools", "tool_choice", "system_or_developer_messages", "other_request_fields"})
        self.assertEqual(group["measurements"]["leading_equal_messages"]["sum"], 0)

    def test_no_time_based_linking_or_bridging_missing_invalid_and_cross_api_records(self):
        rows = [record("anonymous-private", 0, [self.msg]), record("unconfirmed", 1, [self.msg])]
        rows += [record("private-card", i, [self.msg]) for i in (0, 2, 3, 4, 5)]
        rows[-3]["response"]["delivery_status"] = "failed"
        rows[-1]["endpoint"] = "/v1/messages"
        report = run(rows)
        self.assertEqual(report["coverage"]["records_without_confirmed_link"], 2)
        self.assertEqual(report["coverage"]["index_gaps"], 1)
        self.assertEqual(report["coverage"]["incompatible_or_unusable_pairs"], 3)
        self.assertEqual(report["coverage"]["compared_pairs"], 0)

    def test_duplicate_or_overlapping_turns_invalidate_entire_card(self):
        for kind in ("duplicate", "overlap", "invalid_index"):
            with self.subTest(kind=kind):
                rows = [record("private-card", i, [self.msg]) for i in range(4)]
                if kind == "duplicate":
                    rows[-1]["turn_index"] = 2
                elif kind == "overlap":
                    rows[-1]["response"]["total_ms"] = 101
                else:
                    rows[-1]["turn_index"] = True
                report = run(rows)
                self.assertEqual(report["coverage"]["compared_pairs"], 0)
                self.assertEqual(report["coverage"]["excluded_ambiguous_cards"], 1)

    def test_cli_redacts_error_and_never_echoes_selected_file_or_prompt(self):
        script = Path(__file__).with_name("record_prefix.py")
        with tempfile.TemporaryDirectory() as tmp:
            ids = Path(tmp) / "private-filename"
            sources = [("", False), ("TOP-SECRET-PROMPT", True)]
            for data, exists in sources:
                if exists:
                    ids.write_text("private-card\n")
                p = subprocess.run([sys.executable, "-B", str(script), "--serial-card-ids", str(ids)],
                                   input=data, capture_output=True, text=True)
                self.assertEqual(p.returncode, 2)
                self.assertFalse(p.stdout)
                self.assertNotIn("private-filename", p.stderr)
                self.assertNotIn("TOP-SECRET-PROMPT", p.stderr)

    def test_missing_link_list_and_unknown_schema(self):
        anon = record("generated-label", 0, [self.msg])
        self.assertEqual(run([anon])["coverage"]["compared_pairs"], 0)
        with self.assertRaisesRegex(ValueError, "invalid recorder input at line 1"):
            diagnose(io.StringIO('{"schema_version":2}\n'), set())


if __name__ == "__main__":
    unittest.main()
