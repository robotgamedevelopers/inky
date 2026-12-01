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

    def return_pair(self, gap, card="private-card", start=3000, kind="tool_result", anthropic=False):
        a = record(card, 0, [self.msg])
        a["recorded_at_ms"] = start
        result = {"role": "tool", "tool_call_id": "private-call", "content": "private-output"}
        if anthropic:
            result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "private-call",
                                                   "content": "private-output"}]}
        if kind == "user_text":
            result = {"role": "user", "content": "next request"}
        b = record(card, 1, [self.msg, {"role": "assistant", "content": "prior"}, result])
        b["recorded_at_ms"] = start + gap + b["response"]["total_ms"]
        a["response"]["finish_reason"] = ("tool_use" if anthropic else "tool_calls") if kind == "tool_result" else (
            "end_turn" if anthropic else "stop")
        if anthropic:
            a["endpoint"] = b["endpoint"] = "/v1/messages"
        return a, b

    def test_gap_and_observed_completion_boundaries(self):
        for gap, want in ((0, 0), (999, 0), (1000, 1000), (9999, 1000), (10000, 10000),
                          (59999, 10000), (60000, 60000)):
            with self.subTest(gap=gap):
                a, b = self.return_pair(gap)
                cell, = [x for x in run([b, a])["return_gaps"]["cells"] if x["n"]]
                self.assertEqual((cell["return_type"], cell["min_gap_ms"], cell["min_other_completions"]),
                                 ("tool_result", want, 0))
        for pressure, want in ((0, 0), (1, 1), (7, 1), (8, 8), (31, 8), (32, 32)):
            with self.subTest(pressure=pressure):
                a, b = self.return_pair(1000)
                others = [record("second", j, [self.msg]) for j in range(pressure + 2)]
                for j, turn in enumerate(others):
                    turn["recorded_at_ms"] = 3000 + j
                    turn["response"]["total_ms"] = 0
                    turn["response"]["prompt_tokens"] = 3
                others[-1]["recorded_at_ms"] = 4000
                # First and last other completion tie the boundaries. Neither counts.
                gap_report = run([b, *reversed(others), a], ("private-card", "second"))["return_gaps"]
                cell, = [x for x in gap_report["cells"] if x["n"]]
                self.assertEqual((cell["min_other_completions"], cell["other_completions_sum"],
                                  cell["other_prompt_tokens_sum"]), (want, pressure, 3 * pressure))
                self.assertIn("cannot establish", gap_report["limits"])
                self.assertNotIn("private-card", json.dumps(gap_report))

    def test_credit_mean_and_control_are_per_return_with_known_denominator(self):
        rows, ids = [], []
        for i, (credit, prompt) in enumerate(((10, 20), (0, 100), (None, 50), (0, 0))):
            name = "job-" + str(i)
            a, b = self.return_pair(2, card=name, start=3000 + 1000 * i, anthropic=bool(i % 2))
            b["response"].update(cached_tokens=credit, prompt_tokens=prompt)
            rows.extend((a, b))
            ids.append(name)
        stop, question = self.return_pair(2, card="control", start=10000, kind="user_text", anthropic=True)
        question["response"].update(cached_tokens=0, prompt_tokens=150)
        rows.extend((stop, question))
        ids.append("control")
        report = run(rows, ids)["return_gaps"]
        tool, control = [c for c in report["cells"] if c["n"]]
        self.assertEqual(report["eligible_pairs"], 5)
        self.assertEqual((tool["positive_credit"], tool["zero_credit"], tool["unknown_credit"]), (1, 2, 1))
        self.assertEqual((tool["fraction_n"], tool["mean_credited_fraction"]), (2, .25))
        self.assertEqual((control["return_type"], control["zero_credit"], control["mean_credited_fraction"]),
                         ("user_text", 1, 0))
        del question["response"]["cached_tokens"]
        unknown, = [c for c in run([stop, question], ("control",))["return_gaps"]["cells"] if c["n"]]
        self.assertEqual((unknown["unknown_credit"], unknown["fraction_n"], unknown["mean_credited_fraction"]),
                         (1, 0, None))

    def test_unconfirmed_ambiguous_failed_and_missing_rows_cannot_add_pressure(self):
        a, b = self.return_pair(1000)
        noise = [record(k, 0, [self.msg]) for k in ("unconfirmed", "duplicate", "duplicate", "failed", "missing")]
        for r in noise:
            r["recorded_at_ms"] = 3500
        noise[-2]["response"]["delivery_status"] = "failed"
        del noise[-1]["response"]["total_ms"]
        cell, = [x for x in run([a, *noise, b], ("private-card", "duplicate", "failed", "missing"))
                 ["return_gaps"]["cells"] if x["n"]]
        self.assertEqual(cell["other_completions_sum"], 0)

    def test_gaps_only_include_eligible_stable_tool_or_user_appends(self):
        for kind in ("old_result_only", "changed_tools", "overlap", "index_gap",
                     "wrong_finish", "changed_history", "control_with_tool", "not_user_text"):
            with self.subTest(kind=kind):
                a, b = self.return_pair(5)
                if kind == "old_result_only":
                    a["request"]["messages"] = list(b["request"]["messages"])
                    b["request"]["messages"].append(self.msg)
                elif kind == "changed_tools":
                    b["request"]["tools"] = [self.tool]
                elif kind == "overlap":
                    b["recorded_at_ms"] -= 6
                elif kind == "index_gap":
                    b["turn_index"] = 2
                elif kind == "wrong_finish":
                    a["response"]["finish_reason"] = "length"
                elif kind == "changed_history":
                    b["request"]["messages"][0] = {"role": "user", "content": "changed"}
                elif kind == "control_with_tool":
                    a["response"]["finish_reason"] = "stop"
                    b["request"]["messages"].append(self.msg)
                else:
                    a["response"]["finish_reason"] = "stop"
                    b["request"]["messages"][-1] = {"role": "user", "content": []}
                self.assertEqual(run([a, b])["return_gaps"]["eligible_pairs"], 0)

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
