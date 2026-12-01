#!/usr/bin/env python3
"""Summarize private cumulative Inky work snapshots offline.

    python3 tools/serve_work_report.py < serve.log

Supply lines in capture order. Only the exact Rust work_snapshot prefix is
parsed. One interval per epoch spans its first and last observed snapshots.
Missing minute samples are never synthesized. Output uses local ordinals
instead of process identifiers. No server connection or raw log output.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import sys


PREFIX = b"[serve] work_snapshot "
EVENTS = {"start", "interval", "scheduler_exit"}
PHASES = {"prefill": "prompt tokens", "decode": "lane rows", "verify": "target positions",
          "verify_reject": "lane rows"}
OUTCOMES = ("ok", "error")
COMMAND = ("calls", "work_items", "wall_us")
REQUESTS = ("returned", "ok", "failed_delivery", "completed_generation", "with_first_token",
            "wall_ms", "ttft_ms", "queue_ms", "prep_ms", "prefill_ms", "decode_ms",
            "known_credit", "prompt_with_credit", "credited_tokens")
CONTENDED = ("prefill_us", "decode_us", "forced_prefill_us", "forced_decode_us",
             "forced_prefill_steps", "forced_decode_steps")
OPTIONAL = {"spill": ("writes", "reads", "written_bytes", "restore_us", "spilled_starts", "restored_starts"),
            "stitch": ("hits", "tokens"),
            "checkpoints": ("saved", "evicted", "matched", "credited_tokens"),
            "cancelled_prefill": ("jobs", "tokens", "before_first_output_jobs", "before_first_output_tokens")}
GAUGES = ("live", "host_bytes")


def integer(value):
    return type(value) is int and 0 <= value <= (1 << 64) - 1


def ratio(num, denom, scale=1):
    return num * scale / denom if num is not None and denom else None


def extract(row):
    values, unavailable, features = {}, set(), {}

    def fields(section, prefix, names):
        for name in names:
            key = prefix + name
            value = section.get(name) if isinstance(section, dict) else None
            if integer(value):
                values[key] = value
            else:
                unavailable.add(key)

    fields(row, "", ("occupied_lane_us", "admit_deferrals", "step_deferrals"))
    fields(row["work"], "work.", ("input_tokens", "output_tokens"))
    phases = row["work"].get("phases")
    unknown_phases = isinstance(phases, dict) and bool(set(phases) - PHASES.keys())
    for phase in PHASES:
        outcomes = phases.get(phase) if isinstance(phases, dict) else None
        if isinstance(outcomes, dict) and set(outcomes) - set(OUTCOMES):
            unknown_phases = True
        for outcome in OUTCOMES:
            src = outcomes.get(outcome) if isinstance(outcomes, dict) else None
            fields(src, f"{phase}.{outcome}.", COMMAND)
    fields(row.get("requests"), "requests.", REQUESTS)
    fields(row.get("contended"), "contended.", CONTENDED)
    for key, names in OPTIONAL.items():
        parent = row["work"] if key == "cancelled_prefill" else row
        if key not in parent or (parent[key] is not None and not isinstance(parent[key], dict)):
            features[key] = "unavailable"
        elif parent[key] is None:
            features[key] = "unavailable" if key == "cancelled_prefill" else "disabled"
        else:
            features[key] = "enabled"
            fields(parent[key], key + ".", names)
    gauges = {}
    if features["checkpoints"] == "enabled":
        group = row["checkpoints"]
        for key in GAUGES:
            if integer(group.get(key)):
                gauges[key] = group[key]
            else:
                unavailable.add("checkpoints." + key)
    return values, unavailable, features, unknown_phases, gauges


class Epoch:
    def __init__(self):
        self.count = 0
        self.first = self.last = {}
        self.first_gauges = self.last_gauges = {}
        self.first_us = self.last_us = self.max_gap_us = 0
        self.first_event = self.last_event = None
        self.first_ms = self.last_ms = None
        self.clock_regression = self.unknown_phases = False
        self.regressed, self.unavailable = set(), set()
        self.features = {key: set() for key in OPTIONAL}

    def add(self, row):
        values, unavailable, features, unexpected, gauges = extract(row)
        event = row.get("event")
        event = event if isinstance(event, str) and event in EVENTS else "unrecognized"
        uptime = row["uptime_us"]
        if self.count:
            self.clock_regression |= uptime < self.last_us
            self.max_gap_us = max(self.max_gap_us, uptime - self.last_us)
            self.regressed.update(k for k in values.keys() & self.last.keys() if values[k] < self.last[k])
        else:
            self.first_ms = row["time_ms"]
            self.first_us, self.first_event, self.first, self.first_gauges = uptime, event, values, gauges
        self.last_ms = row["time_ms"]
        self.last_us, self.last_event, self.last, self.last_gauges = uptime, event, values, gauges
        self.count += 1
        self.unknown_phases |= unexpected
        self.unavailable.update(unavailable)
        for key, state in features.items():
            self.features[key].add(state)

    def report(self, ordinal):
        elapsed = self.last_us - self.first_us
        report = {"epoch_number": ordinal, "samples": self.count,
                  "first_time_ms": self.first_ms, "last_time_ms": self.last_ms, "first_event": self.first_event,
                  "last_event": self.last_event, "first_uptime_us": self.first_us,
                  "last_uptime_us": self.last_us, "largest_observed_gap_us": self.max_gap_us if self.count > 1 else None,
                  "regressed_counters": sorted(self.regressed), "unavailable_counters": sorted(self.unavailable),
                  "unrecognized_phase_or_outcome": self.unknown_phases, "interval": None}
        if self.count < 2:
            if self.first_gauges:
                report["checkpoint_gauges_at_sample"] = self.first_gauges
            report["status"] = "single_sample"
            return report
        if self.clock_regression or elapsed <= 0:
            report["status"] = "uptime_regression" if self.clock_regression else "zero_elapsed_uptime"
            return report
        d = {k: v - self.first[k] for k, v in self.last.items()
             if k in self.first and k not in self.regressed and k not in self.unavailable}
        phases, wall = {}, []
        for phase, unit in PHASES.items():
            phases[phase] = {"work_unit": unit}
            for outcome in OUTCOMES:
                v = {k: d.get(f"{phase}.{outcome}.{k}") for k in COMMAND}
                wall.append(v["wall_us"])
                v["mean_work_items_per_call"] = ratio(v["work_items"], v["calls"])
                v["work_items_per_command_second"] = ratio(v["work_items"], v["wall_us"], 1_000_000)
                phases[phase][outcome] = v
        accounted = sum(wall) if None not in wall and not self.unknown_phases else None
        remaining = elapsed - accounted if accounted is not None else None
        q = {k: d.get("requests." + k) for k in REQUESTS}
        averages = {field: ratio(q[field], q[denom]) for field, denom in (
            ("wall_ms", "returned"), ("ttft_ms", "with_first_token"), ("queue_ms", "completed_generation"),
            ("prep_ms", "completed_generation"), ("prefill_ms", "completed_generation"),
            ("decode_ms", "completed_generation"))}
        unknown_credit = (q["returned"] - q["known_credit"]
                          if q["returned"] is not None and q["known_credit"] is not None else None)
        valid_credit = (unknown_credit is not None and unknown_credit >= 0 and q["credited_tokens"] is not None
                        and q["prompt_with_credit"] is not None and q["credited_tokens"] <= q["prompt_with_credit"])
        optional = {}
        for key, names in OPTIONAL.items():
            modes = self.features[key]
            status = next(iter(modes)) if len(modes) == 1 else "availability_changed"
            optional[key] = {"status": status}
            if status == "enabled":
                optional[key]["deltas"] = {n: d.get(key + "." + n) for n in names}
        if self.first_gauges or self.last_gauges:
            optional["checkpoints"]["gauge_endpoints"] = {
                k: {"first": self.first_gauges.get(k), "last": self.last_gauges.get(k)} for k in GAUGES
            }
        other_status = None
        if all(q[k] is not None for k in ("returned", "ok", "failed_delivery")):
            other_status = q["returned"] - q["ok"] - q["failed_delivery"]
        report["status"] = "observed_interval"
        report["interval"] = {
            "elapsed_uptime_us": elapsed, "phases": phases,
            "accounted_command_us": accounted,
            "unaccounted_us": remaining if remaining is not None and remaining >= 0 else None,
            "command_wall_excess_us": -remaining if remaining is not None and remaining < 0 else None,
            "occupied_lane_us": d.get("occupied_lane_us"),
            "mean_occupied_lanes": ratio(d.get("occupied_lane_us"), elapsed),
            "input_tokens": d.get("work.input_tokens"), "output_tokens": d.get("work.output_tokens"),
            "input_tokens_per_second": ratio(d.get("work.input_tokens"), elapsed, 1_000_000),
            "output_tokens_per_second": ratio(d.get("work.output_tokens"), elapsed, 1_000_000),
            "requests": q, "returned_requests_per_second": ratio(q["returned"], elapsed, 1_000_000),
            "mean_returned_request_timing": averages,
            "other_returned_statuses": other_status if other_status is not None and other_status >= 0 else None,
            "returned_without_known_credit": unknown_credit if unknown_credit is not None and unknown_credit >= 0 else None,
            "credited_fraction_of_known_prompt_tokens": (
                ratio(q["credited_tokens"], q["prompt_with_credit"]) if valid_credit else None),
            "contended": {k: d.get("contended." + k) for k in CONTENDED},
            "admit_deferrals": d.get("admit_deferrals"), "step_deferrals": d.get("step_deferrals"), **optional,
        }
        return report


def summarize(lines, since_ms=None, until_ms=None):
    epochs = {}
    malformed = unsupported = 0
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        try:
            row = json.loads(line[len(PREFIX):])
            if not isinstance(row, dict) or not integer(row.get("v")):
                raise ValueError
            if row["v"] != 1:
                unsupported += 1
                continue
            wall_ms = row.get("time_ms")
            if not integer(wall_ms):
                raise ValueError
            if (since_ms is not None and wall_ms < since_ms) or (until_ms is not None and wall_ms > until_ms):
                continue
            epoch = row["work"]["epoch"]
            if not isinstance(epoch, str) or not epoch or not integer(row.get("uptime_us")):
                raise ValueError
            if epoch not in epochs:
                epochs[epoch] = Epoch()
            epochs[epoch].add(row)
        except (KeyError, TypeError, ValueError, RecursionError):
            malformed += 1
    return {
        "malformed_snapshot_rows": malformed, "unsupported_version_rows": unsupported,
        "coverage": "first-to-last observed uptime per epoch in input order; no interpolation",
        "command_time": "non-overlapping successful and failed logical scheduler commands credited on completion. "
                        "Unaccounted includes work outside these timers. Boundary-crossing commands can exceed elapsed uptime.",
        "command_work": "error work counts attempted units; mean work items per successful decode call is mean "
                        "decode batch width. Command wall rates and lane occupancy are not GPU hardware utilization.",
        "request_time": "totals for returned requests overlap across lanes and can span interval boundaries. "
                        "TTFT means use requests with a first token; phase means use completed generations. "
                        "Contended and forced times are subsets, not additional scheduler time.",
        "credit": "only visible measured exact-prefix credit; missing credit and physical reuse cannot be inferred",
        "cancelled_prefill": "successfully computed prompt rows at scheduler-classified admitted cancellations, "
                            "excluding cache, restore and stitching. Before first output refers to a token enqueued "
                            "to the stream; client receipt is unmeasured.",
        "epochs": [epoch.report(i) for i, epoch in enumerate(epochs.values(), 1)],
    }


def timestamp_ms(text):
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            raise ValueError
        delta = stamp - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return delta // timedelta(milliseconds=1)
    except (ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError("supply an ISO 8601 timestamp with time zone") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=timestamp_ms, help="first included snapshot time (ISO 8601)")
    parser.add_argument("--until", type=timestamp_ms, help="last included snapshot time (ISO 8601)")
    args = parser.parse_args()
    if args.since is not None and args.until is not None and args.until < args.since:
        parser.error("--until must be at or after --since")
    report = summarize(sys.stdin.buffer, args.since, args.until)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["epochs"] and not (report["malformed_snapshot_rows"] or report["unsupported_version_rows"]) else 1


if __name__ == "__main__":
    sys.exit(main())
