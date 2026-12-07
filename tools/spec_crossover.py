#!/usr/bin/env python3
"""Summarize an archived Inky replay. Reads numbers and writes aggregate JSON; never runs a model."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys


def count(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def depth(tokens):
    if tokens is None:
        return "unknown"
    lower = 0
    for upper in (4096, 16384, 32768, 65536, 98304):
        if tokens < upper:
            return f"{lower}-{upper - 1}"
        lower = upper
    return "98304+"


def summaries(groups, keys):
    return [dict(zip(keys, key), **values) for key, values in sorted(groups.items())]


def traced(lines, pid, times, prompts):
    lanes, batches, steps = defaultdict(Counter), defaultdict(Counter), {}
    header = footer = False
    last_step = 0
    for seq, line in enumerate(lines):
        event = json.loads(line)
        if event["seq"] != seq or footer:
            raise ValueError("trace sequence gap, unordered segment or multiple epochs")
        kind = event["t"]
        if seq == 0:
            if kind != "start" or event["v"] != 1 or event["pid"] != pid:
                raise ValueError("expected matching version 1 PID and trace header")
            header = True
            continue
        if kind == "start":
            raise ValueError("duplicate trace header")
        if kind == "end":
            if event["dropped"] or event["lines"] != seq + 1:
                raise ValueError("dispatch trace footer reports loss")
            footer = True
        if kind != "step":
            continue
        step = count(event["step"], "step")
        if step <= last_step:
            raise ValueError("unordered or duplicate scheduler step")
        last_step = step
        if event["launch_mono_us"] is None or not (times[0] <= event["epoch_us"] / 1000 < times[1]):
            continue
        phase, disp = event["kind"], event["disp"]
        ready, width = count(event["ready"], "ready lanes"), len(disp)
        if ready != width + len(event["skip"]) or len({d[0] for d in disp}) != width:
            raise ValueError("dispatch width or ready lanes inconsistent")
        if not width:
            continue
        depths = []
        for lane in disp:
            bucket = depth(prompts.get(lane[1]))
            depths.append(bucket)
            role = lane[2] if phase == "mixed" else phase
            lanes[phase, role, ready, width, bucket]["lane_dispatches"] += 1
        group = depths[0] if len(set(depths)) == 1 else "multiple"
        key = phase, ready, width, group
        prepare = event["launch_mono_us"] - event["begin_mono_us"]
        batches[key]["batches"] += 1
        batches[key]["plan_to_launch_us"] += count(prepare, "plan-to-launch duration")
        steps[step] = key
    if not (header and footer):
        raise ValueError("a complete single-process dispatch trace is required")
    return {
        "per_lane": summaries(lanes, ("phase", "lane_role", "ready_lanes", "dispatched_lanes", "input_tokens")),
        "per_batch": summaries(batches, ("phase", "ready_lanes", "dispatched_lanes", "input_tokens")),
    }, steps


def probe_costs(probe, pid, steps):
    if probe["pid"] != pid or probe["trace_seq_gaps"] or probe["missing_dispatch_steps"] or probe["trace_footer"]["dropped"]:
        raise ValueError("wrong PID or incomplete source trace for command-buffer probe")
    seen, groups = set(), defaultdict(Counter)
    for row in probe["rows"]:
        step = count(row["step"], "probe step")
        if step in seen:
            raise ValueError("duplicate target command buffer for one scheduler step")
        seen.add(step)
        phase, width = row["phase"], count(row["width"], "probe width")
        if steps is None:
            bucket, ready = "unknown", None
        else:
            if step not in steps:
                raise ValueError("probe step missing from the replay's measured dispatch window")
            traced_phase, ready, traced_width, bucket = steps[step]
            if (phase, width) != (traced_phase, traced_width):
                raise ValueError("probe and scheduler disagree on phase or dispatched width")
        g = groups[phase, ready, width, bucket]
        g["buffers"] += 1
        g["host_ns"] += count(row["host_ns"], "host_ns")
        if row["gpu_ns"] is not None:
            g["gpu_timed_buffers"] += 1
            g["gpu_ns"] += count(row["gpu_ns"], "gpu_ns")
    if len(seen) + len(probe["launched_steps_without_complete_interior_cb"]) != probe["measured_launches"]:
        raise ValueError("inconsistent measured launch and interior command-buffer counts")
    return {
        "measured_launches": probe["measured_launches"],
        "launches_without_complete_buffer": len(probe["launched_steps_without_complete_interior_cb"]),
        "per_batch": summaries(groups, ("phase", "ready_lanes", "dispatched_lanes", "input_tokens")),
    }


def analyze(replay, dispatch=None, probe=None):
    pid = count(replay["pid"], "PID")
    times = replay["utc_window_ms"]
    if len(times) != 2 or not all(math.isfinite(t) for t in times) or times[1] <= times[0]:
        raise ValueError("invalid measurement window")
    prompts, requested_depths = {}, Counter()
    unmapped = 0
    for req in replay["source_to_replay_request"]:
        actual = None if req["prompt"] is None else count(req["prompt"], "actual prompt tokens")
        requested_depths[depth(actual)] += 1
        if req["server_id"] is None:
            unmapped += 1
            continue
        seq = count(req["server_id"], "server request ID")
        if seq in prompts:
            raise ValueError("duplicate server request ID")
        prompts[seq] = actual

    health = replay["health_deltas"]
    proposed, accepted = health.get("proposed"), health.get("accepted")
    if proposed is not None and accepted is not None:
        if count(accepted, "accepted") > count(proposed, "proposed"):
            raise ValueError("accepted exceeds proposed")
    report = {
        "arm": replay["arm"], "pid": pid, "window_utc_ms": times,
        "request_counts_by_input_tokens": dict(sorted(requested_depths.items())),
        "requests_without_server_id": unmapped,
        "window_mean_occupied_lanes": replay.get("mean_occupied_lanes"),
        "window_draft_counters": {
            "proposed": proposed, "accepted": accepted, "accepted_per_proposed": accepted / proposed if proposed and accepted is not None else None,
            "verify_batches": health.get("verify_batches"), "verify_lane_steps": health.get("per_lane_verify_steps"),
            "source_considers_acceptance_sample_sufficient": health.get("sufficient_for_acceptance_estimate"),
        },
        "acceptance_by_depth_or_width": None,
        "lookup_hits_by_depth_or_width": None,
    }
    steps = None
    if dispatch is not None:
        report["dispatch"], steps = traced(dispatch, pid, times, prompts)
    if probe is not None:
        report["target_buffer_cost"] = probe_costs(probe, pid, steps)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="result-with-health.json with the measured window and request map")
    parser.add_argument("--dispatch", type=Path, help="complete dispatch trace from the same single process")
    parser.add_argument("--probe", type=Path, help="phase-widths.json from this replay's measurement window")
    args = parser.parse_args()
    try:
        replay = json.loads(args.replay.read_text())
        probe = json.loads(args.probe.read_text()) if args.probe else None
        if args.dispatch:
            with args.dispatch.open() as lines:
                result = analyze(replay, lines, probe)
        else:
            result = analyze(replay, probe=probe)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, ValueError, TypeError, OSError) as err:
        print(f"spec_crossover: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
