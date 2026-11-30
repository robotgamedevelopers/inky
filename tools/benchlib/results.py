import csv
import io
import math
from statistics import mean, median


def replay_row(tsv, width):
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    rows = list(reader)
    required = {"cards_per_hour", "total_tok_s", "ttft_p50_ms", "ttft_p95_ms",
                "errors", "retries_429", "peak_memory_bytes", "cards_completed", "lanes"}
    if len(rows) != 1 or not required.issubset(reader.fieldnames or ()):
        raise ValueError("expected one complete replay TSV row")
    row = rows[0]
    if int(row["lanes"]) != width:
        raise ValueError("replay lane count differs from server")
    for value in row.values():
        if value != "n/a" and not math.isfinite(float(value)):
            raise ValueError("invalid replay metric")
    return row


def health_metrics(health):
    # Current servers omit both deferral counters at zero. Older health schemas lack them.
    absent = 0 if "prefill_share" in health else "n/a"
    data = {"admit_deferrals": health.get("admit_deferrals", absent),
            "step_deferrals": health.get("step_deferrals", absent),
            "evictions": health.get("evictions", "n/a"),
            "restore_total_ms": "n/a"}
    if "spill_restore_us_total" in health:
        data["restore_total_ms"] = health["spill_restore_us_total"] / 1000
    for key, value in health.items():
        if "step" in key or key.startswith(("spill_", "prefill_share", "evict")):
            def flatten(name, item):
                if isinstance(item, dict):
                    for child, number in item.items():
                        flatten(f"{name}.{child}", number)
                elif isinstance(item, (float, int)):
                    data[name] = item
            flatten(key, value)
    return data


def comparisons(rows):
    results = []
    for index in range(0, len(rows), 4):
        group = rows[index:index + 4]
        if [r["build"] for r in group] != list("ABBA"):
            raise ValueError("expected a complete ABBA block")
        keys = set.union(*(set(row) for row in group)) - {"leg", "build", "lanes", "repeat"}
        for key in sorted(keys):
            values = [row.get(key, "n/a") for row in group]
            delta = drift = "n/a"
            if "n/a" not in (values[0], values[3]):
                drift = float(values[3]) - float(values[0])
            if "n/a" not in values:
                a1, b1, b2, a2 = map(float, values)
                delta = mean([b1, b2]) - mean([a1, a2])
            results.append(dict(repeat=group[0]["repeat"], metric=key,
                                candidate_minus_base=delta, base_end_minus_start=drift))
    return results


def sweep_result(rows):
    widths = sorted({row["lanes"] for row in rows}, key=int)
    previous = None
    for width in widths:
        rate = median(float(row["cards_per_hour"]) for row in rows if row["lanes"] == width)
        if previous and rate <= previous[1]:
            return f"First plateau at {width} lanes. Use {previous[0]} lanes."
        previous = width, rate
    return f"No plateau observed. Highest tested width: {widths[-1]}."


def hourly_rates(events, fallback_seconds):
    """Bucket successful cards by completion time, including the final drain."""
    counts = {}
    elapsed = fallback_seconds
    started = False
    for line in events:
        kind, timestamp = line.rstrip().split("\t")
        nanos = int(timestamp)
        if kind == "start":
            started = True
        elif kind == "card":
            hour = nanos // 3_600_000_000_000
            counts[hour] = counts.get(hour, 0) + 1
        elif kind == "end":
            elapsed = nanos / 1e9
        else:
            raise ValueError(f"unknown replay event {kind}")
    if not started:
        return []
    rows = []
    for hour in range(math.ceil(elapsed / 3600)):
        seconds = min(3600, elapsed - hour * 3600)
        cards = counts.get(hour, 0)
        # A completion exactly on the final boundary belongs to the final window.
        if hour == math.ceil(elapsed / 3600) - 1:
            cards += counts.get(hour + 1, 0)
        rows.append(dict(hour=hour + 1, seconds=seconds, cards_completed=cards,
                         cards_per_hour=cards * 3600 / seconds))
    return rows


def idle_interval(width, prev_active, active, seconds):
    if prev_active is None or active is None:
        return None
    if not (0 <= active <= width and 0 <= prev_active <= width):
        raise ValueError("active lanes outside admitted width")
    return seconds * (width - (prev_active + active) / 2)
