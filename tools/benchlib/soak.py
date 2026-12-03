import csv
import math
from pathlib import Path

# A tight crash loop stops here. The next serve exit keeps the evidence already written.
RESTART_CAP = 5
STILL_RUNNING = object()


class ServerExited(RuntimeError):
    def __init__(self, code):
        super().__init__(f"server exited with {code}")
        self.code = code


class SoakOutcome:
    def __init__(self, status, restarts, exits, server):
        self.status = status
        self.restarts = restarts
        self.exits = exits
        self.server = server


def wall_hourly_rates(events, wall_seconds):
    """Bucket cards by soak-clock nanoseconds. wall_seconds includes downtime."""
    if wall_seconds <= 0:
        return []
    counts = {}
    for kind, nanos in events:
        if kind != "card":
            continue
        if nanos < 0:
            raise ValueError("negative completion time")
        hour = nanos // 3_600_000_000_000
        counts[hour] = counts.get(hour, 0) + 1
    rows = []
    windows = math.ceil(wall_seconds / 3600)
    for hour in range(windows):
        seconds = min(3600, wall_seconds - hour * 3600)
        if seconds <= 0:
            continue
        cards = counts.get(hour, 0)
        if hour == windows - 1:
            cards += counts.get(hour + 1, 0)
        rows.append(dict(hour=hour + 1, seconds=seconds, replay_completions=cards,
                         replay_completions_per_h=cards * 3600 / seconds))
    return rows


def append_shifted(destination, segment, offset_ns):
    """Append one generation's timeline onto the soak clock. A torn final line is skipped."""
    path = Path(segment)
    if not path.exists():
        return
    lines = []
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            kind, timestamp = raw.split("\t")
            nanos = offset_ns + int(timestamp)
        except ValueError:
            continue
        lines.append(f"{kind}\t{nanos}\n")
    with Path(destination).open("a") as out:
        out.writelines(lines)


def read_events(path):
    events = []
    file = Path(path)
    if not file.exists():
        return events
    for raw in file.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            kind, timestamp = raw.split("\t")
            events.append((kind, int(timestamp)))
        except ValueError:
            continue
    return events


def write_table(directory, name, rows, note=""):
    directory = Path(directory)
    if not rows:
        return
    headers = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / (name + ".tsv")).open("w") as out:
        writer = csv.DictWriter(out, headers, delimiter="\t", restval="n/a")
        writer.writeheader()
        writer.writerows(rows)
    lines = [headers, ["---"] * len(headers)]
    lines.extend([str(row.get(key, "n/a")) for key in headers] for row in rows)
    body = "\n".join("| " + " | ".join(line) + " |" for line in lines)
    (directory / (name + ".md")).write_text(body + "\n\n" + note + "\n")


def reap(proc):
    if proc is None or proc.poll() is not None:
        if proc is not None and proc.poll() is not None:
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        kill = getattr(proc, "kill", None)
        if kill:
            kill()
        try:
            proc.wait(timeout=15)
        except Exception:
            pass


def recovering_soak(directory, seconds, launch_server, wait_ready, launch_replay, watch,
                    cap=RESTART_CAP, now=None, telemetry=None, set_size=None):
    """Run one wall-clock soak, restarting serve and replay until the deadline or the cap."""
    if now is None:
        import time
        now = time.monotonic
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    telemetry = {} if telemetry is None else telemetry
    events_path = directory / "completion-events.tsv"
    events_path.touch()
    start = now()
    deadline = start + seconds
    restarts = 0
    exits = []
    status = "interrupted"
    server = None
    last_pid = "n/a"

    def record_exit(proc):
        nonlocal restarts, status, server
        code = proc.poll()
        if code is None:
            code = "n/a"
        exits.append(code)
        reap(proc)
        if server is proc:
            server = None
        if restarts >= cap:
            status = "restart cap"
            return "stop"
        restarts += 1
        return "again"

    try:
        while True:
            if now() >= deadline:
                status = "completed"
                break
            server = launch_server()
            last_pid = getattr(server, "pid", "n/a")
            try:
                wait_ready(server)
            except ServerExited:
                if record_exit(server) == "stop":
                    break
                continue
            remaining = deadline - now()
            if remaining <= 0:
                status = "completed"
                break
            segment = directory / f"events-{restarts}.tsv"
            offset_ns = int((now() - start) * 1e9)
            replay = launch_replay(remaining, segment, server)
            replay_code = None
            while server.poll() is None:
                step = watch(server, replay)
                if server.poll() is not None:
                    break
                if step is STILL_RUNNING:
                    continue
                replay_code = step
                break
            reap(replay)
            append_shifted(events_path, segment, offset_ns)
            if server.poll() is not None:
                if record_exit(server) == "stop":
                    break
                continue
            if replay_code not in (0, None):
                status = f"replay exited ({replay_code})"
                break
            status = "completed"
            break
    except BaseException:
        if server is not None and server.poll() is None:
            reap(server)
            server = None
        raise
    finally:
        wall = now() - start
        rows = wall_hourly_rates(read_events(events_path), wall)
        write_table(directory, "hourly", rows)
        exit_rows = []
        for index, code in enumerate(exits):
            action = "cap" if status == "restart cap" and index == len(exits) - 1 else "restart"
            exit_rows.append(dict(seq=index + 1, returncode=code, action=action))
        write_table(directory, "server-exits", exit_rows)
        pid = last_pid
        if server is not None and server.poll() is None:
            pid = getattr(server, "pid", pid)
        elif server is None and status != "completed":
            pid = last_pid
        completions = sum(1 for kind, _ in read_events(events_path) if kind == "card")
        passes = "n/a" if not set_size else completions / set_size
        write_table(directory, "soak", [dict(
            status=status,
            server_pid=pid,
            unexpected_server_exits=len(exits),
            restarts=restarts,
            restart_cap=cap,
            replay_completions=completions,
            passes=passes,
            observed_s=telemetry.get("observed_s", 0.0),
            estimated_idle_lane_s=telemetry.get("estimated_idle_lane_s", 0.0))])
    live = server if server is not None and server.poll() is None else None
    return SoakOutcome(status, restarts, exits, live)


def stop_processes(processes):
    """Terminate every still-running child. A hangup must not leave serve or replay up."""
    for proc in processes:
        if proc is None or proc.poll() is not None:
            continue
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            kill = getattr(proc, "kill", None)
            if kill:
                kill()
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
