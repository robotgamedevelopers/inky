#!/usr/bin/env python3
"""Run a one-lane, paired native-cartridge check on an idle reserved Mac."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import time
from urllib.request import ProxyHandler, Request, build_opener

HTTP = build_opener(ProxyHandler({}))


def idle():
    processes = subprocess.check_output(["/bin/ps", "-axo", "comm="], text=True)
    if any(Path(line.strip()).name in {"Runner.Worker", "xcodebuild"} for line in processes.splitlines()):
        raise RuntimeError("CI worker active on this bench")
    pressure = subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True)
    if int(pressure) != 1:
        raise RuntimeError("host memory pressure elevated")


def call(port, path, key, data=None, timeout=90):
    url = f"http://127.0.0.1:{port}{path}"
    req = Request(url, data=None if data is None else json.dumps(data).encode(),
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def server(args, env, mode, log_path):
    idle()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [str(args.binary), "serve", "-m", str(args.model), "-c", "16384", "-n", "4",
               "--effort", "none", "--lanes", "1", "--queue", "1", "--bind", f"127.0.0.1:{port}",
               "--key-env", "SLICE_HTTP_KEY", "--kv-stitch"]
    if mode:
        command += ["--ikv-dir", str(args.room / "cartridges"), "--ikv-key-env", "SLICE_CART_KEY"]
    with log_path.open("xb") as log:
        child = subprocess.Popen(command, cwd=args.room, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f"server exited {child.returncode}; see {log_path.name}")
                try:
                    h = call(port, "/health", env["SLICE_HTTP_KEY"], timeout=2)
                except OSError:
                    time.sleep(0.25)
                    continue
                if h.get("ok") and h.get("max_admitted_lanes") == 1 and h.get("mode") == "default":
                    if h.get("ikv_cartridges_loaded", 0) != int(mode):
                        raise RuntimeError("wrong cartridge configuration")
                    break
            else:
                raise RuntimeError("startup deadline exceeded")
            yield port
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "room"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    # A fresh directory and symmetric input prevent repeats from inheriting old process state.
    args.room.mkdir(mode=0o700)
    args.binary = args.binary.absolute()
    args.model = args.model.absolute()
    args.room = args.room.absolute()
    carts = args.room / "cartridges"
    carts.mkdir(mode=0o700)
    src = args.room / "fields.rs"
    lines = [f"pub fn field_{i:03}(value: u32) -> u32 {{ value.wrapping_add({2000+i}) }}\n"
             for i in range(352)]
    source = "".join(lines)
    src.write_text(source)
    cases = {"full": source, "slice": "".join(lines[68:284]),
             "edited": source.replace("wrapping_add(2176)", "wrapping_sub(2177)"),
             "lookalike": source.replace("field_", "table_")}
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "TMPDIR": str(args.room),
           "SLICE_HTTP_KEY": secrets.token_hex(32), "SLICE_CART_KEY": secrets.token_hex(32)}
    def interrupted(signum, _frame):
        raise InterruptedError(f"experiment received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    idle()
    pack = [str(args.binary), "ikv", "pack", "-m", str(args.model), "-i", str(src),
            "-o", str(carts / "fields.ikv"), "--ikv-key-env", "SLICE_CART_KEY"]
    begin = time.monotonic()
    with (args.room / "pack.log").open("xb") as out:
        subprocess.run(pack, cwd=args.room, env=env, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=150)
    pack_seconds = time.monotonic() - begin
    receipt = args.room / "results.jsonl"
    with receipt.open("x", buffering=1) as rows:
        rows.write(json.dumps(dict(pack_seconds=pack_seconds, cartridge_bytes=(carts/"fields.ikv").stat().st_size,
                                  source_bytes=len(source), source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                                  binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest()))+"\n")
        deadline = begin + 540
        for i, (case, body) in enumerate(cases.items()):
            # Alternate catalogue-first order. Every case and arm gets a fresh process.
            for mounted in ([False, True] if i % 2 == 0 else [True, False]):
                with server(args, env, mounted, args.room / f"{case}-{int(mounted)}.log") as port:
                    for warm in (False, True):
                        if time.monotonic() > deadline:
                            raise RuntimeError("paired experiment time budget exceeded")
                        payload = dict(model="inky", messages=[dict(role="user",content=f"Read this Rust file:\n{body}\nAnswer with OK.")],
                                       max_tokens=4, temperature=0, seed=113, reasoning_effort="none",
                                       inky_replay_metrics=True)
                        before = call(port, "/health", env["SLICE_HTTP_KEY"])
                        t = time.monotonic()
                        reply = call(port, "/v1/chat/completions", env["SLICE_HTTP_KEY"], payload)
                        elapsed = time.monotonic()-t
                        after = call(port, "/health", env["SLICE_HTTP_KEY"])
                        usage = reply["usage"]
                        delta = after.get("stitched_tokens_total", 0) - before.get("stitched_tokens_total", 0)
                        hits = after.get("stitch_hits", 0) - before.get("stitch_hits", 0)
                        row = dict(case=case,mounted=mounted,warm=warm,elapsed_s=elapsed,stitched_tokens=delta,
                                   stitch_hits=hits,prompt_tokens=usage["prompt_tokens"],
                                   completion_tokens=usage["completion_tokens"],
                                   finish_reason=reply["choices"][0].get("finish_reason"),
                                   acknowledged_ok=(reply["choices"][0]["message"].get("content") or "").strip() == "OK",
                                   cached_tokens=usage.get("prompt_tokens_details",{}).get("cached_tokens"),
                                   **usage.get("inky_replay",{}))
                        print(json.dumps(row),flush=True)
                        rows.write(json.dumps(row)+"\n")
                        if not warm:
                            want_hits = {"full": 1, "slice": 1, "edited": 2, "lookalike": 0}[case] if mounted else 0
                            if hits != want_hits or bool(delta) != bool(want_hits):
                                raise RuntimeError(f"unexpected cold stitch: {case=} {mounted=} {hits=} {delta=}")


if __name__ == "__main__":
    main()
