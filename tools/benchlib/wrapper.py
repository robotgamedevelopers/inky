import re

def wrapper_defaults(text):
    """Read production serve defaults from the fleet wrapper source."""
    def grab(name):
        needle = f"{name}=${{{name}:-"
        at = text.find(needle)
        if at < 0:
            raise ValueError(f"wrapper is missing the default for {name}")
        rest = text[at + len(needle):]
        value = rest.split("}", 1)[0].strip().strip('"')
        if not value:
            raise ValueError(f"wrapper default for {name} is empty")
        return value

    if 'exec "$INKY_BIN" serve' not in text:
        raise ValueError("wrapper has no serve exec")
    exec_block = text[text.index('exec "$INKY_BIN" serve'):]
    if not re.search(r"INKY_CTX=131072", text):
        raise ValueError("wrapper is missing the large-memory context default")
    return {
        "queue": grab("INKY_QUEUE"),
        "effort": grab("INKY_EFFORT"),
        "tokens": grab("INKY_MAX_TOKENS"),
        "ctx": "131072",
        "kv4": grab("INKY_KV4") == "1",
        "sparse_topk": grab("INKY_SPARSE_TOPK"),
        "anchors": grab("INKY_SPARSE_ANCHORS"),
        "min_ctx": grab("INKY_SPARSE_MIN_CTX"),
        "stitch": grab("INKY_KV_STITCH") == "1",
        "loopcd": "--loopcd" in exec_block,
        "spill": "--spill-dir" in exec_block,
    }


def live_serve_argv(binary, model, bind, lanes, live, record_dir, spill_dir=None):
    """Argv for the running v0.2.3 service. The fleet wrapper is a different command.

    A loopback bench stays unauthenticated and does not pass --key-env.
    Record and spill directories are private to the leg.
    """
    for key in ("queue", "loopcd", "effort", "ctx", "tokens"):
        if key not in live or str(live[key]).strip() == "":
            raise ValueError(f"live service profile is missing {key}")
    argv = [str(binary), "serve", "-m", str(model), "-c", str(live["ctx"]), "-n", str(live["tokens"]),
            "--lanes", str(lanes), "--queue", str(live["queue"]), "--loopcd", str(live["loopcd"]),
            "--effort", str(live["effort"]), "--bind", str(bind)]
    if live.get("record"):
        if not record_dir:
            raise ValueError("live service records cards; a record directory is required")
        argv += ["--record-dir", str(record_dir)]
    if live.get("spill"):
        if not spill_dir:
            raise ValueError("live service spills blocks; a spill directory is required")
        argv += ["--spill-dir", str(spill_dir)]
    return argv


def service_gaps(wrapper_text, live):
    """Name where the fleet wrapper disagrees with the running service."""
    defaults = wrapper_defaults(wrapper_text)
    gaps = []
    if defaults["queue"] != str(live["queue"]):
        gaps.append(f"queue: wrapper {defaults['queue']}, live service {live['queue']}")
    live_loop = str(live.get("loopcd", "0"))
    if live_loop not in ("0", "0.0", "") and not defaults["loopcd"]:
        gaps.append(f"loopcd: wrapper omits it, live service {live_loop}")
    if defaults["loopcd"] and live_loop in ("0", "0.0", ""):
        gaps.append("loopcd: wrapper passes it, live service does not")
    if live.get("record") and not defaults.get("record"):
        gaps.append("record-dir: live service always records, wrapper records only when asked")
    if live.get("spill") and not defaults["spill"]:
        gaps.append("spill-dir: live service always spills, wrapper does not")
    if defaults["spill"] and not live.get("spill"):
        gaps.append("spill-dir: wrapper passes it, live service does not")
    return gaps
