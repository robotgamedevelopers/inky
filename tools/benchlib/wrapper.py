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


def serve_argv(binary, model, bind, lanes, text):
    """Serve argv derived from the wrapper. No LoopCD, spill directory, or record directory."""
    defaults = wrapper_defaults(text)
    if defaults["loopcd"]:
        raise ValueError("wrapper now passes --loopcd; derive that value before launching")
    if defaults["spill"]:
        raise ValueError("wrapper now passes --spill-dir; derive that value before launching")
    argv = [str(binary), "serve", "-m", str(model), "-c", defaults["ctx"], "-n", defaults["tokens"],
            "--lanes", str(lanes), "--queue", defaults["queue"], "--effort", defaults["effort"],
            "--bind", str(bind)]
    if defaults["kv4"]:
        argv.append("--kv4")
    if defaults["sparse_topk"] not in ("0", "off"):
        argv += ["--sparse-topk", defaults["sparse_topk"], "--sparse-anchors", defaults["anchors"],
                 "--sparse-min-ctx", defaults["min_ctx"]]
    if defaults["stitch"]:
        argv.append("--kv-stitch")
    return argv
