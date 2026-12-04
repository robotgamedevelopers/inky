# gguf_sparse.py list FILE | fetch URL OUT REGEX [EXPERTS]
# list: print tensor name, type, dims, offset, size of a local GGUF.
# fetch: make OUT a sparse file of the remote GGUF size holding its header, the tensors matching REGEX, and for the
#        routed-expert tensors only the slabs of the comma-separated EXPERTS (for inkconvert verify).
import os, re, struct, subprocess, sys
BLK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 6: (32, 22), 12: (256, 144), 14: (256, 210), 200: (32, 18), 201: (32, 34)}
def parse(buf):
    o = [0]
    def rd(fmt):
        v = struct.unpack_from("<" + fmt, buf, o[0]); o[0] += struct.calcsize("<" + fmt); return v[0]
    def rstr():
        n = rd("Q"); s = buf[o[0]:o[0] + n].decode("utf-8", "replace"); o[0] += n; return s
    SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def rval(t):
        if t == 8: return rstr()
        if t == 9:
            et = rd("I"); n = rd("Q"); return [rval(et) for _ in range(n)]
        return rd(SZ[t])
    assert buf[:4] == b"GGUF"; o[0] = 4
    ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
    kv = {}
    for _ in range(nkv):
        k = rstr(); t = rd("I"); kv[k] = rval(t) if not (t == 9 and k.startswith("tokenizer")) else rval(t)
    ts = []
    for _ in range(nt):
        name = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q")
        ts.append((name, ty, dims, off))
    al = kv.get("general.alignment", 32)
    data = (o[0] + al - 1) // al * al
    return ts, data
def size(ty, dims):
    n = 1
    for d in dims: n *= d
    b, s = BLK[ty]; return n // b * s
def get(url, a, b):
    return subprocess.run(["curl", "-sSL", "--retry", "5", "-r", f"{a}-{b}", url], check=True, capture_output=True).stdout
if sys.argv[1] == "list":
    buf = open(sys.argv[2], "rb").read(64 << 20)
    ts, data = parse(buf)
    for name, ty, dims, off in ts:
        print(name, ty, "x".join(map(str, dims)), data + off, size(ty, dims) if ty in BLK else "?")
    sys.exit(0)
url, out, rx = sys.argv[2], sys.argv[3], re.compile(sys.argv[4])
experts = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else []
total = int(subprocess.run(["curl", "-sIL", url], check=True, capture_output=True, text=True).stdout.lower().split("x-linked-size:")[1].split()[0])
head = get(url, 0, (64 << 20) - 1)
ts, data = parse(head)
with open(out, "wb") as f:
    f.truncate(total); f.seek(0); f.write(head[:data])
    got = 0
    for name, ty, dims, off in ts:
        sz = size(ty, dims); a = data + off
        if rx.search(name):
            f.seek(a); f.write(get(url, a, a + sz - 1)); got += sz
        elif experts and re.search(r"ffn_(gate_up|down)_exps\.weight$", name):
            slab = sz // dims[2]
            for e in experts:
                f.seek(a + e * slab); f.write(get(url, a + e * slab, a + (e + 1) * slab - 1)); got += slab
    print(f"{out}: {total} bytes logical, {got} fetched, {len(ts)} tensors", file=sys.stderr)
