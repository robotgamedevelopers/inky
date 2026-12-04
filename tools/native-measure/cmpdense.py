# cmpdense.py A.gguf B.gguf REGEX: are the tensors matching REGEX byte-identical in A and B?
import re, subprocess, sys, hashlib
def lst(p):
    out = subprocess.run([sys.executable, "-I", sys.argv[0].replace("cmpdense.py", "gguf_sparse.py"), "list", p], capture_output=True, text=True, check=True).stdout
    return {l.split()[0]: l.split() for l in out.splitlines()}
a, b, rx = lst(sys.argv[1]), lst(sys.argv[2]), re.compile(sys.argv[3])
fa, fb = open(sys.argv[1], "rb"), open(sys.argv[2], "rb")
same = diff = 0
for n, ra in a.items():
    if not rx.search(n) or n not in b: continue
    rb = b[n]
    if ra[1] != rb[1] or ra[2] != rb[2]:
        print("type/shape differ", n, ra[1:3], rb[1:3]); diff += 1; continue
    fa.seek(int(ra[3])); fb.seek(int(rb[3])); sz = int(ra[4])
    if fa.read(sz) == fb.read(sz): same += 1
    else: diff += 1; print("bytes differ", n, ra[1])
print("identical", same, "different", diff)
