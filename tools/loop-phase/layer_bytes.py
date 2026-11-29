import sys, struct, collections, os
sys.path.insert(0, sys.argv[1])
import gguf_dump as G
p = sys.argv[2]
with open(p,'rb') as f:
    assert f.read(4)==b'GGUF'; ver=G.rd(f,'I'); nt=G.rd(f,'Q'); nkv=G.rd(f,'Q')
    for _ in range(nkv):
        k=G.rstr(f); t=G.rd(f,'I'); G.rval(f,t)
    ts=[]
    for _ in range(nt):
        name=G.rstr(f); nd=G.rd(f,'I'); dims=[G.rd(f,'Q') for _ in range(nd)]; ty=G.rd(f,'I'); off=G.rd(f,'Q')
        ts.append((off,name,dims,ty))
ts.sort()
size=os.path.getsize(p)
# data start unknown: use differences between offsets
by={}
for i,(off,name,dims,ty) in enumerate(ts):
    nxt = ts[i+1][0] if i+1<len(ts) else None
    by[name]=(nxt-off if nxt else None, dims, G.GT.get(ty,ty))
lay=collections.defaultdict(lambda: collections.Counter())
for name,(b,dims,ty) in by.items():
    if b is None: continue
    if name.startswith('blk.'):
        L=int(name.split('.')[1]); key=name.split('.',2)[2]
        lay[L][key]+=b
for L in sorted(lay):
    c=lay[L]
    exp=c['ffn_gate_up_exps.weight']+c['ffn_down_exps.weight']
    dense=sum(v for k,v in c.items() if 'exps' not in k)
    print(L, 'experts_total_MiB %.1f per_expert_KiB %.1f dense_MiB %.2f'%(exp/2**20, exp/128/1024, dense/2**20),
          {k:round(v/2**20,2) for k,v in c.items() if v>2**18 and 'exps' not in k})
for k in ['output.weight','token_embd.weight']:
    print(k, by[k][0]/2**20 if by[k][0] else None, by[k][2])
