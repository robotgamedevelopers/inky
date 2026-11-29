import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'est.py')).read().split('for R in')[0])
def per_token(N, G):
    # G phase groups of N/G lanes; loop-pass dispatches carry N rows; prelude/coda/head carry N/G rows
    r=N/G
    exp=0; dense=0
    for L in range(24):
        if 6<=L<18:
            exp+=3*D(N)*exp_kib[L]*1024/N; dense+=(3*dense_f(L)+2*(ctrl_f32/2)*MiB)/N
        else:
            exp+=D(r)*exp_kib[L]*1024/r; dense+=dense_f(L)/r
    head=362.33*MiB/r
    return exp,dense,head
def dense_f(L):
    d=(dense[L]-router_f32+0.56)
    if 6<=L<18: d-=ctrl_f32
    return d*MiB
for N in [1,4,8,16,32]:
    for G in [1,3]:
        if N<G: continue
        e,d,h=per_token(N,G)
        print(N,G,'per-token: experts %.3f dense %.3f head %.3f total %.3f GB'%(e/1e9,d/1e9,h/1e9,(e+d+h)/1e9))
