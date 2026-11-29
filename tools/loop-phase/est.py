MiB=2**20
exp_kib={L:5670.0 for L in range(24)}
for L in [6,7,9,10,12,13,15,16,18,19,21,22]: exp_kib[L]=4698.0
dense={0:16.34,1:16.34,2:16.34,3:15.76,4:15.76,5:16.46,18:15.76,19:15.76,20:16.34,21:16.34,22:16.34,23:16.45}
for L in range(6,18): dense[L]={8:25.38,11:25.49,14:25.38,17:25.49}.get(L,24.80)
ctrl_f32=8.96  # loop ctrl weights in GGUF (f32), only read on passes>0
router_f32=1.12 # ffn_gate_inp f32 in GGUF, bf16 (0.56) in the param buffer
def D(R): return 128*(1-(120/128)**R)
def step(R, passes_for=lambda L: 3 if 6<=L<18 else 1):
    w_exp=w_dense=0
    for L in range(24):
        n=passes_for(L)
        w_exp+= n*D(R)*exp_kib[L]*1024
        d=(dense[L]-router_f32+0.56)
        if 6<=L<18: d-=ctrl_f32  # dense[] above included ctrl f32
        w_dense+= n*d*MiB
        if 6<=L<18: w_dense+=(n-1)*(ctrl_f32/2)*MiB  # ctrl bf16? upper: f32
    head=362.33*MiB
    return w_exp,w_dense,head
for R in [1,8,16,32,64]:
    a,b,c=step(R)
    print(R,'D=%.1f'%D(R),'experts %.2f GB dense %.2f GB head %.2f GB total %.2f GB'%(a/1e9,b/1e9,c/1e9,(a+b+c)/1e9))
# KV per lane per step at ctx
def kv(ctx, lanes):
    full=144*540672 if ctx>65536 else (ctx/64)*540672
    sketch=(ctx/64)*17408 if ctx>65536 else 0
    win=16*2703360
    cs=48*(2*8*128+2*2304)*3*4*2  # read+write conv state
    return lanes*full, lanes*sketch, lanes*win, lanes*cs
for ctx in [131072,262144]:
    f,s,w,cs=kv(ctx,32)
    print(ctx,'full %.2f sketch %.2f win %.2f cs %.2f total %.2f GB'%(f/1e9,s/1e9,w/1e9,cs/1e9,(f+s+w+cs)/1e9))
