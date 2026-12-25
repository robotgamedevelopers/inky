#include <metal_stdlib>
using namespace metal;
#define ITER 256
// OPS per loop: S streams x 16 repeats
#define K(name, T, INIT, EXPR) kernel void name(device uint*O[[buffer(0)]],constant uint&c0[[buffer(1)]],constant uint*tab[[buffer(2)]],uint id[[thread_position_in_grid]]){ \
 T a=T(INIT),b=T(INIT)+T(1),c=T(INIT)+T(2),d=T(INIT)+T(3); const T k=T(c0), k2=T(c0+2); \
 for(uint i=0;i<ITER;i++){ R4(EXPR) } O[id&1023]=uint(a)^uint(b)^uint(c)^uint(d); }
#define ONE(EXPR) { T_X=a; }
#define R4(E) E(a) E(b) E(c) E(d) E(a) E(b) E(c) E(d) E(a) E(b) E(c) E(d) E(a) E(b) E(c) E(d)
#define FMA(x) x=fma(x,k,k2);
#define ADD(x) x=x+k;                 // folded? k constant: x+k repeated -> guard with xor
#define ADDX(x) x=(x+k)^k2;
#define SHX(x) x=(x>>3)^k;            // shift then xor
#define SHA(x) x=(x<<5)+k;
#define SHSELF(x) x=x^(x>>7);
#define MUL(x) x=x*k+k2;
#define MULX(x) x=(x*k)^k2;
#define AND(x) x=(x&k)+k2;
#define ROT(x) x=rotate(x,x&31u)+k;
#define M24(x) x=mad24(x,k,k2);
K(fma32,float,id,FMA) K(fma16,half,id&7,FMA)
K(add_xor32,uint,id,ADDX) K(add_xor16,ushort,id,ADDX)
K(shr_xor32,uint,id,SHX) K(shr_xor16,ushort,id,SHX) K(shl_add32,uint,id,SHA) K(self_xsh32,uint,id,SHSELF) K(self_xsh16,ushort,id,SHSELF)
K(mul_add32,uint,id,MUL) K(mul_add16,ushort,id,MUL) K(mul_xor16,ushort,id,MULX) K(mad24,uint,id,M24) K(rot32,uint,id,ROT)
// hash in several forms, 16 per loop
inline ushort h16(ushort x){x^=x>>8;x*=ushort(0x88b5);x^=x>>7;x*=ushort(0xdb2d);x^=x>>9;return x;}
inline uint h32(uint x){x^=x>>8;x=(x*0x88b5u)&0xffffu;x^=x>>7;x=(x*0xdb2du)&0xffffu;x^=x>>9;return x;}
inline uint h32b(uint x){x^=x>>8;x=x*0x88b5u;x^=extract_bits(x,7,9);x=x*0xdb2du;return x^extract_bits(x,9,7);}
inline uint h24(uint x){x^=x>>8;x=mul24(x,0x88b5u);x^=extract_bits(x,7,9);x=mul24(x&0xffffu,0xdb2du);return x^extract_bits(x,9,7);}
#define H16(x) x=h16(x)+k;
#define H32(x) x=(h32(x)+k)&0xffffu;
#define H32B(x) x=(h32b(x)+k)&0xffffu;
#define H24(x) x=(h24(x)+k)&0xffffu;
K(hash16,ushort,id,H16) K(hash32,uint,id,H32) K(hash32b,uint,id,H32B) K(hash24,uint,id,H24)
// table: 16 lookups per loop, 4 dependent chains
#define TB(x) x=tab[(x)&mask]+k;
#define KT(name,SPACE,N) kernel void name(device uint*O[[buffer(0)]],constant uint&c0[[buffer(1)]],SPACE uint*tab[[buffer(2)]],uint id[[thread_position_in_grid]]){ \
 const uint mask=N-1,k=c0;uint a=id*77,b=id*131+5,c=id*17+9,d=id*911+3;for(uint i=0;i<ITER;i++){R4(TB)}O[id&1023]=a^b^c^d;}
KT(tab_const_4K,constant,1024) KT(tab_const_16K,constant,4096) KT(tab_const_64K,constant,16384) KT(tab_dev_4K,device const,1024) KT(tab_dev_16K,device const,4096)
#define KG(name,N) kernel void name(device uint*O[[buffer(0)]],constant uint&c0[[buffer(1)]],constant uint*src[[buffer(2)]],uint id[[thread_position_in_grid]],uint l[[thread_index_in_threadgroup]]){ \
 threadgroup uint tab[N];for(uint i=l;i<N;i+=32)tab[i]=src[i];threadgroup_barrier(mem_flags::mem_threadgroup); \
 const uint mask=N-1,k=c0;uint a=id*77,b=id*131+5,c=id*17+9,d=id*911+3;for(uint i=0;i<ITER*4;i++){R4(TB)}O[id&1023]=a^b^c^d;}
KG(tab_tg_4K,1024) KG(tab_tg_16K,4096)
// sign step: old and new
inline uint s_old(uint y,uint h){uint one=((h&15u)*0x00204081u)&0x01010101u;uint z=y^(one*0xFFu);return((z&0x7F7F7F7Fu)+one)^(z&0x80808080u);}
inline uint s_new(uint u,uint h){uint b=h&15u;b|=b<<14;b|=b<<7;uint one=b&0x01010101u;return((u^((one<<8)-one))+one)^0x80808080u;}
#define SO(x) x=s_old(x,x>>10)+k;
#define SN(x) x=s_new(x,x>>10)+k;
K(sign_old,uint,id,SO) K(sign_new,uint,id,SN)
