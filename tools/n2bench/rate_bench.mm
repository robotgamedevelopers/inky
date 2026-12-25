// Micro-benchmark: Inky's expert kernels against the packed ones. clang++ -O2 -std=c++20 -fobjc-arc bench.mm -framework Metal -framework Foundation
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <vector>
#include <array>
#include <string>
#include <random>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <functional>
#include <fstream>
#include <sstream>
using namespace std; typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8;
static const u32 E=2304,FF=1152,NX=128;
struct G{u32 w_lo,w_hi,expert_bytes,row_bytes,wtype,nrows,K,xh_off,tiles_off,ntiles_off,out_off,ldo,situ,aw_off;float beta,lbeta;u32 gs_lo,gs_hi,pad0,pad1;};
struct N{G g;u32 meta_lo,meta_hi,al_lo,al_hi,pay_lo,pay_hi,which,pad;};
static string rd(const char*p){NSString*s=[NSString stringWithContentsOfFile:@(p) encoding:NSUTF8StringEncoding error:nil];if(!s){fprintf(stderr,"no %s\n",p);exit(1);}return s.UTF8String;}
static id<MTLDevice> dev;static id<MTLCommandQueue> q;static id<MTLLibrary> lib;
static id<MTLComputePipelineState> pso(const string&n){NSError*e=nil;id f=[lib newFunctionWithName:@(n.c_str())];if(!f){fprintf(stderr,"missing %s\n",n.c_str());exit(1);}
 id p=[dev newComputePipelineStateWithFunction:f error:&e];if(!p){fprintf(stderr,"%s: %s\n",n.c_str(),e.localizedDescription.UTF8String);exit(1);}return p;}
int main(int ac,char**av){@autoreleasepool{
 string dir=ac>1?av[1]:"inky/src/";int NL=ac>2?atoi(av[2]):12,REP=ac>3?atoi(av[3]):15;
 dev=MTLCreateSystemDefaultDevice();q=[dev newCommandQueue];
 string src=string("#define N2_FLOOR 1\n")+rd((dir+"kernels.metal").c_str())+"\n"+rd((dir+"prefill.metal").c_str())+"\n"+rd((dir+"n2_trellis.metal").c_str());
 MTLCompileOptions*o=[MTLCompileOptions new];o.mathMode=MTLMathModeSafe;o.languageVersion=MTLLanguageVersion4_0;NSError*err=nil;
 lib=[dev newLibraryWithSource:@(src.c_str()) options:o error:&err];if(!lib){fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);return 1;}
 printf("%s, %d layers, %d reps\n",dev.name.UTF8String,NL,REP);
 mt19937 rng(7);
 // weights: Q4_K gate/up + Q5_0 down as Inky holds them; packed experts with the file's mix of rates
 const u64 guB=(u64)E*1296,dnB=(u64)E*(FF/32*22),q4L=NX*(guB+dnB);
 vector<u64> gOff(NL),dOff(NL),mOff(NL),alOff(NL),payG(NL),payD(NL);u64 n2=0;vector<u32> meta(NL*NX*4);
 for(int l=0;l<NL;l++){u64 a=0,b=0;for(u32 e=0;e<NX;e++){auto pick=[&](const int*w){int t=0;for(int i=0;i<5;i++)t+=w[i];int x=rng()%t;for(int i=0;i<5;i++){if(x<w[i])return 4+i;x-=w[i];}return 8;};
   static const int wg[5]={51,22,24,20,11},wd[5]={74,12,13,12,17};u32 rg=pick(wg),rd=pick(wd);if(getenv("RATE"))rg=rd=atoi(getenv("RATE"));u32*m=&meta[(l*NX+e)*4];m[0]=rg;m[1]=rd;m[2]=a;m[3]=b;a+=(u64)E*72*rg;b+=(u64)E*36*rd;}
   payG[l]=n2;n2+=a;payD[l]=n2;n2+=b;n2=(n2+255)&~255ull;mOff[l]=n2;n2+=NX*16;alOff[l]=n2;n2+=2*NX*E*2;n2=(n2+16383)&~16383ull;}
 id<MTLBuffer> WQ=[dev newBufferWithLength:q4L*NL options:0],WN=[dev newBufferWithLength:n2+64 options:0];
 {u64*p=(u64*)WQ.contents;u64 x=88172645463325252ull;for(u64 i=0;i<q4L*NL/8;i++){x^=x<<13;x^=x>>7;x^=x<<17;p[i]=x;}
  u64*r=(u64*)WN.contents;for(u64 i=0;i<n2/8;i++){x^=x<<13;x^=x>>7;x^=x<<17;r[i]=x;}
  // sane scales so nothing is inf/nan
  for(int l=0;l<NL;l++){u8*b=(u8*)WQ.contents+l*q4L;for(u64 i=0;i<NX*guB;i+=144)*(u32*)(b+i)=0x10001000;for(u64 i=0;i<NX*dnB;i+=22)*(uint16_t*)(b+NX*guB+i)=0x1400;
   memcpy((u8*)WN.contents+mOff[l],&meta[l*NX*4],NX*16);__fp16*al=(__fp16*)((u8*)WN.contents+alOff[l]);for(u32 i=0;i<2*NX*E;i++)al[i]=0.01f+(i%97)*1e-4f;}}
 // re-laid copy: one unit group per run of 9 steps
 vector<u32> metaR(NL*NX*4);vector<u64> pG(NL),pD(NL),mO(NL),aO(NL);u64 nr=0;auto UU=[](u32 r){return (8*r+31)/16;};
 for(int l=0;l<NL;l++){u64 a=0,c=0;for(u32 e=0;e<NX;e++){u32*m=&meta[(l*NX+e)*4],*z=&metaR[(l*NX+e)*4];z[0]=m[0];z[1]=m[1];z[2]=a;z[3]=c;a+=(u64)E*64*UU(m[0])*2;c+=(u64)E*32*UU(m[1])*2;}
  pG[l]=nr;nr+=a;pD[l]=nr;nr+=c;nr=(nr+255)&~255ull;mO[l]=nr;nr+=NX*16;aO[l]=nr;nr+=2*NX*E*2;nr=(nr+16383)&~16383ull;}
 id<MTLBuffer> WR=[dev newBufferWithLength:nr+64 options:0];{u64*r=(u64*)WR.contents,x=99991;for(u64 i=0;i<nr/8;i++){x^=x<<13;x^=x>>7;x^=x<<17;r[i]=x;}
  for(int l=0;l<NL;l++){memcpy((u8*)WR.contents+mO[l],&metaR[l*NX*4],NX*16);memcpy((u8*)WR.contents+aO[l],(u8*)WN.contents+alOff[l],2*NX*E*2);}}
 printf("re-laid %.2f GB\n",nr/1e9);
 id<MTLBuffer> LUT=[dev newBufferWithLength:4096 options:0];{int8_t*p=(int8_t*)LUT.contents;normal_distribution<float> nd(0,32);for(int i=0;i<4096;i++)p[i]=max(-127.f,min(127.f,nd(rng)));}
 id<MTLBuffer> HL=[dev newBufferWithLength:4096*8 options:0];{int8_t*p=(int8_t*)LUT.contents;__fp16*h=(__fp16*)HL.contents;for(int i=0;i<4096;i++)for(int j=0;j<4;j++)h[i*4+j]=p[(i&1023)*4+((j+(i>>10))&3)];}
id<MTLBuffer> SN=[dev newBufferWithLength:16384 options:0];{int8_t*p=(int8_t*)LUT.contents,*h=(int8_t*)SN.contents;for(int i=0;i<4096;i++)for(int j=0;j<4;j++)h[i*4+j]=p[(i&1023)*4+((j+(i>>10))&3)];}
 id<MTLBuffer> C6=[dev newBufferWithLength:65536*4 options:0],H6=[dev newBufferWithLength:65536*8 options:0];{int8_t*p=(int8_t*)LUT.contents,*c=(int8_t*)C6.contents;__fp16*h=(__fp16*)H6.contents;for(u32 s=0;s<65536;s++){u32 sb=((s>>10)&3)|(((s>>14)&3)<<2);for(int j=0;j<4;j++){int v=p[(s&1023)*4+((j+((s>>12)&3))&3)];if(sb>>j&1)v=-v;c[s*4+j]=v;h[s*4+j]=v;}}}
 id<MTLBuffer> ST=[dev newBufferWithLength:65536*4 options:0];{int8_t*p=(int8_t*)LUT.contents,*o=(int8_t*)ST.contents;for(u32 s=0;s<65536;s++){u32 h=s;h^=h>>8;h=h*0x88b5&65535;h^=h>>7;h=h*0xdb2d&65535;h^=h>>9;for(int j=0;j<4;j++){int y=p[(h&1023)*4+((j+(h>>14))&3)];o[s*4+j]=(h>>(10+j)&1)?-y:y;}}}
 id<MTLBuffer> SB=[dev newBufferWithLength:16384 options:0];for(int i=0;i<16384;i++)((u8*)SB.contents)[i]=((u8*)SN.contents)[i]^128;
 printf("weights: Q4 %.2f GB, packed %.2f GB (%.2fx less)\n",q4L*NL/1e9,n2/1e9,double(q4L)*NL/n2);
 const u32 MAXT=24*8;u32 xh=0,act=xh+MAXT*E/2,yd=act+MAXT*FF/2,aw=yd+MAXT*E/2,ind=aw+MAXT,tlo=ind+16,asz=tlo+2*NL*NX*4+64;
 id<MTLBuffer> A=[dev newBufferWithLength:(u64)asz*4 options:0];id<MTLBuffer> X=[dev newBufferWithLength:(u64)NX*E*E*3/2+64 options:0];
 float*Af=(float*)A.contents;{__fp16*h=(__fp16*)(Af+xh);normal_distribution<float> nd(0,1);for(u32 i=0;i<MAXT*E;i++)h[i]=nd(rng);for(u32 i=0;i<MAXT;i++)Af[aw+i]=.125f;}
 vector<int> nt(NL);
 struct V{string name;bool n2;string gu,dn;int nsg;int mode;int rg=0,rd=0;};
 vector<V> vs={{"inky q4k/q5_0",0,"k_moe_dec_rg1_gu_q4k","k_moe_dec_rg1_dn_q5_0",1,0}};
 vs.push_back({"split a rate f4",1,"k_n2_one0_","k_n2_one0_",1,7,32,32});vs.push_back({"split low-reg f4",1,"k_n2_one1_","k_n2_one1_",1,7,32,32});vs.push_back({"split decode+write",1,"k_n2_one2_","k_n2_one2_",1,7});vs.push_back({"two groups K64",1,"k_n2_pc64_","k_n2_pc64_",2,7});vs.push_back({"two groups K128",1,"k_n2_pc128_","k_n2_pc128_",2,7});struct AT{int a,t;};for(AT z:vector<AT>{{8,3}}){int ap=z.a,tb=z.t;string k="k_n2_moe_"+to_string(ap)+"_"+to_string(tb);vs.push_back({string(ap==108?"decode+tgwrite f4 ":ap==101?"read only f4 ":ap==100?"decode only f4 ":ap?"tensor ":"plain ")+to_string(ap)+" tab"+to_string(tb),1,k+"_gu",k+"_dn",1,tb==3?6:tb?4:0,32,32});}
 auto blocks=[&](const V&v,bool gu)->u32{u32 r=gu?(v.rg?v.rg:8):(v.rd?v.rd:16);return (gu?FF:E)/r/v.nsg;};
 string only=ac>4?av[4]:"";if(only.size()){vector<V> k;for(auto&v:vs)if(v.name.find("inky")==0||v.name.find(only)!=string::npos)k.push_back(v);vs=k;}
 auto args=[&](const V&v,int l,bool gu){N n={};G&g=n.g;u64 w=l*q4L+(gu?0:NX*guB);g.w_lo=(u32)w;g.w_hi=w>>32;g.expert_bytes=gu?guB:dnB;g.row_bytes=gu?1296:FF/32*22;g.wtype=gu?12:6;g.nrows=E;g.K=gu?E:FF;g.xh_off=gu?xh:act;
  g.tiles_off=tlo+(l+(gu?0:NL))*NX*4;g.ntiles_off=ind+0;g.out_off=gu?act:yd;g.ldo=gu?FF:E;g.situ=gu;g.aw_off=aw;g.beta=4;g.lbeta=25;bool R=v.mode==1||v.mode==2;u64 p=R?(gu?pG[l]:pD[l]):(gu?payG[l]:payD[l]),mo=R?mO[l]:mOff[l],al=(R?aO[l]:alOff[l])+(gu?0:(u64)NX*E*2);
  n.meta_lo=(u32)mo;n.meta_hi=mo>>32;n.al_lo=(u32)al;n.al_hi=al>>32;n.pay_lo=(u32)p;n.pay_hi=p>>32;n.which=!gu;return n;};
 // correctness: one tile, packed gu and dn against plain loops on the CPU
 {const int8_t*lut=(int8_t*)LUT.contents;int relaid=0;auto dec=[&](int l,u32 e,bool gu,u32 row,vector<float>&w){
   {u32*m=&meta[(l*NX+e)*4];u32 K=gu?E:FF,r=m[!gu],nc=K/64;w.resize(K);const u8*p=(u8*)WN.contents+(gu?payG[l]:payD[l])+m[2+!gu]+(u64)(row/32)*nc*64*r;vector<u8> by;
    int pc[3]={r==8?16:8,r==5?2:(r==6||r==7)?4:0,r==7?2:0};
    for(u32 c=0;c<nc;c++){const u8*q=p+c*64*r;for(int n:pc){if(!n)continue;const u8*z=q+(row%32)*n;int ww=n>=4?4:2;for(int i=0;i<n;i+=ww)for(int k=0;k<ww;k++)by.push_back(z[i+ww-1-k]);q+=32*n;}}
    for(u32 s=0;s<K/576;s++){const u8*q=by.data()+s*18*r;u32 st=q[18*r-2]<<8|q[18*r-1],bit=0;for(u32 t=0;t<144;t++){for(u32 k=0;k<r;k++,bit++)st=(st<<1|((q[bit>>3]>>(7-(bit&7)))&1))&65535;
      u32 h=st;h^=h>>8;h=h*0x88b5&65535;h^=h>>7;h=h*0xdb2d&65535;h^=h>>9;for(int j=0;j<4;j++){int y=lut[(h&1023)*4+((j+(h>>14))&3)];w[s*576+t*4+j]=(h>>(10+j)&1)?-y:y;}}}return;}
   if(relaid){u32*m=&metaR[(l*NX+e)*4];u32 K=gu?E:FF,r=m[!gu],U=UU(r);const uint16_t*p=(uint16_t*)((u8*)WR.contents+(gu?pG[l]:pD[l])+m[2+!gu]+(u64)row*(K/36*U*2));w.resize(K);
    for(u32 t=0;t<K/4;t++){const uint16_t*c=relaid==2?p-(u64)row*(K/36*U)+((u64)(row/32)*32*(K/36)+t/9*32+row%32)*U:p+t/9*U;u32 s=0;for(u32 b=0;b<16;b++){u32 i=t%9*r+b;s=s<<1|((c[i>>4]>>(15-(i&15)))&1);}
     u32 sb=((s>>10)&3)|(((s>>14)&3)<<2);for(int j=0;j<4;j++){int y=lut[(s&1023)*4+((j+((s>>12)&3))&3)];w[t*4+j]=(sb>>j&1)?-y:y;}}return;}u32*m=&meta[(l*NX+e)*4];u32 K=gu?E:FF,r=m[!gu];const u8*p=(u8*)WN.contents+(gu?payG[l]:payD[l])+m[2+!gu]+(u64)row*(K/32*r);w.resize(K);
   for(u32 t=0;t<K/4;t++){u32 s=0;for(u32 b=0;b<17;b++){u32 i=t*r+b;s|=((p[i>>3]>>(i&7))&1)<<b;}int y[4],z[4];s&=65535;for(int j=0;j<4;j++)y[j]=lut[(s&1023)*4+((j+((s>>12)&3))&3)];for(int j=0;j<4;j++)z[j]=y[(j+((s>>16)&1)*2)&3];
    u32 sb=((s>>10)&3)|(((s>>14)&3)<<2);for(int j=0;j<4;j++)w[t*4+j]=(sb>>j&1)?-z[j]:z[j];}};
  u32*tl=(u32*)(Af+tlo);tl[0]=5;tl[1]=0;tl[2]=3;tl[3]=0;memcpy(tl+NL*NX*4,tl,16);((u32*)(Af+ind))[0]=1;__fp16*x=(__fp16*)(Af+xh);
  for(auto&v:vs)if(v.n2&&v.mode!=7&&v.mode!=9&&v.name.find("tab9")==string::npos&&v.name.find("f4")==string::npos){relaid=v.mode;for(int gu=1;gu>=0;gu--){auto cb=[q commandBuffer];auto en=[cb computeCommandEncoder];[en setBuffer:(v.mode==1||v.mode==2)?WR:WN offset:0 atIndex:0];[en setBuffer:A offset:0 atIndex:2];[en setBuffer:(v.mode==6||v.mode==7)?SB:v.mode==5?ST:v.mode==4?SN:LUT offset:0 atIndex:3];[en setBuffer:v.name.find("tab6")!=string::npos?SN:HL offset:0 atIndex:4];[en setBuffer:C6 offset:0 atIndex:6];[en setBuffer:H6 offset:0 atIndex:7];N n=args(v,0,gu);if(!gu)n.g.xh_off=xh;
    [en setBytes:&n length:sizeof n atIndex:5];[en setComputePipelineState:pso(gu?v.gu:v.dn)];[en dispatchThreadgroups:MTLSizeMake(blocks(v,gu),1,1) threadsPerThreadgroup:MTLSizeMake(32*v.nsg,1,1)];[en endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted){printf("GPU error %s\n",cb.error.localizedDescription.UTF8String);return 1;}
    __fp16*out=(__fp16*)(Af+(gu?act:yd));const __fp16*al=(__fp16*)((u8*)WN.contents+alOff[0]+(gu?0:(u64)NX*E*2))+5*E;double e2=0,s2=0;vector<float> w,w2;u32 K=gu?E:FF;
    for(u32 r=0;r<(gu?FF:E);r+=7){dec(0,5,gu,r,w);if(gu)dec(0,5,gu,FF+r,w2);for(u32 t=0;t<3;t++){double a=0,b=0;for(u32 k=0;k<K;k++){a+=w[k]*x[t*K+k];if(gu)b+=w2[k]*x[t*K+k];}a*=al[r]/32.;double y=a;if(gu){b*=al[FF+r]/32.;y=.125*4*tanh(a/4)/(1+exp(-a))*25*tanh(b/25);}
      double d=out[t*(gu?FF:E)+r]-y;e2+=d*d;s2+=y*y;}}
    printf("  %-18s %s relative error against the CPU %.2e\n",v.name.c_str(),gu?"gate/up":"down   ",sqrt(e2/s2));}}
 }
 if(FILE*f=fopen("gold-experts.bin","rb")){id<MTLBuffer> T=[dev newBufferWithLength:4096 options:0];fread(T.contents,1,4096,f);u32 h[4];while(fread(h,4,4,f)==4){u32 K=h[2];id<MTLBuffer> P=[dev newBufferWithLength:h[3]+4096 options:0],O=[dev newBufferWithLength:(u64)E*K options:0];u32*m=(u32*)P.contents;m[0]=m[1]=h[1];m[2]=m[3]=0;
   fread((u8*)P.contents+1024,1,h[3],f);vector<int8_t> w((u64)E*K);fread(w.data(),1,w.size(),f);N n={};n.g.K=K;n.pay_lo=1024;n.which=h[0];auto cb=[q commandBuffer];auto en=[cb computeCommandEncoder];[en setComputePipelineState:pso("k_n2_unpack")];
   [en setBuffer:P offset:0 atIndex:0];[en setBuffer:T offset:0 atIndex:3];[en setBuffer:O offset:0 atIndex:4];[en setBytes:&n length:sizeof n atIndex:5];[en dispatchThreadgroups:MTLSizeMake(72,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[en endEncoding];[cb commit];[cb waitUntilCompleted];
   long bad=0;int8_t*o=(int8_t*)O.contents;for(u64 i=0;i<w.size();i++)bad+=o[i]!=w[i];printf("  real expert, %s rate %u: %ld of %zu weights differ\n",h[0]?"down":"gate/up",h[1],bad,w.size());}fclose(f);}
 if(!REP)return 0;
 ifstream rf("routes24.txt");for(int lanes:{8,24}){long tiles=0;vector<string> ls;{ifstream f("routes24.txt");string s;while(getline(f,s))if(atoi(s.c_str())==lanes)ls.push_back(s);}for(int l=0;l<NL;l++){vector<vector<int>> by(NX);if(ls.size()){istringstream is(ls[(6+l)%ls.size()]);int a,n;is>>a>>n;string p;while(is>>p){int e=atoi(p.c_str()),c=atoi(p.c_str()+p.find(':')+1);while(c--)by[e].push_back(0);}}else for(int t=0;t<lanes;t++){vector<int> p(NX);iota(p.begin(),p.end(),0);for(int i=0;i<8;i++){swap(p[i],p[i+rng()%(NX-i)]);by[p[i]].push_back(t);}}
   u32*tl=(u32*)(Af+tlo)+l*NX*4;int n=0,as=0;for(u32 e=0;e<NX;e++)if(by[e].size()){tl[n*4]=getenv("HOT")?0:e;tl[n*4+1]=as;tl[n*4+2]=by[e].size();as+=by[e].size();n++;}{u32*t2=(u32*)(Af+tlo)+(NL+l)*NX*4;memcpy(t2,tl,n*16);if(getenv("SORT"))for(int w=0;w<2;w++){u32*z=w?t2:tl;vector<array<u32,4>> v(n);memcpy(v.data(),z,n*16);stable_sort(v.begin(),v.end(),[&](auto&x,auto&y){return meta[(l*NX+x[0])*4+w]>meta[(l*NX+y[0])*4+w];});memcpy(z,v.data(),n*16);}}
   nt[l]=n;tiles+=n;}
  ((u32*)(Af+ind))[0]=NX;double base=0;printf("%d lanes: %.1f experts a layer\n",lanes,double(tiles)/NL);
  auto run=[&](const V&v,int part){if(v.mode==7){id<MTLComputePipelineState> ps[2][9];for(int gu=0;gu<2;gu++)for(int r=4;r<9;r++){ps[gu][r]=pso(v.gu+to_string(r)+(gu?"_gu":"_dn"));if(0)printf("   rate %d %s max threads %lu\n",r,gu?"gu":"dn",(unsigned long)ps[gu][r].maxTotalThreadsPerThreadgroup);}
   vector<double> ts;for(int rep=0;rep<REP+3;rep++){auto cb=[q commandBuffer];auto en=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];[en setBuffer:WN offset:0 atIndex:0];[en setBuffer:A offset:0 atIndex:2];[en setBuffer:SB offset:0 atIndex:3];
    for(int l=0;l<NL;l++)for(int gu=1;gu>=0;gu--){if(!(part>>gu&1))continue;u32*z=(u32*)(Af+tlo)+(l+(gu?0:NL))*NX*4;[en memoryBarrierWithScope:MTLBarrierScopeBuffers];
     for(int s=0;s<nt[l];){u32 r=meta[(l*NX+z[s*4])*4+!gu];int t=s;while(t<nt[l]&&meta[(l*NX+z[t*4])*4+!gu]==r)t++;N n=args(v,l,gu);n.g.tiles_off+=s*4;[en setBytes:&n length:sizeof n atIndex:5];[en setComputePipelineState:ps[gu][r]];[en dispatchThreadgroups:MTLSizeMake(gu?36:72,t-s,1) threadsPerThreadgroup:MTLSizeMake(32*v.nsg,1,1)];s=t;}}
    [en endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted){printf("GPU error\n");exit(1);}if(rep>=3)ts.push_back(cb.GPUEndTime-cb.GPUStartTime);}
   sort(ts.begin(),ts.end());return ts[ts.size()/8]/NL*1e6;}auto pg=pso(v.gu),pd=pso(v.dn);vector<double> ts;for(int r=0;r<REP+3;r++){auto cb=[q commandBuffer];auto en=[cb computeCommandEncoder];[en setBuffer:(v.mode==1||v.mode==2)?WR:v.n2?WN:WQ offset:0 atIndex:0];[en setBuffer:A offset:0 atIndex:2];if(v.n2){[en setBuffer:(v.mode==6||v.mode==7)?SB:v.mode==5?ST:v.mode==4?SN:LUT offset:0 atIndex:3];[en setBuffer:v.name.find("tab6")!=string::npos?SN:HL offset:0 atIndex:4];[en setBuffer:C6 offset:0 atIndex:6];[en setBuffer:H6 offset:0 atIndex:7];}
    for(int l=0;l<NL;l++)for(int gu=1;gu>=0;gu--){if(!(part>>gu&1))continue;N n=args(v,getenv("HOT")?0:l,gu);if(getenv("HOT"))n.g.tiles_off=tlo+(l+(gu?0:NL))*NX*4;if(v.n2)[en setBytes:&n length:sizeof n atIndex:5];else [en setBytes:&n.g length:sizeof(G) atIndex:5];[en setComputePipelineState:gu?pg:pd];
      [en dispatchThreadgroups:MTLSizeMake(blocks(v,gu),nt[l],1) threadsPerThreadgroup:MTLSizeMake(32*v.nsg,1,1)];}
    [en endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted){printf("GPU error\n");exit(1);}if(r>=3)ts.push_back(cb.GPUEndTime-cb.GPUStartTime);}
    sort(ts.begin(),ts.end());return ts[ts.size()/8]/NL*1e6;};
  for(auto&v:vs){double t=run(v,3),g=run(v,2),d=run(v,1);if(v.n2&&(v.name.find("split")==0||v.name.find("two")==0)&&v.name.find("decode")==string::npos){
   // last layer's outputs against the checked general kernel; the token order in the list is shared, so rows compare directly
   u64 no=MAXT*(u64)(FF+E);vector<__fp16> got(no);__fp16*o=(__fp16*)(Af+act);double e2=0,s2=0;memset(o,0,no*2);run(v,3);memcpy(got.data(),o,no*2);const V*gk=0;for(auto&w:vs)if(w.name.find("tensor 8")==0)gk=&w;memset(o,0,no*2);run(*gk,3);u64 nz=0;for(u64 i=0;i<no;i++){double x=got[i]-o[i];e2+=x*x;s2+=(double)o[i]*o[i];nz+=o[i]!=0;}printf("    against the checked kernel: relative difference %.2e over %llu values\n",sqrt(e2/s2),(unsigned long long)nz);}if(!base)base=t;double by=0;for(int l=0;l<NL;l++){u32*tl=(u32*)(Af+tlo)+l*NX*4;for(int i=0;i<nt[l];i++){u32*m=&meta[(l*NX+tl[i*4])*4];by+=v.n2?(double)E*(72*m[0]+36*m[1]):double(guB+dnB);}}by/=NL;
   printf("  %-18s %8.1f us a layer (gu %.1f, dn %.1f)  %5.2fx  reads %6.1f MB, %5.0f GB/s, %5.0f G weights/s\n",v.name.c_str(),t,g,d,base/t,by/1e6,by/t/1e3,double(tiles)/NL*E*FF*3/t/1e3);printf("      slots a group: %.1f\n",4437e9/(double(tiles)/NL*E*FF*3/4/(t*1e-6)));}
 }
}return 0;}
