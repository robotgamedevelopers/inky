#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
int main(){@autoreleasepool{auto dev=MTLCreateSystemDefaultDevice();auto q=[dev newCommandQueue];NSError*e=nil;MTLCompileOptions*o=[MTLCompileOptions new];o.languageVersion=MTLLanguageVersion4_0;
auto lib=[dev newLibraryWithSource:[NSString stringWithContentsOfFile:@"alu/a.metal" encoding:4 error:nil] options:o error:&e];if(!lib){puts(e.localizedDescription.UTF8String);return 1;}
auto O=[dev newBufferWithLength:4096 options:0],T=[dev newBufferWithLength:65536 options:0];uint32_t*t=(uint32_t*)T.contents;for(int i=0;i<16384;i++)t[i]=arc4random();
printf("%s: G per second (all lanes), and slots each if 20 cores x 128 lanes x f, f from fma32\n",dev.name.UTF8String);double ref=0;
NSArray*ns=@[@"fma32",@"fma16",@"add_xor32",@"add_xor16",@"shr_xor32",@"shr_xor16",@"shl_add32",@"self_xsh32",@"self_xsh16",@"mul_add32",@"mul_add16",@"mul_xor16",@"mad24",@"rot32",@"hash16",@"hash32",@"hash32b",@"hash24",@"sign_old",@"sign_new",@"tab_const_4K",@"tab_const_16K",@"tab_const_64K",@"tab_dev_4K",@"tab_dev_16K",@"tab_tg_4K",@"tab_tg_16K"];
for(NSString*n in ns){id f=[lib newFunctionWithName:n];auto p=[dev newComputePipelineStateWithFunction:f error:&e];if(!p){printf("%s %s\n",n.UTF8String,e.localizedDescription.UTF8String);continue;}double best=1e9;uint32_t c=3;NSUInteger N=32*20*2048;bool tg=[n hasPrefix:@"tab_tg"];
for(int r=0;r<9;r++){auto cb=[q commandBuffer];auto en=[cb computeCommandEncoder];[en setComputePipelineState:p];[en setBuffer:O offset:0 atIndex:0];[en setBytes:&c length:4 atIndex:1];[en setBuffer:T offset:0 atIndex:2];[en dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[en endEncoding];[cb commit];[cb waitUntilCompleted];best=std::min(best,cb.GPUEndTime-cb.GPUStartTime);}
double g=(double)N*256*16*(tg?4:1)/best/1e9;if(!ref)ref=g;printf("%-14s %8.0f G/s  %5.2f slots  (max threads %lu)\n",n.UTF8String,g,ref/g,(unsigned long)p.maxTotalThreadsPerThreadgroup);}
}}
