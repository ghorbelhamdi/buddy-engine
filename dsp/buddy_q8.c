// SPDX-License-Identifier: Apache-2.0
// FastRPC entry conventions from hexagon-qwen4. See licenses/hexagon-qwen4-MIT.txt.
#include "protocol.h"
#ifdef BUDDY_HVX_TEST
#include "../tests/hvx_emulation.h"
#else
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
#endif

static inline HVX_Vector broadcast(const void *p) {
    int32_t bits;
    __builtin_memcpy(&bits,p,4);
    return Q6_V_vsplat_R(bits);
}

// The 32 lanes own 32 output channels. No horizontal reduction or
// dequantized float weight matrix. Reuse weights across four prompt tokens.
static __attribute__((noinline)) void project_q8(const BuddyQ8Tile *w,const BuddyQ8Input *x,
                                                float *out,unsigned count) {
    for(unsigned row=0; row<BUDDY_Q8_ROWS; row+=32) {
        for(unsigned c=0;c<count;c+=4) {
            unsigned n=count-c<4 ? count-c : 4;
            HVX_Vector acc[4];
            for(unsigned i=0;i<4;i++) acc[i]=Q6_V_vzero();
            for(unsigned k=0;k<BUDDY_Q8_GROUPS;k++) {
                const BuddyQ8Tile *block=w+(row/32)*BUDDY_Q8_GROUPS+k;
                const HVX_Vector *codes=(const HVX_Vector *)(const void *)block->bytes;
                HVX_Vector scales=*(const HVX_Vector *)(const void *)block->scale;
                for(unsigned i=0;i<n;i++) {
                    const BuddyQ8Input *a=x+(c+i)*BUDDY_Q8_GROUPS+k;
                    HVX_Vector dot=Q6_V_vsplat_R(a->correction);
                    for(unsigned j=0;j<8;j++) {
                        HVX_Vector q=broadcast(a->bytes+j*4);
                        dot=Q6_Vw_vadd_VwVw(dot,Q6_Vw_vrmpy_VubVb(codes[j],q));
                    }
                    HVX_Vector scale=Q6_Vsf_vmpy_VsfVsf(scales,broadcast(&a->scale));
                    HVX_Vector value=Q6_Vsf_vmpy_VsfVsf(scale,Q6_Vsf_equals_Vw(dot));
                    acc[i]=Q6_Vsf_vadd_VsfVsf(acc[i],value);
                }
            }
            for(unsigned i=0;i<n;i++)
                *(HVX_Vector *)(void *)(out+(c+i)*BUDDY_Q8_ROWS+row)=acc[i];
        }
    }
}

__attribute__((visibility("default")))
int buddy_q8_skel_handle_invoke(uint64_t handle,uint32_t sc,BuddyRpcArg *args) {
    const unsigned method=(sc>>24)&31;
    if(method==0) {
        unsigned index=((sc>>16)&255)+((sc>>8)&255)+((sc>>4)&15);
        if(!args || (sc&15)!=1) return -1;
        args[index].handle=0x42513801u;
        return 0;
    }
    if(method==1) return 0;
    if(handle!=0x42513801u || sc!=BUDDY_Q8_METHOD || !args) return -2;
    for(int i=0;i<3;i++)
        if(!args[i].buffer.ptr || ((uintptr_t)args[i].buffer.ptr&127u)) return -3;
    const size_t column=sizeof(BuddyQ8Input)*BUDDY_Q8_GROUPS;
    size_t count=args[1].buffer.len/column;
    if(!count || count>BUDDY_Q8_MAX_BATCH || args[1].buffer.len!=count*column ||
       args[0].buffer.len!=sizeof(BuddyQ8Tile)*(BUDDY_Q8_ROWS/32)*BUDDY_Q8_GROUPS ||
       args[2].buffer.len!=sizeof(float)*count*BUDDY_Q8_ROWS) return -4;
#ifndef BUDDY_HVX_TEST
    if(!qurt_hvx_lock || !qurt_hvx_unlock || qurt_hvx_lock(2)!=0) return -5;
#endif
    project_q8((const BuddyQ8Tile *)args[0].buffer.ptr,(const BuddyQ8Input *)args[1].buffer.ptr,
               (float *)args[2].buffer.ptr,(unsigned)count);
#ifndef BUDDY_HVX_TEST
    qurt_hvx_unlock();
#endif
    return 0;
}
