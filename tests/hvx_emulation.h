// SPDX-License-Identifier: Apache-2.0
// Portable definitions of the six vector operations in the DSP kernel.
// For numerical/ABI tests only. Never linked into the engine.
#pragma once
#include <string.h>
typedef struct {uint32_t lane[32];} HVX_Vector;
static inline HVX_Vector Q6_V_vsplat_R(int32_t value) {
    HVX_Vector out;
    for(int i=0;i<32;i++) out.lane[i]=(uint32_t)value;
    return out;
}
static inline HVX_Vector Q6_V_vzero(void) {return Q6_V_vsplat_R(0);}
static inline HVX_Vector Q6_Vw_vrmpy_VubVb(HVX_Vector u,HVX_Vector s) {
    HVX_Vector out=Q6_V_vzero();
    for(int i=0;i<32;i++) for(int b=0;b<4;b++)
        out.lane[i]+=(uint8_t)(u.lane[i]>>(8*b))*(int8_t)(s.lane[i]>>(8*b));
    return out;
}
static inline HVX_Vector Q6_Vw_vadd_VwVw(HVX_Vector a,HVX_Vector b) {
    for(int i=0;i<32;i++) a.lane[i]+=b.lane[i];
    return a;
}
static inline HVX_Vector Q6_Vsf_equals_Vw(HVX_Vector a) {
    for(int i=0;i<32;i++) {
        float v=(float)(int32_t)a.lane[i];
        memcpy(a.lane+i,&v,4);
    }
    return a;
}
static inline HVX_Vector binary_f32(HVX_Vector a,HVX_Vector b,int multiply) {
    for(int i=0;i<32;i++) {
        float x,y;
        memcpy(&x,a.lane+i,4);memcpy(&y,b.lane+i,4);
        float v=multiply?x*y:x+y;
        memcpy(a.lane+i,&v,4);
    }
    return a;
}
static inline HVX_Vector Q6_Vsf_vadd_VsfVsf(HVX_Vector a,HVX_Vector b) {return binary_f32(a,b,0);}
static inline HVX_Vector Q6_Vsf_vmpy_VsfVsf(HVX_Vector a,HVX_Vector b) {return binary_f32(a,b,1);}
