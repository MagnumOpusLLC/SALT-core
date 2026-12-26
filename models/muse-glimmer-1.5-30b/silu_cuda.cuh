#pragma once

// Reuse the same ordered division and multiplication in both FFN realizations.
struct GlSilu {
    __device__ __forceinline__ float operator()(float gate,float up) const {
        float y=__fdiv_rn(gate,__fadd_rn(1.f,cuda_salt_expf(-gate)));
        return __fmul_rn(y,up);
    }
};
