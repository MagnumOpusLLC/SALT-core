// Four-stripe BF16 attention only. The caller keeps salt_exp's finite
// cutoffs. The biased FMA rounds a magnitude to an integer; the truncated
// log2(e) estimate can be one low at a half-step. Correct it before sign.
// Match the pinned Metal expansion, not a native fast exponential: recover
// the low product error and include the final 2^-53 component of ln(2).
// Recheck all binary32 inputs with tools/test/glimmer-metal-attention.
inline float gl_reduce_exp(float x, thread int &index) {
    constexpr float hi=0x1.62e430p-1f;
    constexpr float lo=0x1.05c610p-29f;
    float a=abs(x);
    float q=fma(a,0x1.715476p0f,0x1.8p23f)-0x1.8p23f;
    q+=fma(-q,hi,a)>=hi*0.5f ? 1.f : 0.f;
    float n=copysign(q,x);
    index=int(n);
    float h=fma(-n,hi,x);
    float r=fma(n,lo,h);
    float tail=fma(n,lo,h-r);
    return r+fma(n,0x1p-53f,tail);
}
