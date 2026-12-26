/* Block dot for finite BF16 text operands. C99 defines the bits, not a
 * compiler's float reduction or a particular tensor instruction. Also
 * embedded verbatim by metal_leaves.py with address-space annotations.
 * Numerical background: arXiv:2512.07004v4, Table 3. */
#ifndef GL_BF_BLOCK_H
#define GL_BF_BLOCK_H
#ifdef __METAL_VERSION__
#define GL_PRIVATE thread
#define GL_WORD uint
#define GL_BITS(x) as_type<uint>(x)
#define GL_FLOAT(x) as_type<float>(x)
#else
#include <stdint.h>
#include <string.h>
#define GL_PRIVATE
#define GL_WORD uint32_t
static inline uint32_t GL_BITS(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}
static inline float GL_FLOAT(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}
#endif

/* x and y are BF16 words in the low half. The common exponent is chosen
 * BEFORE product normalization. Align towards zero with 25 fractional
 * bits; sum unsigned magnitudes by sign, then truncate once to binary32.
 * Each magnitude is < 2^27; 16 products plus carry fit unsigned 32 bits. */
#ifdef __METAL_VERSION__
template<bool Direct=false>
#endif
static inline float gl_block16(float carry, GL_PRIVATE const GL_WORD *x,
                               GL_PRIVATE const GL_WORD *y) {
    GL_WORD c = GL_BITS(carry), ce = (c >> 23) & 255u;
    int top = ce ? (int)ce : (c & 0x7fffffu) ? 1 : -6;
    int powers[16];
    GL_WORD terms[16];
    for (int i=0; i<16; ++i) {
        GL_WORD a=x[i], b=y[i];
        GL_WORD ea=(a>>7)&255u, eb=(b>>7)&255u;
        GL_WORD ma=(a&127u) | (ea ? 128u : 0u);
        GL_WORD mb=(b&127u) | (eb ? 128u : 0u);
        int e=(int)(ea ? ea : 1u)+(int)(eb ? eb : 1u)-127;
#ifdef __METAL_VERSION__
        if (Direct) top=max(top,ma*mb ? e : -6);
        else
#endif
        if (ma && mb && e>top) top=e;
        powers[i]=e;
        terms[i]=(ma*mb<<11) | (((a^b)&0x8000u)<<16);
    }
    GL_WORD mag=((c&0x7fffffu) | (ce ? 0x800000u : 0u))<<2;
    int shift=top-(ce ? (int)ce : 1);
    mag >>= shift>=0 && shift<32 ? shift : 31;
    GL_WORD pos=(c>>31) ? 0u : mag, neg=(c>>31) ? mag : 0u;
    for (int i=0; i<16; ++i) {
        int d=top-powers[i];
#ifdef __METAL_VERSION__
        if (Direct) {
            // Nonzero magnitudes have d>=0. Cap every other shift at
            // 31, preserving the reference's zero-contribution rule.
            uint v=(terms[i]&0x7fffffffu)>>min(uint(d),31u);
            uint mask=0u-(terms[i]>>31);
            neg+=v&mask;
            pos+=v&~mask;
            continue;
        }
#endif
        GL_WORD v=(terms[i]&0x7fffffffu) >> (d>=0 && d<32 ? d : 31);
        if (terms[i]>>31) neg+=v; else pos+=v;
    }
    if (pos==neg) return 0.0f;
    GL_WORD sign=pos<neg ? 0x80000000u : 0u;
    mag=pos<neg ? neg-pos : pos-neg;
#ifdef __METAL_VERSION__
    if (Direct) {
        // Move the leading one to bit 25; a left shift stops at exponent 1.
        // Equal magnitudes returned above, so mag is nonzero.
        int distance=6-int(clz(mag));
        int right=max(distance,0), left=min(-min(distance,0),max(top-1,0));
        mag=(mag>>right)<<left;
        top+=right-left;
    } else
#endif
    {
        while (mag>=0x4000000u) { mag>>=1; ++top; }
        while (mag<0x2000000u && top>1) { mag<<=1; --top; }
    }
    if (top>=255) return GL_FLOAT(sign|0x7f800000u);
    if (top<=1) return GL_FLOAT(sign|(mag>>(3-top)));
    return GL_FLOAT(sign|((GL_WORD)top<<23)|((mag>>2)&0x7fffffu));
}
#undef GL_PRIVATE
#undef GL_WORD
#ifdef __METAL_VERSION__
#undef GL_BITS
#undef GL_FLOAT
#endif
#endif
