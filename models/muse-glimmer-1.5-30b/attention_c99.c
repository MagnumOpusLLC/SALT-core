/* The portable arithmetic authority for salt-fractional-bf16-c99-v1.
 * Successive 16-product dots align before addition and truncate once per
 * block. Absolute 32-key stripes and four fixed lanes are semantic; neither
 * the worker budget nor the number of simultaneous queries enters a fold. */
#include "glimmer.h"
#include "attention_block.h"
#include "salt/bitmath.h"
#include <math.h>

void gl_bf16_head(const float *q, const float *keys, const float *values,
                  int capacity, int pos, float scale, float *out) {
    const int low = capacity == RING && pos >= WINDOW ? pos-WINDOW+1 : 0;
    uint32_t query[DIM], operand[16];
    float acc[DIM]={0};
    float peak = -INFINITY, sum = 0.0f;
#ifdef GL_BF_SPLIT
    float prior[DIM], prior_peak = -INFINITY, prior_sum = 0.0f;
#endif
    for (int d=0; d<DIM; ++d) {
        query[d]=salt_b16_bits(q[d]);
    }
    for (int base=low/32*32; base<=pos; base+=32) {
        float scores[32], subtotal[4]={0};
        uint32_t prob[32];
        float mx=peak;
        for (int r=0; r<32; ++r) {
            int ix=base+r;
            if (ix<low || ix>pos) { scores[r]=-INFINITY; continue; }
            const float *key=keys+(ix%capacity)*KV;
            float dot=0.0f;
            for (int d=0; d<DIM; d+=16) {
                for (int j=0; j<16; ++j) operand[j]=salt_b16_bits(key[d+j]);
                dot=gl_block16(dot,query+d,operand);
            }
            scores[r]=dot*scale;
            if (scores[r]>mx) mx=scores[r];
        }
        float alpha=salt_expf(peak-mx);
        peak=mx;
        for (int r=0; r<32; ++r) {
            float p=salt_expf(scores[r]-mx);
            subtotal[(r/2)%4]+=p;
            prob[r]=salt_b16_bits(p);
        }
        float stripe=(subtotal[0]+subtotal[2])+(subtotal[1]+subtotal[3]);
        sum=sum*alpha+stripe;
        for (int d=0; d<DIM; ++d) {
            float a=acc[d]*alpha;
            for (int r=0; r<32; r+=16) {
                for (int j=0; j<16; ++j) {
                    int ix=base+r+j;
                    operand[j]=ix>=low && ix<=pos ? salt_b16_bits(values[(ix%capacity)*KV+d]) : 0;
                }
                a=gl_block16(a,prob+r,operand);
            }
            acc[d]=a;
        }
#ifdef GL_BF_SPLIT
        /* Fold complete global partitions in increasing position order.
         * No BF16 rounding at partition boundaries. Local KV stays v1. */
        if (capacity != RING && ((base+32)%GL_BF_PART==0 || base+32>pos)) {
            if (base >= GL_BF_PART) {
                float top=peak>prior_peak ? peak : prior_peak;
                float l=salt_expf(prior_peak-top), r=salt_expf(peak-top);
                for (int d=0; d<DIM; ++d) acc[d]=prior[d]*l+acc[d]*r;
                sum=prior_sum*l+sum*r;
                peak=top;
            }
            if (base+32<=pos) {
                prior_peak=peak;
                prior_sum=sum;
                for (int d=0; d<DIM; ++d) { prior[d]=acc[d]; acc[d]=0.0f; }
                peak=-INFINITY;
                sum=0.0f;
            }
        }
#endif
    }
    float inv=1.0f/sum;
    for (int d=0; d<DIM; ++d) out[d]=salt_b16_round(acc[d]*inv);
}
