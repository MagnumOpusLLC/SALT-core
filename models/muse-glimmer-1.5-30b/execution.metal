
// Offsets in the existing C work allocation, in bytes. Scalar fields are
// dispatch constants, not a second device-side copy of the controller.
struct Params {
    uint x,y,z,w,u,v,m,n; float scale;
#ifdef GL_METAL_TREE
    uint tree;
#endif
};
#define F32(off) ((device float *)(work+(off)))
#define U16(off) ((device ushort *)(work+(off)))
#define I32(off) ((device int *)(work+(off)))
#define GL_ARGS device uchar *work [[buffer(0)]], device atomic_uint *status [[buffer(1)]], constant Params &p [[buffer(2)]]
inline void invalid(device atomic_uint *s) { atomic_store_explicit(s,1u,memory_order_relaxed); }
inline float gl_step(float v,float n) { return float(half(max(v/n,0x1p-24f))); }
inline float gl_bf(ushort h) { return as_type<float>(uint(h)<<16); }
inline ushort gl_bits(float f) { return ushort(as_type<uint>(round_bf16(f))>>16); }

kernel void gl_pack(GL_ARGS, uint row [[threadgroup_position_in_grid]],
                    uint j [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float *x=F32(p.x)+row*p.n;
    device char *codes=(device char *)(work+p.y)+row*p.n;
    threadgroup float peaks[8], step;
    float peak=0;
    for(uint i=j;i<p.n;i+=256) {
        if(!isfinite(x[i])) invalid(status);
        peak=max(peak,abs(x[i]));
    }
    peak=simd_max(peak);
    if(!lane) peaks[j/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!j) {
        for(uint k=0;k<8;k++) peak=max(peak,peaks[k]);
        step=gl_step(peak,127.0f);
        if(!isfinite(step)) invalid(status);
        F32(p.w)[row]=step;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint g=j/32;g<p.n/256;g+=8) {
        int sum=0;
        for(uint i=g*256+lane;i<(g+1)*256;i+=32) {
            int q=int(rint(clamp(x[i]/step,-127.f,127.f)));
            sum+=q;
            codes[i]=char(q);
        }
        sum=simd_sum(sum);
        if(!lane) I32(p.z)[row*(p.n/256)+g]=sum;
    }
}

kernel void gl_heads(GL_ARGS, uint h [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
    device float *x=F32(p.x)+h*128;
    threadgroup float sq[128], inv;
    float v=x[j];
    sq[j]=v*v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!j) {
        float sum=0;
        for(uint k=0;k<128;k++) sum+=sq[k];
        inv=salt_rsqrt(sum/128.f+1e-5f);
        if(!isfinite(inv)) invalid(status);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v*=inv;
    if(p.y) v*=F32(p.y)[j];
    v*=p.scale;
    if(p.z) {
        sq[j]=v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos=h/p.n;
#ifdef GL_METAL_TREE
        if(p.tree) pos=I32(p.tree)[pos*9];
#endif
        uint i=(p.m+pos)*64+j%64;
        float a=v*F32(p.z)[i], b=sq[j^64]*F32(p.w)[i];
        v=j<64 ? a-b : b+a;
    }
    x[j]=v;
}

struct Block32 { half scale, offset; uchar codes[16]; };
inline float2 gl_unpack_pair(device const Block32 &b, uint i) {
    uchar q=b.codes[i];
    return (float2(q&15u,q>>4)+float(b.offset))*float(b.scale);
}
// A thread owns one compact group. Reconstruct a working view only
// when the next attention kernel consumes expanded operands.
template<bool Expand> inline void gl_stage(device uchar *work, device atomic_uint *status,
                                           constant Params &p, uint2 gid) {
    uint row=p.u+gid.x/8;
    if(row>=p.n) return;
    uint group=(row%p.v)*8+gid.x%8;
    device float *x=F32(gid.y?p.y:p.x)+group*32;
    uint base=gid.y?p.w:p.z;
    if(p.v==2560) {
        device ushort *dst=U16(base)+group*32;
        for(uint i=0;i<32;i++) {
            if(row>=p.m) dst[i]=gl_bits(x[i]);
            if(Expand) x[i]=gl_bf(dst[i]);
        }
    } else {
        device Block32 &b=((device Block32 *)(work+base))[group];
        if(row>=p.m) {
            float low=x[0], high=low;
            for(uint i=0;i<32;i++) {
                if(!isfinite(x[i])) invalid(status);
                low=min(low,x[i]); high=max(high,x[i]);
            }
            float a=gl_step(high>low ? high-low : abs(high),15.f);
            float off=float(half(low/a));
            if(!isfinite(off)||!isfinite(a)) { invalid(status); return; }
            b.scale=half(a); b.offset=half(off);
            for(uint i=0;i<16;i++) {
                float2 v=float2(x[2*i],x[2*i+1])/a;
                uint2 q=uint2(rint(clamp(v-off,0.f,15.f)));
                b.codes[i]=uchar(q.x|(q.y<<4));
            }
        }
        if(Expand) for(uint i=0;i<16;i++) {
            float2 pair=gl_unpack_pair(b,i);
            x[i*2]=pair.x;
            x[i*2+1]=pair.y;
        }
    }
}

kernel void gl_cache(GL_ARGS, uint2 gid [[thread_position_in_grid]]) {
    gl_stage<true>(work,status,p,gid);
}
#ifdef GL_METAL_PACKED_DECODE
kernel void gl_store(GL_ARGS, uint2 gid [[thread_position_in_grid]]) {
    gl_stage<false>(work,status,p,gid);
}
#endif

kernel void gl_draft_cache(GL_ARGS, uint i [[thread_position_in_grid]]) {
    U16(p.z)[i]=gl_bits(F32(p.x)[i]);
    U16(p.w)[i]=gl_bits(F32(p.y)[i]);
}

inline void gl_probabilities(uint j, uint n, threadgroup float *s,
                             threadgroup float *stat, device atomic_uint *status) {
    if(!j) { float peak=-INFINITY; for(uint i=0;i<n;i++) peak=max(peak,s[i]); stat[0]=peak; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=j;i<n;i+=128) s[i]=salt_exp(s[i]-stat[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!j) {
        float sum=0.f;
        for(uint i=0;i<n;i++) sum+=s[i];
        if(!(sum>0.f)||!isfinite(sum)) invalid(status);
        stat[1]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=j;i<n;i+=128) s[i]/=stat[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Only chronological global PREFILL. The retired FFN up plane holds a
// fixed query panel; p.u is its byte offset, never a KV capacity here.
// Each workgroup shares a key across the complete 16-head group.
kernel void gl_group_qk(GL_ARGS, uint2 gid [[threadgroup_position_in_grid]],
                        uint j [[thread_index_in_threadgroup]]) {
    uint row=gid.y/2, kv=gid.y%2, first=gid.x*128, end=p.m+row+1;
    if(first>=end) return;
    uint head=row*32+kv*16, lane=j%32;
    threadgroup float key[128][33], query[16][32];
    float sums[16]={};
    for(uint col=0;col<128;col+=32) {
        for(uint i=j/32;i<16;i+=4) query[i][lane]=F32(p.x)[(head+i)*128+col+lane];
        for(uint i=j/32;i<128 && first+i<end;i+=4)
            key[i][lane]=F32(p.y)[(first+i)*256+kv*128+col+lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(first+j<end) {
            for(uint c=0;c<32;c++) {
                float k=key[j][c];
                #pragma unroll
                for(uint i=0;i<16;i++) {
                    float term=query[i][c]*k;
                    sums[i]+=term;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(first+j<end) for(uint i=0;i<16;i++)
        F32(p.u)[(head+i)*(p.m+p.n)+first+j]=sums[i]*p.scale;
}

kernel void gl_group_prob(GL_ARGS, uint h [[threadgroup_position_in_grid]],
                          uint j [[thread_index_in_threadgroup]], threadgroup float *s [[threadgroup(0)]]) {
    threadgroup float stat[2];
    uint n=p.m+h/32+1;
    device float *row=F32(p.u)+h*(p.m+p.n);
    for(uint i=j;i<n;i+=128) s[i]=row[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gl_probabilities(j,n,s,stat,status);
    for(uint i=j;i<n;i+=128) row[i]=s[i];
}

kernel void gl_group_av(GL_ARGS, uint2 gid [[threadgroup_position_in_grid]],
                        uint j [[thread_index_in_threadgroup]]) {
    uint row=gid.y/2, kv=gid.y%2, head=row*32+kv*16;
    uint end=p.m+row+1, lane=j%32, sg=j/32, col=gid.x*32+lane;
    threadgroup float prob[16][32], value[32][32];
    float sums[4]={};
    for(uint base=0;base<end;base+=32) {
        uint n=min(32u,end-base);
        for(uint i=sg;i<n;i+=4) value[i][lane]=F32(p.z)[(base+i)*256+kv*128+col];
        if(lane<n) for(uint i=sg;i<16;i+=4)
            prob[i][lane]=F32(p.u)[(head+i)*(p.m+p.n)+base+lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=0;i<n;i++) {
            float v=value[i][lane];
            #pragma unroll
            for(uint k=0;k<4;k++) {
                float product=prob[sg+4*k][i]*v;
                sums[k]+=product;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint k=0;k<4;k++) {
        uint at=(head+sg+4*k)*128+col;
        F32(p.w)[at]=sums[k]/(1.0f+salt_exp(-F32(p.v)[at]));
    }
}

// Causal target or noncausal proposal. One owner per query/head, one
// ordered consumer per value column. No parallel floating reduction.
template<bool Draft>
inline void attention(device uchar *work, device atomic_uint *status, constant Params &p,
                      uint h, uint j, threadgroup float *s, threadgroup float *q,
                      threadgroup float *stat) {
    uint t=h/32, kv=(h%32)/(Draft?4:16)*128;
    uint width=Draft?1024:256;
    uint depth=t;
#ifdef GL_METAL_TREE
    if(!Draft && p.tree) depth=I32(p.tree)[t*9];
#endif
    uint end=p.m+(Draft?p.n:depth+1);
    uint first=Draft ? max(0,int(p.m)-2047) : (p.u==2560 ? max(0,int(end)-2048) : 0);
    uint n=end-first;
    q[j]=F32(p.x)[h*128+j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=j;i<n;i+=128) {
        uint pos=first+i;
#ifdef GL_METAL_TREE
        if(!Draft && p.tree && pos>=p.m) pos=p.m+I32(p.tree)[t*9+1+pos-p.m];
#endif
        uint at=(pos%p.u)*width+kv;
        float sum=0.f;
        for(uint k=0;k<128;k++) {
            float a=Draft?gl_bf(U16(p.y)[at+k]):F32(p.y)[at+k];
            float product=q[k]*a;
            sum+=product;
        }
        s[i]=sum*p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gl_probabilities(j,n,s,stat,status);
    float y=0;
    for(uint i=0;i<n;i++) {
        uint pos=first+i;
#ifdef GL_METAL_TREE
        if(!Draft && p.tree && pos>=p.m) pos=p.m+I32(p.tree)[t*9+1+pos-p.m];
#endif
        uint at=(pos%p.u)*width+kv+j;
        float v=Draft?gl_bf(U16(p.z)[at]):F32(p.z)[at];
        float product=s[i]*v;
        y+=product;
    }
    if(!Draft) y/=1.0f+salt_exp(-F32(p.v)[h*128+j]);
    F32(p.w)[h*128+j]=y;
}

#ifdef GL_BF16_C99
#if defined(GL_BF_STRIPES4) || defined(GL_METAL_PACKED_DECODE)
// C99 four-lane denominator, with all 32 SIMD lanes participating.
inline float gl_stripe_sum(float prob, uint lane) {
    float part=0.f;
    for(uint k=0;k<32;k+=8) {
        ushort i=ushort(k+2*(lane%4));
        part+=simd_shuffle(prob,i);
        part+=simd_shuffle(prob,ushort(i+1));
    }
    float even=simd_shuffle(part,0)+simd_shuffle(part,2);
    float odd=simd_shuffle(part,1)+simd_shuffle(part,3);
    return even+odd;
}
#endif

// A threadgroup owns one query/head. Only the current stripe is shared.
// The score and value reductions use the C99 integer block implementation.
template<bool Compact> inline uint gl_value_bits(device uchar *work, constant Params &p, uint at) {
    if(!Compact) return gl_bits(F32(p.z)[at]);
    if(p.u==2560) return U16(p.z)[at];
    device const Block32 &b=((device const Block32 *)(work+p.z))[at/32];
    uint q=(uint(b.codes[(at%32)/2])>>((at&1)*4))&15;
    return gl_bits((float(q)+float(b.offset))*float(b.scale));
}

// Masks and split boundaries use logical positions. Only a visible suffix
// operand needs translation to the physical seat of this node's ancestor.
inline uint gl_kv_seat(device const uint *path, uint root, uint pos) {
    return path && pos>=root ? root+path[1+pos-root] : pos;
}

template<bool Compact, bool LinearGlobal=false, bool LocalRing=false> inline void gl_online(device uchar *work, device atomic_uint *status,
                      constant Params &p, uint h, uint j, uint split, threadgroup float *scores,
                      threadgroup float *query, threadgroup float *state) {
    // Only expanded global PREFILL has a contiguous, zero-origin KV plane.
    // Compact TARGET and the local ring must keep their seat translation.
    constexpr bool Direct=Compact || LinearGlobal || LocalRing;
    // Specialize the divisor, not the seat: the 2048-key window still
    // advances through the ring, including across a 512-row tile boundary.
    const uint capacity=LocalRing ? 2560u : p.u;
    device const uint *path=nullptr;
#if defined(GL_METAL_TREE) && defined(GL_METAL_PACKED_DECODE)
    if(Compact && p.tree) path=((device const uint *)(work+p.tree))+(h/32)*9;
#endif
    uint pos=p.m+(path ? path[0] : h/32), kv=(h%32)/16*128;
    uint low=(!LinearGlobal && capacity==2560 && pos>=2048) ? pos+1-2048 : 0;
#ifdef GL_METAL_ACTIVE_SPLITS
    // Uniform for the entire query/head group. Recorded decode keeps its
    // fixed grid; a ragged prompt panel can also straddle a split boundary.
    if(capacity!=2560 && split*GL_BF_PART>pos) return;
#endif
    query[j]=round_bf16(F32(p.x)[h*128+j]);
    if(!j) { state[0]=-INFINITY; state[1]=0.f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc=0.f;
    uint stop=pos+1;
#ifdef GL_BF_PART
    if(LinearGlobal || capacity!=2560) {
        low=split*GL_BF_PART;
        stop=min(stop,low+GL_BF_PART);
    }
#endif
#ifdef GL_BF_STRIPES4
    // One SIMD group per 32-key stripe. Parallelize the QK dots, not
    // the carried AV or denominator folds. mg_pipelines requires SIMD32.
    float peak=-INFINITY;
    const uint width=128;
#else
    const uint width=32;
#endif
    for(uint base=(low/32)*32;base<stop;base+=width) {
        uint a[16], b[16];
        float x=-INFINITY;
#ifdef GL_METAL_BF_ROWS
        uint row_tag=0;
#endif
        if(j<width) {
            uint ix=base+j;
            if(ix>=low && ix<stop) {
                uint row=LinearGlobal ? ix : gl_kv_seat(path,p.m,ix)%capacity;
#ifdef GL_METAL_BF_ROWS
                // A visible row (including physical seat zero) has bit 31 set.
                row_tag=0x80000000u|(row<<16);
#endif
                uint at=row*256+kv;
                float dot=0.f;
                for(uint d=0;d<128;d+=16) {
                    for(uint k=0;k<16;k++) a[k]=as_type<uint>(query[d+k])>>16;
                    if(!Compact) {
                        for(uint k=0;k<16;k++) b[k]=gl_bits(F32(p.y)[at+d+k]);
                    } else if(capacity==2560) {
                        for(uint k=0;k<16;k++) b[k]=U16(p.y)[at+d+k];
                    } else {
                        device const Block32 &block=((device const Block32 *)(work+p.y))[(at+d)/32];
                        for(uint k=0;k<16;k+=2) {
                            float2 pair=gl_unpack_pair(block,((d%32)+k)/2);
                            b[k]=gl_bits(pair.x); b[k+1]=gl_bits(pair.y);
                        }
                    }
                    dot=gl_block16<Direct>(dot,a,b);
                }
                x=dot*p.scale;
            }
        }
#ifdef GL_BF_STRIPES4
        uint lane=j%32, sg=j/32;
        uint count=min(4u,(stop-base+31)/32);
        float high=simd_max(x);
        if(!lane) scores[sg]=high;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each group reconstructs its own prefix maximum and scale.
        // Inactive tail groups never contribute to either carried sum.
        float before=peak;
        for(uint k=0;k<sg;k++) before=max(before,scores[k]);
        float after=max(before,high);
        for(uint k=0;k<count;k++) peak=max(peak,scores[k]);
#ifdef GL_METAL_SPLIT_EXP
        float prob=gl_split_exp(x-after);
#else
        float prob=salt_exp(x-after);
#endif
#ifdef GL_METAL_BF_ROWS
        // One 32-bit seat per score, as before. Reuse its physical row for
        // every AV column. No ancestor lookup for masked or inactive lanes.
        threadgroup uint *operand=(threadgroup uint *)(state+2);
        operand[j]=row_tag|uint(gl_bits(prob));
#else
        state[2+j]=round_bf16(prob);
#endif
        float stripe_sum=gl_stripe_sum(prob,lane);
        if(!lane) {
#ifdef GL_METAL_SPLIT_EXP
            scores[4+sg]=gl_split_exp(before-after);
#else
            scores[4+sg]=salt_exp(before-after);
#endif
            scores[8+sg]=stripe_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint stripe=0;stripe<count;stripe++) {
#ifndef GL_METAL_BF_ROWS
            uint first=base+stripe*32;
#endif
            float alpha=scores[4+stripe];
            if(!j) {
                float scaled=state[1]*alpha;
                state[1]=scaled+scores[8+stripe];
                state[0]=peak;
            }
            acc*=alpha;
            for(uint r=0;r<32;r+=16) {
                for(uint k=0;k<16;k++) {
#ifdef GL_METAL_BF_ROWS
                    uint word=operand[stripe*32+r+k];
                    a[k]=word&0xffffu;
                    b[k]=(word>>31) ? gl_value_bits<Compact>(work,p,
                        ((word>>16)&0x7fffu)*256+kv+j) : 0;
#else
                    uint t=first+r+k;
                    a[k]=as_type<uint>(state[2+stripe*32+r+k])>>16;
                    b[k]=(t>=low && t<stop) ? gl_value_bits<Compact>(work,p,
                        (LinearGlobal ? t : gl_kv_seat(path,p.m,t)%capacity)*256+kv+j) : 0;
#endif
                }
                acc=gl_block16<Direct>(acc,a,b);
            }
        }
#else
        if(j<32) scores[j]=x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!j) {
            float mx=state[0];
            for(uint k=0;k<32;k++) mx=max(mx,scores[k]);
            state[2]=salt_exp(state[0]-mx);
            state[0]=mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(j<32) scores[j]=salt_exp(scores[j]-state[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!j) {
            float parts[4]={};
            for(uint k=0;k<32;k++) parts[(k/2)%4]+=scores[k];
            float stripe=(parts[0]+parts[2])+(parts[1]+parts[3]);
            float scaled=state[1]*state[2];
            state[1]=scaled+stripe;
        }
        acc*=state[2];
        for(uint r=0;r<32;r+=16) {
            for(uint k=0;k<16;k++) {
                uint ix=base+r+k;
                a[k]=gl_bits(scores[r+k]);
                b[k]=(ix>=low && ix<=pos) ? gl_value_bits<Compact>(work,p,
                        (gl_kv_seat(path,p.m,ix)%capacity)*256+kv+j) : 0;
            }
            acc=gl_block16<Direct>(acc,a,b);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#ifdef GL_BF_PART
    if(LinearGlobal || capacity!=2560) {
        device float *dst=F32(p.n)+(h*GL_BF_PARTS+split)*130;
        dst[j]=acc;
        if(!j) { dst[128]=state[0]; dst[129]=state[1]; }
#ifdef GL_METAL_ACTIVE_SPLITS
        // gl_merge stops at the first zero mass. The last active producer
        // alone owns that sentinel; no inactive vector or peak is consumed.
        if(!j && split+1<GL_BF_PARTS && split==pos/GL_BF_PART) dst[130+129]=0.f;
#endif
        return;
    }
#endif
    float y=round_bf16(acc*(1.f/state[1]));
    if(!isfinite(y)) invalid(status);
    F32(p.w)[h*128+j]=y/(1.f+salt_exp(-F32(p.v)[h*128+j]));
}
#endif

#ifdef GL_BF_PART
#ifdef GL_METAL_PACKED_SHARED
// Four query heads share one causal stripe. A SIMD group owns one head;
// each lane computes one score and carries four independent AV columns.
// Padding changes only the threadgroup pitch, never the on-disk layout.
kernel void gl_compact_attention(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
        uint j [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint h=group.x*4+sg, kv=(h%32)/16*128, pos=p.m+h/32;
    const bool local=p.u==2560;
    const uint low=local ? (pos>=2048 ? pos+1-2048 : 0) : group.y*GL_BF_PART;
    const uint stop=local ? pos+1 : min(pos+1,low+GL_BF_PART);
    threadgroup ushort key[32][132], val[32][132], query[4][128];
    float peak=-INFINITY, sum=0.f, acc[4]={};
    for(uint c=lane;c<128;c+=32) query[sg][c]=gl_bits(F32(p.x)[h*128+c]);
    for(uint base=low/32*32;base<stop;base+=32) {
        const uint r=j/4, col=(j%4)*32, t=base+r;
        if(t>=low && t<stop) {
            uint at=(t%p.u)*256+kv+col;
            if(local) {
                for(uint d=0;d<32;d++) {
                    key[r][col+d]=U16(p.y)[at+d];
                    val[r][col+d]=U16(p.z)[at+d];
                }
            } else {
                device const Block32 &k=((device const Block32 *)(work+p.y))[at/32];
                device const Block32 &v=((device const Block32 *)(work+p.z))[at/32];
                for(uint d=0;d<16;d++) {
                    float2 x=gl_unpack_pair(k,d), y=gl_unpack_pair(v,d);
                    key[r][col+2*d]=gl_bits(x.x); key[r][col+2*d+1]=gl_bits(x.y);
                    val[r][col+2*d]=gl_bits(y.x); val[r][col+2*d+1]=gl_bits(y.y);
                }
            }
        } else {
            for(uint d=0;d<32;d++) val[r][col+d]=0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint a[16], b[16];
        float score=-INFINITY;
        if(base+lane>=low && base+lane<stop) {
            float dot=0.f;
            for(uint d=0;d<128;d+=16) {
                for(uint k=0;k<16;k++) {
                    a[k]=query[sg][d+k];
                    b[k]=key[lane][d+k];
                }
                dot=gl_block16(dot,a,b);
            }
            score=dot*p.scale;
        }
        float top=max(peak,simd_max(score));
        float alpha=salt_exp(peak-top), prob=salt_exp(score-top);
        peak=top;
        float scaled=sum*alpha;
        sum=scaled+gl_stripe_sum(prob,lane);
        uint bits=gl_bits(prob);
        for(uint d=0;d<4;d++) acc[d]*=alpha;
        for(uint i=0;i<32;i+=16) {
            for(uint k=0;k<16;k++) a[k]=simd_shuffle(bits,ushort(i+k));
            for(uint d=0;d<4;d++) {
                for(uint k=0;k<16;k++) b[k]=val[i+k][lane+32*d];
                acc[d]=gl_block16(acc[d],a,b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!local) {
        // A captured empty partition must clear its own mass before merge.
        device float *dst=F32(p.n)+(h*GL_BF_PARTS+group.y)*130;
        for(uint d=0;d<4;d++) dst[lane+32*d]=acc[d];
        if(!lane) { dst[128]=peak; dst[129]=sum; }
    } else {
        for(uint d=0;d<4;d++) {
            uint at=h*128+lane+32*d;
            float y=round_bf16(acc[d]*(1.f/sum));
            if(!isfinite(y)) invalid(status);
            F32(p.w)[at]=y/(1.f+salt_exp(-F32(p.v)[at]));
        }
    }
}
#elif defined(GL_METAL_PACKED_DECODE)
// The same stripe producer and ordered consumers as PREFILL, but read
// compact addresses directly into registers, not via a full prefix plane.
kernel void gl_compact_attention(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
        uint j [[thread_index_in_threadgroup]]) {
    threadgroup float s[32], q[128], stat[130];
    gl_online<true>(work,status,p,group.x,j,group.y,s,q,stat);
}
#endif

#ifdef GL_METAL_KV_REG
// A 2x2 query/head register tile. Preserve four parallel QK stripes; each
// lane loads one 16-word operand for all four independent block dots. Only
// queries, probabilities and stripe scalars pass through threadgroup memory.
kernel void gl_tiled_attention(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
        uint j [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint first=p.m+(group.x/16)*2, head=(group.x%16)*2, kv=head/16*128;
    const uint h0=(group.x/16)*64+head;
    const bool ring=p.u==2560;
    const uint begin=ring ? (first>=2048 ? first+1-2048 : 0) : group.y*GL_BF_PART;
    const uint stop=ring ? first+2 : min(first+2,begin+GL_BF_PART);
    threadgroup ushort query[4][128], prob[4][128];
    threadgroup float highs[4][4], alpha[4][4], mass[4][4];
    float peak[4], sum[4]={}, acc[4]={};
    for(uint z=0;z<4;z++) {
        peak[z]=-INFINITY;
        query[z][j]=gl_bits(F32(p.x)[(h0+(z/2)*32+z%2)*128+j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint base=(begin/32)*32;base<stop;base+=128) {
        uint ix=base+j, a[16], b[16];
        float dot[4]={};
        if(ix>=begin && ix<stop) {
            uint at=(ix%p.u)*256+kv;
            for(uint d=0;d<128;d+=16) {
                if(ring) {
                    for(uint k=0;k<16;k++) b[k]=U16(p.y)[at+d+k];
                } else {
                    device const Block32 &block=((device const Block32 *)(work+p.y))[(at+d)/32];
                    for(uint k=0;k<16;k+=2) {
                        float2 pair=gl_unpack_pair(block,((d%32)+k)/2);
                        b[k]=gl_bits(pair.x); b[k+1]=gl_bits(pair.y);
                    }
                }
                for(uint z=0;z<4;z++) {
                    for(uint k=0;k<16;k++) a[k]=query[z][d+k];
                    dot[z]=gl_block16<true>(dot[z],a,b);
                }
            }
        }
        for(uint z=0;z<4;z++) {
            uint pos=first+z/2, low=ring && pos>=2048 ? pos+1-2048 : begin;
            dot[z]=ix>=low && ix<=pos && ix<stop ? dot[z]*p.scale : -INFINITY;
            float high=simd_max(dot[z]);
            if(!lane) highs[z][sg]=high;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint z=0;z<4;z++) {
            float before=peak[z];
            for(uint k=0;k<sg;k++) before=max(before,highs[z][k]);
            float after=max(before,highs[z][sg]);
            for(uint k=0;k<4;k++) peak[z]=max(peak[z],highs[z][k]);
            // An entirely masked leading stripe must not subtract infinities.
            float weight=after==-INFINITY ? 0.f : salt_exp(dot[z]-after);
            prob[z][j]=gl_bits(weight);
            float subtotal=gl_stripe_sum(weight,lane);
            if(!lane) {
                alpha[z][sg]=after==-INFINITY ? 1.f : salt_exp(before-after);
                mass[z][sg]=subtotal;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint stripe=0;stripe<4 && base+stripe*32<stop;stripe++) {
            uint t=base+stripe*32;
            for(uint z=0;z<4;z++) {
                float factor=alpha[z][stripe];
                acc[z]*=factor;
                if(!j) {
                    float scaled=sum[z]*factor;
                    sum[z]=scaled+mass[z][stripe];
                }
            }
            for(uint r=0;r<32;r+=16) {
                for(uint k=0;k<16;k++) {
                    uint row=t+r+k;
                    b[k]=row>=begin && row<stop ? gl_value_bits<true>(work,p,
                        (row%p.u)*256+kv+j) : 0;
                }
                for(uint z=0;z<4;z++) {
                    uint pos=first+z/2, low=ring && pos>=2048 ? pos+1-2048 : begin;
                    if(t>pos || t+32<=low) continue;
                    // Masked keys have zero probability. A zero BF16 product
                    // cannot change the block exponent, magnitude or carry.
                    for(uint k=0;k<16;k++) a[k]=prob[z][stripe*32+r+k];
                    acc[z]=gl_block16<true>(acc[z],a,b);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Only lane zero carries the denominator. Reuse retired stripe storage.
    if(!j) for(uint z=0;z<4;z++) mass[z][0]=sum[z];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint z=0;z<4;z++) {
        uint h=h0+(z/2)*32+z%2;
        if(!ring) {
            device float *dst=F32(p.n)+(h*GL_BF_PARTS+group.y)*130;
            dst[j]=acc[z];
            if(!j) { dst[128]=peak[z]; dst[129]=sum[z]; }
        } else {
            float y=round_bf16(acc[z]*(1.f/mass[z][0]));
            if(!isfinite(y)) invalid(status);
            F32(p.w)[h*128+j]=y/(1.f+salt_exp(-F32(p.v)[h*128+j]));
        }
    }
}
#elif defined(GL_METAL_KV_TILE)
// A linear X8 recording groups adjacent queries and two heads from the
// same KV group. One SIMD group owns a single causal (query, head) pair.
// All groups traverse the union of their masks, including ragged edges;
// only the owning group updates that pair's private chronological fold.
kernel void gl_tiled_attention(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
        uint j [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint rows=GL_METAL_KV_TILE, q0=(group.x/16)*rows, head=(group.x%16)*2;
    const uint h=(q0+sg/2)*32+head+sg%2, kv=(head/16)*128;
    const uint first=p.m+q0, pos=first+sg/2;
    const bool ring=p.u==2560;
    const uint low=ring ? (pos>=2048 ? pos+1-2048 : 0) : group.y*GL_BF_PART;
    const uint begin=ring ? (first>=2048 ? first+1-2048 : 0) : low;
    const uint stop=ring ? first+rows : min(first+rows,begin+GL_BF_PART);
    threadgroup ushort key[32][132], val[32][132], query[GL_METAL_KV_TILE*2][128];
    float peak=-INFINITY, sum=0.f, acc[4]={};
    for(uint d=lane;d<128;d+=32) query[sg][d]=gl_bits(F32(p.x)[h*128+d]);
    for(uint base=begin/32*32;base<stop;base+=32) {
        // The only source reads for the tile. No access to stale ring seats,
        // or to rows beyond the final stored query. Preserve Q4 pair rounding.
        for(uint i=j*2;i<32*128;i+=rows*128) {
            uint r=i/128, d=i%128, t=base+r;
            if(t<begin || t>=stop) continue;
            uint at=(t%p.u)*256+kv+d;
            if(ring) {
                key[r][d]=U16(p.y)[at]; key[r][d+1]=U16(p.y)[at+1];
                val[r][d]=U16(p.z)[at]; val[r][d+1]=U16(p.z)[at+1];
            } else {
                float2 k=gl_unpack_pair(((device const Block32 *)(work+p.y))[at/32],(d%32)/2);
                float2 v=gl_unpack_pair(((device const Block32 *)(work+p.z))[at/32],(d%32)/2);
                key[r][d]=gl_bits(k.x); key[r][d+1]=gl_bits(k.y);
                val[r][d]=gl_bits(v.x); val[r][d+1]=gl_bits(v.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(base<=pos && base+32>low) {
            uint a[16], b[16];
            float score=-INFINITY;
            if(base+lane>=low && base+lane<=pos) {
                float dot=0.f;
                for(uint d=0;d<128;d+=16) {
                    for(uint k=0;k<16;k++) {
                        a[k]=query[sg][d+k]; b[k]=key[lane][d+k];
                    }
                    dot=gl_block16<true>(dot,a,b);
                }
                score=dot*p.scale;
            }
            float top=max(peak,simd_max(score));
            float alpha=salt_exp(peak-top), prob=salt_exp(score-top);
            peak=top;
            float scaled=sum*alpha;
            sum=scaled+gl_stripe_sum(prob,lane);
            uint bits=gl_bits(prob);
            for(uint c=0;c<4;c++) acc[c]*=alpha;
            for(uint r=0;r<32;r+=16) {
                for(uint k=0;k<16;k++) a[k]=simd_shuffle(bits,ushort(r+k));
                for(uint c=0;c<4;c++) {
                    for(uint k=0;k<16;k++) {
                        uint t=base+r+k;
                        b[k]=(t>=low && t<=pos) ? val[r+k][lane+c*32] : 0;
                    }
                    acc[c]=gl_block16<true>(acc[c],a,b);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!ring) {
        // Empty splits also overwrite their old mass before the existing merge.
        device float *dst=F32(p.n)+(h*GL_BF_PARTS+group.y)*130;
        for(uint c=0;c<4;c++) dst[lane+c*32]=acc[c];
        if(!lane) { dst[128]=peak; dst[129]=sum; }
    } else {
        for(uint c=0;c<4;c++) {
            uint at=h*128+lane+c*32;
            float y=round_bf16(acc[c]*(1.f/sum));
            if(!isfinite(y)) invalid(status);
            F32(p.w)[at]=y/(1.f+salt_exp(-F32(p.v)[at]));
        }
    }
}
#endif

// Fold absolute partitions in C99 order. A zero-mass trailing partition
// is an inactive captured seat; never consume its vector or rescale again.
kernel void gl_merge(GL_ARGS, uint h [[threadgroup_position_in_grid]],
                     uint j [[thread_index_in_threadgroup]]) {
    device const float *a=F32(p.n)+h*GL_BF_PARTS*130;
#ifdef GL_METAL_MERGE_SCALARS
    // One chronological mass fold per head. The producer owns the scale
    // pairs; each value column still folds its own vector in partition order.
    threadgroup float2 factors[GL_BF_PARTS-1];
    threadgroup float mass;
    threadgroup uint count;
    float value=a[j], total=a[129];
    if(a[130+129]!=0.f) {
        if(!j) {
            float peak=a[128];
            uint end=1;
            for(;end<GL_BF_PARTS;end++) {
                device const float *b=a+end*130;
                if(b[129]==0.f) break;
                float top=max(peak,b[128]);
                float l=salt_exp(peak-top), r=salt_exp(b[128]-top);
                factors[end-1]=float2(l,r);
                float left=total*l, right=b[129]*r;
                total=left+right;
                peak=top;
            }
            mass=total;
            count=end;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total=mass;
        for(uint part=1;part<count;part++) {
            float2 lr=factors[part-1];
            float old=value*lr.x, fresh=a[part*130+j]*lr.y;
            value=old+fresh;
        }
    }
#else
    float peak=a[128], total=a[129], value=a[j];
    for(uint part=1;part<GL_BF_PARTS;part++) {
        device const float *b=a+part*130;
        if(b[129]==0.f) break;
        float top=max(peak,b[128]);
        float l=salt_exp(peak-top), r=salt_exp(b[128]-top);
        float old=value*l, fresh=b[j]*r;
        float left=total*l, right=b[129]*r;
        total=left+right;
        value=old+fresh;
        peak=top;
    }
#endif
    float y=round_bf16(value*(1.f/total));
    if(!isfinite(y)) invalid(status);
    F32(p.w)[h*128+j]=y/(1.f+salt_exp(-F32(p.v)[h*128+j]));
}
#endif

#ifdef GL_METAL_GLOBAL_LINEAR
kernel void gl_global_linear(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
                             uint j [[thread_index_in_threadgroup]], threadgroup float *s [[threadgroup(0)]]) {
    threadgroup float q[128],stat[130];
    gl_online<false,true>(work,status,p,group.x,j,group.y,s,q,stat);
}
#endif

#ifdef GL_METAL_LOCAL_DIRECT
kernel void gl_local_direct(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
                            uint j [[thread_index_in_threadgroup]], threadgroup float *s [[threadgroup(0)]]) {
    threadgroup float q[128],stat[130];
    gl_online<false,false,true>(work,status,p,group.x,j,group.y,s,q,stat);
}
#endif

#ifdef GL_METAL_RING_PREFILL
kernel void gl_ring_prefill(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
                            uint j [[thread_index_in_threadgroup]], threadgroup float *s [[threadgroup(0)]]) {
    threadgroup float q[128],stat[130];
    gl_online<true,false,true>(work,status,p,group.x,j,group.y,s,q,stat);
}
#endif

kernel void gl_attention(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
                         uint j [[thread_index_in_threadgroup]], threadgroup float *s [[threadgroup(0)]]) {
    uint h=group.x;
#ifdef GL_BF_STRIPES4
    // First two words are peak and mass. The tail holds BF16-rounded
    // probabilities for up to four stripes; no device score plane.
    threadgroup float q[128],stat[130];
#else
    threadgroup float q[128],stat[3];
#endif
#ifdef GL_BF16_C99
    if(p.v) gl_online<false>(work,status,p,h,j,group.y,s,q,stat);
#else
    if(p.v) attention<false>(work,status,p,h,j,s,q,stat);
#endif
    else attention<true>(work,status,p,h,j,s,q,stat);
}

kernel void gl_activate(GL_ARGS, uint i [[thread_position_in_grid]]) {
    float x=F32(p.x)[i];
    float a=x/(1.f+salt_exp(-x));
    F32(p.x)[i]=a*F32(p.y)[i];
}

kernel void gl_tap(GL_ARGS, uint i [[thread_position_in_grid]]) {
    int r=int(p.m+i/6656)-int(p.n);
    if(r>=2047) invalid(status);
    else if(r>=0) F32(p.y)[uint(r)*33280+p.z*6656+i%6656]=F32(p.x)[i];
}

kernel void gl_softcap(GL_ARGS, uint i [[thread_position_in_grid]]) {
    if(i>=p.n) return;
    float v=F32(p.x)[i]*0.19611613513818404f;
    F32(p.x)[i]=20.f*salt_tanh(v/20.f);
}

// Ascending token ID breaks ties. Each lane scans its strided vocabulary;
// only the 16 winning IDs cross the rotating selector-table boundary.
kernel void gl_pick(GL_ARGS, uint t [[threadgroup_position_in_grid]],
                    uint j [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[8], prior;
    threadgroup uint ids[8], prev;
    if(!j) {prior=INFINITY;prev=0;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint rank=0;rank<p.n;rank++) {
        float best=-INFINITY;
        uint id=202048;
        for(uint i=j;i<202048;i+=256) {
            float x=F32(p.x)[202048*t+i];
            if(!isfinite(x)) invalid(status);
            if((x<prior || (x==prior && i>prev)) && x>best) {best=x;id=i;}
        }
        float peak=simd_max(best);
        id=simd_min(best==peak ? id : 202048u);
        if(!lane) {scores[j/32]=peak;ids[j/32]=id;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!j) {
            float top=scores[0];uint win=ids[0];
            for(uint k=1;k<8;k++) if(scores[k]>top || (scores[k]==top && ids[k]<win)) {
                top=scores[k];win=ids[k];
            }
            if(win>=202048) invalid(status);
            I32(p.y)[t*p.n+rank]=int(win);
            prev=win;prior=top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Coefficient weights live in the bank; selector weights in the work arena.
// BF16 matvec uses 2,4,1 (distinct from W4A16's 4,2,1).
kernel void gl_coef(GL_ARGS, device const ushort *weight [[buffer(3)]],
                   uint2 i [[thread_position_in_grid]]) {
    uint r=i.x/8;
    float s=0;
    for(uint k=i.x%8;k<6656;k+=8) {
        float term=gl_bf(weight[r*6656+k])*F32(p.x)[i.y*6656+k];
        s+=term;
    }
    s+=simd_shuffle_xor(s,2);
    s+=simd_shuffle_xor(s,4);
    s+=simd_shuffle_xor(s,1);
    if(!(i.x%8)) F32(p.y)[i.y*p.n+r]=p.m?round_bf16(s+0.f):s+0.f;
}

kernel void gl_conv(GL_ARGS, uint i [[thread_position_in_grid]]) {
    uint j=i%6656;
    device float *x=F32(p.x), *c=F32(p.z)+(i/6656)*1664, *k=F32(p.w);
    float v=(k[j]+c[j/16])*x[i];
    if(i>=6656) {float t=(k[6656+j]+c[416+j/16])*x[i-6656];v+=t;}
    if(p.m) F32(p.y)[i]+=v; else F32(p.y)[i]=v;
}

kernel void gl_choose(GL_ARGS, device const ushort *from [[buffer(3)]],
                     device const ushort *to [[buffer(4)]], uint j [[thread_index_in_threadgroup]],
                     uint group [[threadgroup_position_in_grid]]) {
    threadgroup float scores[16];
    threadgroup uint previous;
    uint start=0;
#ifdef GL_METAL_TREE
    // Group zero retains the original greedy spine. Other groups score one
    // conditional shortlist each, using the already bound codebook rows.
    if(group>1) start=1+(group-2)/16;
#endif
    if(!j) { previous=0; if(!group) I32(p.w)[0]=int(p.u); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=start;t<p.n;t++) {
        uint at=t*16+j;
        uint dst=uint(I32(p.y)[at]);
        uint src=group ? group-1 : previous;
        if(p.m) src=previous ? uint(I32(p.y)[previous-1]) : p.u;
        if(dst>=202048 || src>=202048) { invalid(status); dst=0;src=0; }
        float edge=0.f;
        for(uint k=0;k<256;k++) {
            float left=gl_bf(from[src*256+k])*F32(p.z)[t*256+k];
            float v=left*gl_bf(to[(p.m?dst:at)*256+k]);
            edge+=v;
        }
        scores[j]=F32(p.x)[t*202048+dst]+edge;
        if(!isfinite(scores[j])) invalid(status);
#ifdef GL_METAL_TREE
        if(group) {
            F32(p.tree)[(group-1)*16+j]=scores[j];
            return;
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!j) {
            uint best=0;
            for(uint k=1;k<16;k++) if(scores[k]>scores[best]) best=k;
            previous=1+t*16+best;
            I32(p.w)[t+1]=I32(p.y)[previous-1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
