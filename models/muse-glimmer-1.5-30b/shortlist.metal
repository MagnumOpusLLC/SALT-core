// DFlash2 only. Each 256-thread group reads one disjoint vocabulary span
// once. The second dispatch merges 256 sorted lists, never the logits.
// A token outside its local top 16 cannot be in the global top 16.
kernel void gl_shortlist(GL_ARGS, uint2 group [[threadgroup_position_in_grid]],
                         uint j [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint vocab=202048, parts=256, width=16, span=(vocab+parts-1)/parts;
    uint row=group.y, start=group.x*span;
    device float *values=F32(p.z)+row*parts*width*2;
    device int *tokens=I32(p.z)+row*parts*width*2+parts*width;
    threadgroup float scores[8];
    threadgroup uint ids[8], selected;
    float v[4];
    if(!p.m) {
        for(uint k=0;k<4;k++) {
            uint off=j+k*256;
            v[k]=-INFINITY;
            if(off<span && start+off<vocab) {
                float x=F32(p.x)[row*vocab+start+off];
                if(!isfinite(x)) invalid(status);
                else v[k]=x;
            }
        }
    }
    uint cursor=0;
    for(uint rank=0;rank<width;rank++) {
        float best=-INFINITY;
        uint id=vocab;
        if(p.m) {
            uint at=j*width+cursor;
            id=uint(tokens[at]);
            best=values[at];
        } else {
            for(uint k=0;k<4;k++) if(v[k]>best) {
                best=v[k]; id=start+j+k*256;
            }
        }
        float peak=simd_max(best);
        id=simd_min(best==peak ? id : vocab);
        if(!lane) { scores[j/32]=peak; ids[j/32]=id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!j) {
            float top=scores[0]; uint win=ids[0];
            for(uint k=1;k<8;k++) if(scores[k]>top || (scores[k]==top && ids[k]<win)) {
                top=scores[k]; win=ids[k];
            }
            if(win>=vocab) invalid(status);
            if(p.m) I32(p.y)[row*width+rank]=int(win);
            else {
                uint at=group.x*width+rank;
                values[at]=top;
                tokens[at]=int(win);
            }
            selected=win;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next reduction's first barrier protects this read of selected.
        uint win=selected;
        if(p.m) cursor+=uint(win/span==j);
        else for(uint k=0;k<4;k++) if(start+j+k*256==win) v[k]=-INFINITY;
    }
}
