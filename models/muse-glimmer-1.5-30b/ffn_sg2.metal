// Two SIMD groups per threadgroup instead of four. The same reg_panel
// owns 16 output rows by eight tokens per SIMD; only its grid changes.
kernel void gl_ffn_sg2(device const uchar *bank [[buffer(0)]],
    device uchar *work [[buffer(1)]], constant Job &p [[buffer(2)]],
    uint2 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint ordinal=block.x*2u+sg;
    reg_panel<2,1>(bank,work,p,uint2(0,block.y),lane,ordinal);
}
