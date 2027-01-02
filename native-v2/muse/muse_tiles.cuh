// Exact IQ2_XS gate/up GEMM, 32 columns per CTA, two ordered K partitions.
// Each warp owns 8 columns. Each quad fetches the 4 bytes it needs for
// operand B directly from the codebook. No shared-memory B transpose.
// The two K16 scales are independent. Preserve the reference FMA order.
#pragma once
template<int M>
__global__ void muse_gate_mma(W gate,W up,const Act *act,float *yg,float *yu,int pitch) {
#if __CUDA_ARCH__ >= 800
    constexpr int T=(M+15)/16;
    const int lane=threadIdx.x&31, warp=threadIdx.x/32, sk=warp&1;
    const int grp=warp/2, x=lane&3, y=lane/4, row=grp*8+y;
    const W &w=blockIdx.y ? up : gate;
    const int nb=w.n/256;
    const byte_t *base=w.p+size_t(blockIdx.x)*nb*2368;
    float sums[T][4]={};
    const unsigned *lut=reinterpret_cast<const unsigned*>(iq2xs_grid);
    const unsigned *mask=reinterpret_cast<const unsigned*>(ksigns_mask);
    for(int blk=sk;blk<nb;blk+=2) {
        const byte_t *p=base+blk*2368;
        const uint2 *u64=reinterpret_cast<const uint2*>(p)+row;
        const float bd=fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t*>(p+2304)+row))*0.25f;
        const uint2 sc2=__ldg(&u64[8*32]);
        const unsigned sc[2]={sc2.x,sc2.y};
#pragma unroll 1
        for(int u=0;u<8;u++) {
            const unsigned pair_sc=(sc[u>>2]>>(8*(u&3)))&255;
            const Act *a=act+size_t(blk*8+u)*ACT_T_STRIDE;
            const uint2 pair=__ldg(&u64[u*32]);
#pragma unroll
            for(int half_i=0;half_i<2;++half_i) {
                const unsigned packed=half_i?pair.y:pair.x;
                const unsigned code=(packed>>(16*(x>>1)))&65535;
                const unsigned bits=__ldg(lut+2*(code&511)+(x&1));
                const unsigned signs=__ldg(mask+2*(code>>9)+(x&1));
                const unsigned b=neg4_nonzero_mask(bits,signs);
                const float s=bd*(0.5f+float((pair_sc>>(half_i*4))&15));
                const float s0=__shfl_sync(0xffffffff,s,8*x);
                const float s1=__shfl_sync(0xffffffff,s,8*x+4);
#pragma unroll
                for(int tile=0;tile<T;++tile){
                    const int t=16*tile+y;
                    const unsigned a0=t<M?__ldg(&a[t].q[4*half_i+x]):0;
                    const unsigned a1=t+8<M?__ldg(&a[t+8].q[4*half_i+x]):0;
                    int d0=0,d1=0,d2=0,d3=0;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        :"+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3):"r"(a0),"r"(a1),"r"(b));
                    if(t<M){
                        float as=__ldg(&a[t].scale);
                        sums[tile][0]=fmaf(s0*float(d0),as,sums[tile][0]);
                        sums[tile][1]=fmaf(s1*float(d1),as,sums[tile][1]);
                    }
                    if(t+8<M){
                        float as=__ldg(&a[t+8].scale);
                        sums[tile][2]=fmaf(s0*float(d2),as,sums[tile][2]);
                        sums[tile][3]=fmaf(s1*float(d3),as,sums[tile][3]);
                    }
                }
            }
        }
    }
    __shared__ float partial[M][2][32];
#pragma unroll
    for(int i=0;i<T;++i){
#pragma unroll
        for(int j=0;j<4;++j) {
            int t=i*16+y+8*(j/2);
            if(t<M) partial[t][sk][grp*8+2*x+(j&1)]=sums[i][j];
        }
    }
    __syncthreads();
    float *out=blockIdx.y?yu:yg;
    for(int t=warp;t<M;t+=8)
        out[t*pitch+blockIdx.x*32+lane]=partial[t][0][lane]+partial[t][1][lane];
#endif
}
inline bool muse_gate_shape(const W &a,const W &b){
    return a.striped && b.striped && a.type==17 && b.type==17 && a.n==6656 &&
           b.n==a.n && a.m==19968 && b.m==a.m;
}
inline void muse_gate_launch(W a,W b,const Act *x,float *y,float *z,int m,cudaStream_t stream){
    const dim3 grid(a.m/32,2);
    switch(m){
#define MUSE_TILE(M) case M: muse_gate_mma<M><<<grid,256,0,stream>>>(a,b,x,y,z,P);break
    MUSE_TILE(4); MUSE_TILE(8); MUSE_TILE(16); MUSE_TILE(32); MUSE_TILE(64); MUSE_TILE(128);
#undef MUSE_TILE
    default:throw runtime_error("Unsupported Muse GEMM tile");
    }
}
