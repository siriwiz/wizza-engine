// Run two independent projection operations per ordered pair with the same input.
// Compare the complete binary output between packed and ordinary CUDA processes.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>

static void check(bool ok) {
    if (!ok) { std::fprintf(stderr, "projection check failed\n"); std::exit(2); }
}

static void project(ggml_backend_t gpu, ggml_backend_t cpu, ggml_type type, int cols,
                    const std::vector<float> & input, FILE *out, int side) {
    constexpr int k=2048, m=256;
    auto ctx = ggml_init({4<<20,nullptr,true});
    auto w = ggml_new_tensor_2d(ctx,type,k,m);
    ggml_set_name(w, side ? "blk.1.attn_q.weight" : "blk.4.ffn_up.weight");
    auto x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,cols);
    auto scale = ggml_needs_scale(type) ? ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1) : nullptr;
    auto y = ggml_mul_mat_ext(ctx,w,x,scale,nullptr);
    auto backend = ggml_backend_supports_op(gpu,y) ? gpu : cpu;
    check(ggml_backend_supports_op(backend,y));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx,backend);
    check(buf != nullptr);
    std::vector<unsigned char> bytes(ggml_nbytes(w)), copy(bytes.size());
    std::mt19937 rng(822+type+side);
    for (auto &b:bytes) b = (rng()%32)+0x20;
    if (type==GGML_TYPE_MXFP4) for (size_t i=0;i<bytes.size();i+=ggml_type_size(type)) bytes[i]=125;
    if (type==GGML_TYPE_IQ1_M) for (size_t i=0;i<bytes.size();i+=ggml_type_size(type))
        for (size_t j=ggml_type_size(type)-7;j<ggml_type_size(type);j+=2) bytes[i+j]=0x33;
    float one=1.f;
    if (scale) ggml_backend_tensor_set(scale,&one,0,4);
    ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
    ggml_backend_tensor_get(w,copy.data(),0,copy.size());
    check(bytes==copy);
    ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
    check(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float> result(m*cols);
    ggml_backend_tensor_get(y,result.data(),0,result.size()*4);
    bool nonzero=false;
    for(float v:result) {check(std::isfinite(v)); nonzero |= v!=0;}
    check(nonzero);
    check(std::fwrite(result.data(),4,result.size(),out)==result.size());
    std::printf(" %s:%s:%d",ggml_type_name(type),backend==gpu?"cuda":"cpu",int(w->extra!=nullptr && backend==gpu));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    check(argc==2);
    auto gpu=ggml_backend_cuda_init(0);
    auto cpu=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu,2);
    check(gpu && cpu);
    auto out=std::fopen(argv[1],"wb");
    check(out!=nullptr);
    const int types[]={0,1,2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,30,34,35,39,40,41,42,43,143};
    std::mt19937 rng(511);
    for (int a:types) for (int b:types) for(int cols:{1,32}) {
        std::vector<float> input(2048*cols);
        for(auto &v:input) v=(int(rng()%4001)-2000)/2048.f;
        std::fprintf(stderr,"pair %d %d %d\n",a,b,cols);
        std::printf("%d %d %d",a,b,cols);
        project(gpu,cpu,ggml_type(a),cols,input,out,0);
        project(gpu,cpu,ggml_type(b),cols,input,out,1);
        std::puts("");
        std::fflush(stdout);
    }
    std::fclose(out);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
}
