// Deterministic quantized projection regression. Compare binary outputs across workers.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
static void require(bool ok){ if(!ok) { fprintf(stderr,"graph assertion failed\n");exit(2); } }
int main(int argc,char** argv) {
    require(argc>=2);
    auto gpu=ggml_backend_cuda_init(0);
    require(gpu!=nullptr);
    FILE* file=fopen(argv[1],"wb");
    require(file!=nullptr);
    std::mt19937 rng(1459);
    for (const ggml_type type : { GGML_TYPE_IQ1_S,GGML_TYPE_IQ2_S,GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_XXS,
            GGML_TYPE_IQ3_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ4_NL,GGML_TYPE_IQ4_XS,GGML_TYPE_MXFP4,GGML_TYPE_NVFP4,
            GGML_TYPE_Q1_0,GGML_TYPE_Q2_0,GGML_TYPE_Q2_K,GGML_TYPE_Q3_K,GGML_TYPE_Q4_0,GGML_TYPE_Q4_1,
            GGML_TYPE_Q4_K,GGML_TYPE_Q5_0,GGML_TYPE_Q5_1,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q8_0 }) {
        // A first run need only validate the types present in this GGUF.
        if (argc>2 && !(std::strtoull(argv[2], nullptr, 16) & (1ULL << unsigned(type)))) continue;
        const int k=4096, m=1024;
        const auto bytes=ggml_row_size(type,k)*m;
        std::vector<unsigned char> w(bytes),back(bytes);
        // Bound every possible FP16 exponent. Keep nontrivial quant codes.
        for (auto &b:w) b=(rng()%32)+0x20;
        if(type==GGML_TYPE_MXFP4)for(size_t i=0;i<bytes;i+=ggml_type_size(type))w[i]=125;
        for (int col:{1,2,4,8,15,32,127,256}) {
            for(int f=0;f<=int(col==1||col==32);++f) {
                auto ctx=ggml_init({4<<20,nullptr,true});
                auto weight=ggml_new_tensor_2d(ctx,type,k,m);
                ggml_set_name(weight,"blk.4.ffn_up.weight");
                auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,col);
                auto scale=type==GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1) : nullptr;
                auto z=ggml_mul_mat_ext(ctx,weight,x,scale,nullptr);
                ggml_tensor *gate=nullptr;
                if(f){
                    gate=ggml_new_tensor_2d(ctx,type,k,m);
                    ggml_set_name(gate,"blk.4.ffn_gate.weight");
                    z=ggml_swiglu_split(ctx,ggml_mul_mat_ext(ctx,gate,x,scale,nullptr),z);
                }
                auto graph=ggml_new_graph(ctx);
                ggml_build_forward_expand(graph,z);
                auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
                require(buf!=nullptr);
                std::vector<float> input(k*col), y(m*col);
                for (auto& v:input)v=(int(rng()%4001)-2000)/2048.f;
                float one=1.f;
                if(scale)ggml_backend_tensor_set(scale,&one,0,4);
                ggml_backend_tensor_set(weight,w.data(),0,bytes);
                if(gate)ggml_backend_tensor_set(gate,w.data(),0,bytes);
                if(col==1){
                    ggml_backend_tensor_get(weight,back.data(),0,bytes);
                    require(!memcmp(back.data(),w.data(),bytes));
                }
                ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
                fprintf(stderr,"case %s %d %d\n",ggml_type_name(type),col,f);fflush(stderr);
                for(int j=0;j<3;++j)require(ggml_backend_graph_compute(gpu,graph)==GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(z,y.data(),0,y.size()*4);
                for(float v:y)require(std::isfinite(v));
                require(fwrite(y.data(),4,y.size(),file)==y.size());
                std::vector<double> times;
                for(int i=0;i<3;i++){
                    auto t=std::chrono::steady_clock::now();
                    for(int j=0;j<10;++j)require(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(gpu);
                    times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/10);
                }
                std::sort(times.begin(),times.end());
                printf("%s %d %d %d %.3f\n",ggml_type_name(type),col,f,int(weight->extra!=nullptr),times[1]);fflush(stdout);
                ggml_backend_buffer_free(buf);ggml_free(ctx);
            }
        }
    }
    fclose(file);ggml_backend_free(gpu);
}
