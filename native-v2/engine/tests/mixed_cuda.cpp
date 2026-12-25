// Qwen4 / Flash Next direct GGUF layouts. No model files needed.
#include "wizza/kernels/ngram.hpp"
#include "wizza/mixed_gu.hpp"
#include "wizza/kernels/iq_kernels.hpp"
#include "wizza/kernels/cpu/native_expert.hpp"
#include "wizza/quant/dequant.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>
#include <tuple>
using namespace wizza::kernels;
namespace q = wizza::quant;
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Dev {
    T *p;
    explicit Dev(size_t n) { check(cudaMalloc(&p, sizeof(T)*n)); }
    void put(const T *v, size_t n) { check(cudaMemcpy(p,v,sizeof(T)*n,cudaMemcpyHostToDevice)); }
    void get(T *v, size_t n) { check(cudaMemcpy(v,p,sizeof(T)*n,cudaMemcpyDeviceToHost)); }
    ~Dev() { cudaFree(p); }
};
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// Execute every ordered raw GGUF pair, including the actual interleaved
// prefill path. Keep data per role invariant as its partner changes.
void all_pairs(int n, int m) {
    std::vector<int> types;
    for(int s=0;s<64;++s) if(wizza::split_slot(s)) types.push_back(s);
    require(types.size()==29,"missing GGUF slots");
    std::vector<float> x(n);
    for(int i=0;i<n;++i) x[i]=(int(i%19)-9)/16.f;
    Dev<float> dx(n),dy(n);
    Dev<unsigned char> act(n/32*36),scratch(native_expert_scratch_bytes(1,m));
    Dev<uint16_t> pf(2*m*n),one(m*n);
    Dev<unsigned long long> gp(1);
    Dev<int> a(3); int arr[]={0,1,1};a.put(arr,3);
    dx.put(x.data(),n);
    quantize_q8_1_rows(dx.p,1,n,act.p,nullptr);
    std::vector<float> seen[2][64];
    std::vector<uint16_t> interleaved(2*m*n),flat(m*n);
    int layouts=0, pairs=0;
    for(int gs:types) for(int us:types) {
        int g=wizza::slot_type(gs),u=wizza::slot_type(us),id=256+64*gs+us;
#define WIZZA_ID(I,G,U) if (g==G && u==U) id=I;
        WIZZA_MIXED_GU(WIZZA_ID)
#undef WIZZA_ID
        for(int ds:types) {
            const int d=wizza::slot_type(ds);
            const int gu=g==u && g!=40 && d!=40 ? g : id;
            const bool fits=native_expert_supported(g,d,n,m);
            require(fits==native_expert_supported(gu,d,n,m),"down alignment");
            if(!fits) continue;
            cpu::NativeFmt f{}; std::string why;
            if(!cpu::native_fmt(gu,d,n,m,f,why))throw std::runtime_error(why);
            const auto L=native_expert_layout(gu,d,n,m);
            require(L.up_off==f.up_off && L.down_off==f.down_off && L.bytes==f.bytes &&
                    !L.tail_off && !f.tail_off && L.bytes==L.down_off+L.d_row*n,
                    "raw GGUF byte range");
            ++layouts;
        }
        const int d=g==u ? 40 : 8;  // force split even for the diagonal
        const auto L=native_expert_layout(id,d,n,m);
        cpu::NativeFmt f{}; std::string why;
        if(!cpu::native_fmt(id,d,n,m,f,why))throw std::runtime_error(why);
        printf("raw %d/%d/%d\n",g,u,d);
        std::vector<unsigned char> b(L.bytes);
        for(auto [type,lo,hi]: {std::tuple{g,size_t(0),L.up_off},std::tuple{u,L.up_off,L.down_off},
                                std::tuple{d,L.down_off,L.bytes}}) {
            size_t stride=type>=144?iq_row_bytes(type,128):q::type_info(type)->bytes;
            require(stride && (hi-lo)%stride==0,"stride");
            for(size_t i=lo;i<hi;i+=stride) {
                for(size_t j=0;j<stride;++j)b[i+j]=1+(i-lo+j)%7;
                if(type==39)b[i]=117;
                else if(type!=29 && type!=40){
                    size_t j=i+((type==11||type==14)?stride-2:type==10?stride-4:0);
                    b[j]=0;b[j+1]=0x14;
                }
            }
        }
        std::vector<unsigned char> ca(cpu::kNativeActBytes);
        cpu::native_quant_act(f,x.data(),ca.data());
        const void* ap[]={ca.data()}; std::vector<float> ff(m,NAN);float* fp[]={ff.data()};
        cpu::native_gu_rows(f,b.data(),ap,1,fp,0,m);
        for(float val:ff)require(std::isfinite(val),"CPU gate/up");
        Dev<unsigned char> weights(L.bytes);weights.put(b.data(),b.size());
        unsigned long long ptr=(unsigned long long)weights.p; gp.put(&ptr,1);
        check(cudaMemset(dy.p,0xff,n*sizeof(float)));
        check(cudaMemset(scratch.p,0xff,2*m*sizeof(float)));
        native_expert_grouped(L,gp.p,a.p,a.p+2,a.p,a.p,1,1,act.p,scratch.p,dy.p,nullptr);
        std::vector<float> vals(n),gu(2*m);
        dy.get(vals.data(),n);
        for(float val:vals)require(std::isfinite(val),"CUDA down");
        check(cudaMemcpy(gu.data(),scratch.p,2*m*sizeof(float),cudaMemcpyDeviceToHost));
        iq_dequant_gu_f16(id,weights.p,weights.p+L.up_off,m,n,pf.p,nullptr);
        pf.get(interleaved.data(),interleaved.size());
        for(int side=0;side<2;++side) {
            const int type=side?u:g;
            iq_dequant_f16(type,weights.p+(side?L.up_off:0),m*n,one.p,nullptr);
            one.get(flat.data(),flat.size());
            auto& ref=seen[side][side?us:gs];
            if(ref.empty())ref.assign(gu.begin()+side*m,gu.begin()+(side+1)*m);
            for(int r=0;r<m;++r){
                require(std::isfinite(ref[r]) && ref[r]==gu[side*m+r],"CUDA partner changed dot");
                require(!memcmp(&flat[r*n],&interleaved[(2*r+side)*n],2*n),"interleaved prefill");
            }
        }
        ++pairs;
    }
    printf("PASS %d ordered raw gate/up pairs, %d aligned layouts\n",pairs,layouts);
}
int main(int argc,char** argv) try {
    constexpr int n=int(wizza::core::kCompiledGeometry.n_embd), m=int(wizza::core::kCompiledGeometry.n_ff);
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc==2 && !strcmp(argv[1],"--all-pairs")) { all_pairs(n,m); return 0; }
    int layouts=0, split=0;
    for(int g=0;g<=149;++g) for(int d=0;d<=149;++d) {
        if(!native_expert_supported(g,d,n,m)) continue;
        auto verify=[&](int id) {
            cpu::NativeFmt f{}; std::string why;
            if (!cpu::native_fmt(id,d,n,m,f,why)) throw std::runtime_error(why);
            const auto L=native_expert_layout(id,d,n,m);
            require(f.bytes==L.bytes && f.up_off==L.up_off && f.down_off==L.down_off &&
                    f.act_bytes<=cpu::kNativeActBytes,"CPU/GPU layout mismatch");
        };
        verify(g);
        ++layouts;
        if(g>=43 || g==40 || d==40) continue;
        for(int u=2;u<=42;++u) {
            if(u==g || u==40 || !native_expert_supported(u,d,n,m)) continue;
            int id=256+64*g+u;
            require(native_expert_supported(id,d,n,m),"missing split format");
            verify(id);
            ++split;
        }
    }
    printf("CPU/CUDA layouts %d homogeneous, %d ordered mixed\n",layouts,split);
    require(layouts>400 && split>5000,"unexpected quant coverage");
    for(int i=0;i<ple_format_count();++i) {
        auto& fmt=ple_formats()[i];
        require(int(fmt.id)==i && fmt.row_bytes<=PLE_ROW_BYTES_MAX,"PLE format registry");
        std::vector<uint8_t> row(fmt.row_bytes,0);
        std::vector<float> out(PLE_HEAD_DIM+1,NAN);
        if(fmt.id==PleFormat::Q4_1)
            for(int j=0;j<PLE_HEAD_DIM/32;++j) {
                row[20*j+1]=0x3c; row[20*j+3]=0xc0;
                for(int k=4;k<20;++k) row[20*j+k]=0x53;
            }
        fmt.dequant(row.data(),1.f,out.data());
        for(int j=0;j<PLE_HEAD_DIM;++j) {
            require(std::isfinite(out[j]),"PLE missing output");
            if(fmt.id==PleFormat::Q4_1) require(out[j]==(j%32<16?1.f:3.f),"Q4_1 direct");
        }
        require(std::isnan(out.back()),"PLE row overrun");
    }
    require((ple_format_for_type("Q2_0")!=nullptr)==(n==2048),"PLE alignment");
    printf("PLE rows %d\n",ple_format_count());
    std::mt19937 rng(42);
    std::vector<float> x(n);
    for(int i=0;i<n;++i) x[i]=float(i%32?int(rng()%31)-15:127);
    Dev<float> dx(n),dy(n);
    Dev<unsigned char> act(n/32*36);
    dx.put(x.data(),n);
    quantize_q8_1_rows(dx.p,1,n,act.p,nullptr);
    // Distinct ordered formats in the 24 v6 GSQ/RCO tensor directories.
    const std::pair<int,int> formats[] = {
        {8,8}, {8,14}, {12,13}, {13,13}, {13,14}, {14,14}, {16,16},
        {16,17}, {16,18}, {16,19}, {16,21}, {16,22}, {17,17}, {17,18},
        {17,21}, {17,22}, {18,17}, {18,18}, {18,21}, {19,16}, {19,19},
        {19,22}, {21,16}, {21,17}, {21,18}, {21,21}, {21,22}, {22,18},
        {22,21}, {22,22}, {23,12}, {23,13}, {29,16}, {29,17}, {29,19},
        {29,21}, {29,22}, {29,29}, {200,13}, {201,13}, {202,14}, {203,14},
        {204,14}, {205,8}, {205,14}, {206,19}, {207,19}, {208,22}, {209,22},
        {210,22}, {211,22}, {212,17}, {212,22}, {213,17},
    };
    std::vector<std::pair<int,int>> cases;
    if constexpr (m == 512) cases.assign(std::begin(formats),std::end(formats));
    else {
        require(!native_expert_supported(200,12,n,m),"unaligned down accepted");
        for(int id=200;id<=213;++id) cases.emplace_back(id,8);
    }
    for (auto [g,u] : {std::pair{8,12}, {12,8}, {14,17}, {17,14}, {23,13}, {21,19}})
        cases.emplace_back(256+64*g+u,8);
    for(auto [id,d]:cases) {
        const int g=wizza::gu_role(id,false), u=wizza::gu_role(id,true);
        printf("gate %d  up %d  down %d\n",g,u,d);
        require(native_expert_supported(id,d,n,m),"missing GPU support");
        cpu::NativeFmt f{}; std::string err;
        if(!cpu::native_fmt(id,d,n,m,f,err)) throw std::runtime_error(err);
        const auto L=native_expert_layout(id,d,n,m);
        require(L.up_off==f.up_off && L.down_off==f.down_off && L.bytes==f.bytes &&
                L.up_off==iq_row_bytes(g,n)*m && L.down_off-L.up_off==iq_row_bytes(u,n)*m,
                "wrong gate/up boundaries");
        Dev<unsigned char> weights(L.bytes),scratch(native_expert_scratch_bytes(1,m));
        std::vector<unsigned char> b(L.bytes);
        for(auto [t,lo,hi]: {std::tuple{g,size_t(0),L.up_off},std::tuple{u,L.up_off,L.down_off},
                            std::tuple{d,L.down_off,L.bytes}}) {
            const size_t stride=q::type_info(t)->bytes;
            for(size_t i=lo;i<hi;i+=stride) {
                for(size_t k=0;k<stride;++k)b[i+k]=rng()&255;
                if(t==29) {
                    for(int k=0;k<4;k++) b[i+49+2*k]=(b[i+49+2*k]&15)|(((0x1400>>(4*k))&15)<<4);
                } else {
                    const size_t j=i+(t==14?stride-2:0);
                    b[j]=0;b[j+1]=0x14;
                    if (t==12 || t==13){b[j+2]=0;b[j+3]=0x10;}
                }
            }
        }
        const bool compare=(id==12 && d==13) || (id==13 && (d==13 || d==14)) || (id==23 && d==12);
        // The original stress vector uses +127 in every 32-value group to
        // make mixed MMVQ reconstruction exact. Run it AND a normalized
        // input on these pairs. The stress case can saturate FP16 block sums.
        for (int pass=0;pass<=(int)compare;pass++) {
            std::vector<float> input=x;
            if(pass) for(float& v:input)v/=128.0f;
            dx.put(input.data(),n);
            quantize_q8_1_rows(dx.p,1,n,act.p,nullptr);
            std::vector<unsigned char> ca(cpu::kNativeActBytes);
            cpu::native_quant_act(f,input.data(),ca.data());
            const void* ap[]={ca.data()};
            std::vector<float> ff(m,NAN);
            float* fp[]={ff.data()};
            cpu::native_gu_rows(f,b.data(),ap,1,fp,0,m);
            for(float val:ff)require(std::isfinite(val),"invalid CPU expert result");
            weights.put(b.data(),b.size());
            unsigned long long ptr=(unsigned long long)weights.p;
            Dev<unsigned long long> gp(1);gp.put(&ptr,1);
            Dev<int> a(3);int arr[]={0,1,1};a.put(arr,3);
            check(cudaMemset(dy.p,0xff,n*sizeof(float)));
            native_expert_grouped(L,gp.p,a.p,a.p+2,a.p,a.p,1,1,act.p,scratch.p,dy.p,nullptr);
            std::vector<float> vals(n),gu(2*m),ref(n);
            dy.get(vals.data(),n);
            for(float val:vals)require(std::isfinite(val),"invalid down output");
            if (compare) {
                // CPU q8_K and CUDA q8_1 use different activation scales. Check the
                // full down projection numerically, never claim bitwise equivalence.
                std::vector<unsigned char> hq(f.h_bytes);
                cpu::native_quant_h(f,ff.data(),hq.data());
                const void* hp[]={hq.data()};
                float* rp[]={ref.data()};
                cpu::native_down_rows(f,b.data(),hp,1,rp,0,n);
                double error=0,energy=0;
                for(int i=0;i<n;++i) {
                    double delta=double(ref[i])-vals[i];
                    error+=delta*delta;
                    energy+=double(ref[i])*ref[i];
                }
                const double rel=std::sqrt(error/energy);
                double peak=0;
                for(int j=0;j<m;j+=32) {
                    double sum=0;
                    for(int k=0;k<32;k++) sum+=ff[j+k];
                    peak=std::max(peak,std::abs(sum));
                }
                printf("CPU/GPU %d/%d normalized=%d peak_sum=%.1f relative L2 %.6f\n",id,d,pass,peak,rel);
                require(std::isfinite(rel),"nonfinite CPU/GPU drift");
                if(pass || peak<=65504.0) {
                    require(rel<0.02,"CPU/GPU numerical drift");
                } else if(rel>=0.02) {
                    puts("WARNING: synthetic overflow case outside the 2% CPU/GPU tolerance");
                }
                if (pass) continue;
            }
            check(cudaMemcpy(gu.data(),scratch.p,2*m*sizeof(float),cudaMemcpyDeviceToHost));
            Dev<uint16_t> pf(2*m*n),one(m*n);
            iq_dequant_gu_f16(id,weights.p,weights.p+L.up_off,m,n,pf.p,nullptr);
            std::vector<uint16_t> interleaved(2*m*n),flat(m*n);
            pf.get(interleaved.data(),interleaved.size());
            for(int side=0;side<2;++side){
                const int t=side?u:g;
                const size_t base=side?L.up_off:0;
                iq_dequant_f16(t,weights.p+base,m*n,one.p,nullptr);
                one.get(flat.data(),flat.size());
                // The existing IQ2 CUDA dot uses integer division per 32 values
                // (SplitLs2), unlike dequantize-to-float then dot. Check both:
                // exact single-format MMVQ parity and an independent CPU reconstruction.
                const bool iq2 = t==16 || t==17 || t==22;
                std::vector<float> single(m);
                if(iq2 && g!=u) {
                    iq_mmvq(t,weights.p+base,act.p,dy.p,n,m,1,nullptr);
                    dy.get(single.data(),m);
                }
                for(int r=0;r<m;++r){
                    require(!memcmp(&flat[r*n],&interleaved[(2*r+side)*n],2*n),"prefill mismatch");
                    if(g==u) continue; // homogeneous fused paths need not materialize scratch
                    require(q::dequant_row(q::Type(t),b.data()+base+iq_row_bytes(t,n)*r,ref.data(),n),"cpu reference");
                    double dot=0;
                    if (iq2) {
                        require(single[r]==gu[side*m+r],"mixed vs standalone IQ2 dot");
                        // Synthetic weights set d=2^-10, activations have unit scale.
                        for(int j=0;j<n;j+=32) {
                            double a0=0,a1=0;
                            for(int k=0;k<16;++k) {
                                a0+=ref[j+k]*x[j+k];
                                a1+=ref[j+k+16]*x[j+k+16];
                            }
                            if(t==16) {dot+=std::trunc((a0+a1)*1024)/1024;continue;}
                            size_t pos=base+iq_row_bytes(t,n)*r+(j/256)*q::type_info(t)->bytes;
                            int scale=b[pos+q::type_info(t)->bytes-8+(j/32)%8];
                            int lo=scale&15, hi=scale>>4;
                            int s0=int(std::round(a0*8192/(2*lo+1)));
                            int s1=int(std::round(a1*8192/(2*hi+1)));
                            dot+=((s0*lo+s1*hi+(s0+s1)/2)/4)/1024.;
                        }
                    } else for(int j=0;j<n;++j)dot+=ref[j]*x[j];
                    if(!(std::abs(dot-gu[side*m+r])<=1e-5*std::max(1.,std::abs(dot)))){
                        printf("type %d row %d reference %.8g gpu %.8g\n",t,r,dot,gu[side*m+r]);
                        throw std::runtime_error("mixed dot mismatch");
                    }
                }
            }
        }
    }
    puts("PASS");
} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
