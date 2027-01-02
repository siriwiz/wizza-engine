bool draft = false;
half *dkv[5]{};
byte_t *dkv4_q8 = nullptr, *dkv4_cold = nullptr;
bool mixed_draft = false;
bool kv_q8 = false;
float *taps = nullptr;
int *candidates = nullptr, *draft_map = nullptr;
cudaGraphExec_t drafter[MAX_DRAFT]{}, commits[B]{};
int capacity(int i) { return i == 4 ? ctx : 4096; }

void inject_prefix(int n, bool skip_sliding = false) {
    int saved=lanes;
    lanes=n;
    if(mtp_prev) mtp_projection(false);
    last=nullptr;
    prefix="d.";
    auto x=tmp, enc=x+n*P, kv=enc+n*P;
    scatter_taps<<<dim3(60,n),256,0,stream>>>(taps,x);
    mm("fc",x,kv);
    DraftKV matrices{};
    bool fused=!skip_sliding;
    for(int i=0;i<5;i++) {
        prefix="d.blk."+to_string(i)+".";
        matrices.w[2*i]=wt("attn_k.weight");
        matrices.w[2*i+1]=wt("attn_v.weight");
        fused=fused && matrices.w[2*i].type==2 && matrices.w[2*i+1].type==2;
    }
    prefix="d.";
    norm<<<grid(1),256,0,stream>>>(kv,nullptr,f("enc.output_norm.weight"),enc,E,1e-6f,nullptr,P,fused?quantbuf:nullptr);
    if(fused) {
        if(n==1) project_draft_kv_m<1><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==2) project_draft_kv_m<2><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==3) project_draft_kv_m<3><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==4) project_draft_kv_m<4><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==5) project_draft_kv_m<5><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==6) project_draft_kv_m<6><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==7) project_draft_kv_m<7><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(n==8) project_draft_kv_m<8><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf,kv);
        else if(has_tc && n>=16) {
            project_draft_kv_tc<16><<<dim3(32,10,(n+15)/16),128,0,stream>>>(matrices,quantbuf,kv,n);
        } else {
            for(int t0=0;t0<n;t0+=8) {
                int cur=min(8,n-t0);
                if(cur==8) project_draft_kv_m<8><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf+t0*2048,kv+t0*P);
                else if(cur==4) project_draft_kv_m<4><<<dim3(128,10),256,0,stream>>>(matrices,quantbuf+t0*2048,kv+t0*P);
                else project_draft_kv<<<dim3(128,10,cur),256,0,stream>>>(matrices,quantbuf+t0*2048,kv+t0*P);
            }
        }
    }
    for(int i=0;i<5;i++) {
        if(skip_sliding && i<4) continue;
        prefix="d.blk."+to_string(i)+".";
        float *k=kv+(fused ? 2048*i:0);
        if(!fused) {
            mm("attn_k",enc,k);
            mm("attn_v",enc,k+1024);
        }
        dn<<<grid(8),128,0,stream>>>(k,f("attn_k_norm.weight"),step,0,i<4);
        if (i == 4 && kv_q8 && dkv4_q8)
            inject_kv_q8<<<grid(32),32,0,stream>>>(dkv4_q8,dkv4_cold,mixed_draft ? DKV_RECENT : capacity(i),step,k,k+1024);
        else
            inject_kv<<<grid(8),256,0,stream>>>(dkv[i],capacity(i),step,k,k+1024);
    }
    last=nullptr;
    lanes=saved;
}

void draft_graph(int window) {
    last=nullptr;
    // Preserve the original draft graph for 1-3. A wide proposal
    // uses one independent pass and never advances target state.
    const int span=window<4 ? 4 : window+1;
    lanes=span;
    auto T=[&](int i){return tmp+i*span*P;};
    float *x=T(0), *normalized=T(1), *dyn=T(2), *y=T(3), *q=T(4), *k=T(5),
          *v=T(6), *a=T(7), *o=T(8);
    prefix="";
    embed_any<<<dim3(12,span),256,0,stream>>>(wt("token_embd.weight"),candidates,x,1);
    for(int l=0;l<5;l++) {
        prefix="d.blk."+to_string(l)+".";
        for(string part: {"attn","ffn"}) {
            bool q_conv = uses_act(wt(part+"_conv_proj.weight"));
            norm<<<grid(1),256,0,stream>>>(x,nullptr,f(part+"_norm.weight"),normalized,E,1e-6f,nullptr,P,q_conv?quantbuf:nullptr);
            last = q_conv ? normalized : nullptr;
            mm(part+"_conv_proj",normalized,dyn);
            auto base=f(part+"_conv_base");
            if(part=="attn") {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) || uses_act(wt("attn_v.weight"));
                temporal<<<dim3(12,span),256,0,stream>>>(normalized,base,dyn,y,0,need_q?quantbuf:nullptr);
                last = need_q ? y : nullptr;
                CU(cudaEventRecord(aux_fork, stream));
                CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                mm("attn_q", y, q, 0, 0, stream);
                mm("attn_k", y, k, 0, 0, aux);
                mm("attn_v", y, v, 0, 0, aux);
                CU(cudaEventRecord(aux_join, aux));
                CU(cudaStreamWaitEvent(stream, aux_join, 0));
                last = need_q ? y : nullptr;
                dn<<<grid(24),128,0,stream>>>(q,f("attn_q_norm.weight"),step,1,l<4);
                dn<<<grid(8),128,0,stream>>>(k,f("attn_k_norm.weight"),step,1,l<4);
                if (l == 4 && mixed_draft)
                    df_attention_q8<true><<<dim3(24,span),256,0,stream>>>(dkv4_q8,dkv4_cold,capacity(l),step,q,k,v,a,false);
                else if (l == 4 && kv_q8 && dkv4_q8)
                    df_attention_q8<false><<<dim3(24,span),256,0,stream>>>(dkv4_q8,nullptr,capacity(l),step,q,k,v,a,false);
                else
                    df_attention<<<dim3(24,span),256,0,stream>>>(dkv[l],capacity(l),step,q,k,v,a,l<4);
                mm("attn_output",a,o);
            } else {
                bool need_q = uses_act(wt("ffn_up.weight")) || uses_act(wt("ffn_gate.weight"));
                temporal<<<dim3(12,span),256,0,stream>>>(normalized,base,dyn,y,0,need_q?quantbuf:nullptr);
                last = need_q ? y : nullptr;
                CU(cudaEventRecord(aux_fork, stream));
                CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                mm("ffn_up", y, a, 0, 0, stream);
                mm("ffn_gate", y, q, 0, 0, aux);
                CU(cudaEventRecord(aux_join, aux));
                CU(cudaStreamWaitEvent(stream, aux_join, 0));
                last = need_q ? y : nullptr;
                bool q_dn = uses_act(wt("ffn_down.weight"));
                swiglu<<<grid(48),256,0,stream>>>(a,q,q_dn?quantbuf:nullptr);
                last = q_dn ? a : nullptr;
                mm("ffn_down",a,o);
            }
            temporal<<<dim3(12,span),256,0,stream>>>(o,base,dyn,x,1);
        }
    }

    // The checkpoint attends over the selected proposal block. Prune only
    // output heads and verification rows, never its internal attention.
    lanes=window;
    last=nullptr;
    prefix="d.";
    norm<<<grid(1),256,0,stream>>>(x+P,nullptr,f("output_norm.weight"),normalized,E,1e-6f);
    if(hints) hint_signature<<<1,32,0,stream>>>(hints,normalized,candidates);
    mm("selector_hidden",normalized,y);
    prefix="";
    float *logits=T(4);
    constexpr int DRAFT_ROWS=CORE+EXTRA;
    mm("output",normalized,logits,0,DRAFT_ROWS);
    auto first=reinterpret_cast<Key*>(T(0));
    auto second=reinterpret_cast<Key*>(T(1));
    int *ids32=candidates+R+MAX_DRAFT;
    draft_rank<true,V><<<dim3(DRAFT_ROWS/1024,window),128,0,stream>>>(logits,nullptr,first,nullptr);
    draft_rank<false,DRAFT_ROWS/32><<<dim3(DRAFT_ROWS/32768,window),128,0,stream>>>(nullptr,first,second,nullptr);
    draft_rank<false,DRAFT_ROWS/1024><<<dim3(1,window),128,0,stream>>>(nullptr,second,nullptr,ids32);
    prefix="d.";
    int *global_ids=ids32+32*MAX_DRAFT;
    map_choices<<<window,32,0,stream>>>(ids32,draft_map,global_ids);
    auto successor=T(2), previous=T(0), bonus=T(1);
    selector_vectors<<<32*window,256,0,stream>>>(wt("selector_successor.weight"),global_ids,successor);
    for(int t=0;t<window;++t) {
        selector_vectors<<<1,256,0,stream>>>(wt("selector_predecessor.weight"),candidates+t,previous);
        pairwise<<<32,256,0,stream>>>(y+t*P,previous,successor+t*32*256,bonus);
        draft_choice<<<1,32,0,stream>>>(logits+t*V,ids32+t*32,bonus,global_ids+t*32,candidates+t+1,reinterpret_cast<float*>(candidates+R+t));
    }
    lanes=1;
    last=nullptr;
}
void finish_capture(cudaGraphExec_t &exec) {
    cudaGraph_t graph;
    CU(cudaStreamEndCapture(stream,&graph));
    auto result=cudaGraphInstantiate(&exec,graph,0);
    CU(cudaGraphDestroy(graph));
    CU(result);
}
int propose(int anchor,int *out,int window=B-1,bool adaptive=false) {
    if (!draft || pending || pos<1 || anchor<0 || anchor>=V || window<1 || window>MAX_DRAFT)
        throw runtime_error("invalid DFlash2 request");
    auto &g=drafter[window-1];
    if(!g) {
        CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        draft_graph(window);
        finish_capture(g);
    }
    int input[R]; std::fill_n(input,R,999); input[0]=anchor;
    CU(cudaMemcpyAsync(candidates,input,sizeof(input),cudaMemcpyHostToDevice,stream));
    CU(cudaGraphLaunch(g,stream));
    // Transfer just the proposed ids and their confidence, once per graph.
    Proposals &result=*host_draft;
    static_assert(sizeof(result)==2*MAX_DRAFT*sizeof(int));
    CU(cudaMemcpyAsync(&result,candidates+1,sizeof(result),cudaMemcpyDeviceToHost,stream));
    wait_target();
    static float conf_hi = -1.f;
    if (conf_hi < 0.f) {
        conf_hi = 0.42f;
        if (const char *ev = getenv("WIZZA_NEMO_DRAFT_CONF")) {
            float v = float(atof(ev));
            if (v > 0.f && v < 1.f) conf_hi = v;
        }
    }
    const float conf_thresh = (window > 3) ? conf_hi : 0.50f;
    float cumulative=1.f;
    for(int i=0;i<window;i++) {
        cumulative*=result.prob[i];
        // Only choose how many positions to verify. A low-confidence anchor
        // falls back to a regular target step, with the same sampler state.
        if(adaptive && !(cumulative>=conf_thresh)) return i;
        out[i]=result.ids[i];
    }
    return window;
}
