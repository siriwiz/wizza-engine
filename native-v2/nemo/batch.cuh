// Captured layer-major CUDA work for independent projections across token rows.
// Draft KV is a ring, so write only the accepted prefix, never the rejected suffix.
void batch(const int *input, int n, bool verify, int *best, float *logits) {
    bool is_prefill_n = (!verify && (n == width_max || (n <= prefill_max && (n == 4 || n == 8 || n == 16 || n == 32))));
    if (pending || n <= 1 || (!verify && !is_prefill_n) || (verify && (!(draft || dmtp.active) || n > verify_max || !best)) ||
        n > ctx - pos || (pos < 2048 && pos + n > 2048))
        throw runtime_error("invalid batch or uncommitted verification");
    if (!ensure_kv_for(pos + n)) throw runtime_error("elastic KV growth failed");
    int positions[32];
    for (int t = 0; t < n; ++t) {
        if (input[t] < 0 || input[t] >= V) throw runtime_error("invalid token");
        positions[t] = pos + t;
    }
    auto &g = verify ? batches[pos >= 2048][n - 1]
                     : ((n == 4 || n == 8 || n == 16 || n == 32)
                            ? prefill_graphs[pos >= 2048][n == 4 ? 0 : (n == 8 ? 1 : (n == 16 ? 2 : 3))]
                            : batches[pos >= 2048][0]);
    if (!g) {
        lanes = n;
        CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        forward(pos >= 2048, verify, verify);
        lanes = 1;
        cudaGraph_t graph;
        CU(cudaStreamEndCapture(stream, &graph));
        auto result = cudaGraphInstantiate(&g, graph, 0);
        CU(cudaGraphDestroy(graph));
        CU(result);
    }
    ++clock;
    CU(cudaMemcpyAsync(epoch, &clock, sizeof(int), cudaMemcpyHostToDevice, stream));
    CU(cudaMemcpyAsync(in, input, n*sizeof(int), cudaMemcpyHostToDevice, stream));
    CU(cudaMemcpyAsync(step, positions, n*sizeof(int), cudaMemcpyHostToDevice, stream));
    CU(cudaGraphLaunch(g, stream));
    int *ret=host_ids;
    if (verify) {
        CU(cudaMemcpyAsync(ret, answer, n*1025*sizeof(int), cudaMemcpyDeviceToHost, stream));
        if (logits)
            CU(cudaMemcpyAsync(host_scores, tmp + n*P, n*V*sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    wait_target();
    if(verify && logits) memcpy(logits,host_scores,n*V*sizeof(float));
    if (verify) {
        for (int t = 0; t < n; ++t) {
            last_batch_in[t] = input[t];
            int *a = ret + t*1025;
            if (a[1024]<0 || a[1024]>=1024 || a[a[1024]]<0 || a[a[1024]]>=V)
                throw runtime_error("invalid verification result");
            best[t] = a[a[1024]];
        }
        last_batch_pos = pos;
        pending = n;
    } else {
        if (dmtp.active && n > 0) {
            const int start_t = max(0, n - 1);
            if (pos + start_t > 0 && dmtp.has_valid_h)
                dmtp_ring_ingest_one(input[start_t], dmtp.h_prev, pos + start_t);
            CU(cudaMemcpyAsync(dmtp.h_prev, dmtp_h_buf + size_t(n - 1) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            dmtp.has_valid_h = true;
            dmtp.h_pos_synced = pos + n;
        }
        pos += n;
    }
}
void commit(int n) {
    if (n < 1 || n > pending) throw runtime_error("invalid verified prefix");
    auto &g=commits[n-1];
    if(!g) {
        CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        // Causal attention ignores later KV entries, overwritten on the next pass.
        for (auto &z : l) if (z.branch) {
            auto src = z.branch + (n-1)*(STATE+HIST);
            CU(cudaMemcpyAsync(z.hist, src, HIST*sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CU(cudaMemcpyAsync(z.state, src+HIST, STATE*sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        if(draft && n>1) CU(cudaMemcpyAsync(draft_map,draft_map+(n-1)*EXTRA,EXTRA*sizeof(int),cudaMemcpyDeviceToDevice,stream));
        if(draft) inject_prefix(n);
        stamp_position<<<1,1,0,stream>>>(step,n);
        finish_capture(g);
    }
    CU(cudaGraphLaunch(g,stream));
    CU(cudaStreamSynchronize(stream));
    if (dmtp.active) {
        for (int k = 0; k < n; ++k) {
            const float *hk = (k == 0) ? dmtp.h_prev : (dmtp_h_buf + size_t(k - 1) * E);
            if (last_batch_pos + k > 0 && (k > 0 || dmtp.has_valid_h))
                dmtp_ring_ingest_one(last_batch_in[k], hk, last_batch_pos + k);
            if (dmtp.use_proxy && last_batch_in[k] >= dmtp.base_rows)
                dmtp.note_ctx_token(last_batch_in[k], wt("output.weight"), stream);
        }
        CU(cudaMemcpyAsync(dmtp.h_prev, dmtp_h_buf + size_t(n - 1) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CU(cudaStreamSynchronize(stream));
        dmtp.has_valid_h = true;
        dmtp.h_pos_synced = pos + n;
    }
    pos += n;
    pending = 0;
}

