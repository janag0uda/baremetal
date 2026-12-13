// ============================================================================
// qwen4flash v9 — Bare-Metal Apple M1 Ultra Metal 3.0 DFlash 2 Drafter Kernels
//   Target: RadixArk/Qwen4-35B-A3B-Dflash2 (5 layers, H=2048, FF=6144,
//           16 Q / 2 KV heads, HD=128, window=2048, block=8, conv_k=2, G=128,
//           bilinear candidate selector rank=256, top_k=16)
// ============================================================================

// 1. Embed block of M<=8 tokens from target Q8 embed_tokens into FP32 [M, 2048]
kernel void df_embed_block_q8(
    device const uint*   W        [[buffer(0)]], // [V, 512]
    device const ushort* S        [[buffer(1)]], // [V, 32]
    device const ushort* B        [[buffer(2)]], // [V, 32]
    device const uint*   tok_ids  [[buffer(3)]], // [M]
    device float*        out_x    [[buffer(4)]], // [M, 2048]
    uint2 gid                     [[thread_position_in_grid]]) // (2048, M)
{
    uint d = gid.x, m = gid.y;
    if (d >= 2048) return;
    uint tid = tok_ids[m];
    uint g = d >> 6;
    uint packed = W[uint64_t(tid) * 512 + (d >> 2)];
    float q = float((packed >> ((d & 3u) * 8u)) & 0xFFu);
    float s = bf16_to_f32(S[uint64_t(tid) * 32 + g]);
    float b = bf16_to_f32(B[uint64_t(tid) * 32 + g]);
    out_x[uint64_t(m) * 2048 + d] = q * s + b;
}

// 2. RMSNorm (H=2048): Grid M TGs x 256t -> writes FP16 out_h AND optionally FP32 out_f
kernel void df_rmsnorm(
    device const float* x_in   [[buffer(0)]], // [M, 2048]
    device const half*  w_in   [[buffer(1)]], // [2048] half
    device half*        out_h  [[buffer(2)]], // [M, 2048] half
    device float*       out_f  [[buffer(3)]], // [M, 2048] float (if write_f32 != 0)
    constant float&     eps    [[buffer(4)]],
    constant uint&      write_f32 [[buffer(5)]],
    uint m                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * 2048;
    uint i0 = tid << 2;
    uint i1 = (tid + 256) << 2;
    float4 v0 = *(device const float4*)(x_in + base + i0);
    float4 v1 = *(device const float4*)(x_in + base + i1);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_buf[0];

    float4 w0 = float4(*(device const half4*)(w_in + i0));
    float4 w1 = float4(*(device const half4*)(w_in + i1));
    float4 o0 = v0 * inv * w0;
    float4 o1 = v1 * inv * w1;
    *(device half4*)(out_h + base + i0) = half4(o0);
    *(device half4*)(out_h + base + i1) = half4(o1);
    if (write_f32) {
        *(device float4*)(out_f + base + i0) = o0;
        *(device float4*)(out_f + base + i1) = o1;
    }
}

// 3. Hardware AMX8 SplitK4 FP16 GEMM for M = 1..2048 (4 SGs split K into 4 quarters -> 1.55 ms total for ALL 5 layers!)
//    Grid: (ceil(N/8), ceil(M/8), 1) x 128t (K must be multiple of 256: 2048, 6144, 10240)
kernel void df_gemm_f16(
    device const half*  x_h   [[buffer(0)]], // [M, K] half (or float if in_f32==1)
    device const half*  W     [[buffer(1)]], // [N, K] half
    device float*       out_f [[buffer(2)]], // [M, N] float
    constant uint&      N     [[buffer(3)]],
    constant uint&      K     [[buffer(4)]],
    constant uint&      M     [[buffer(5)]],
    constant uint&      in_f32 [[buffer(6)]],
    uint2 tg_id               [[threadgroup_position_in_grid]], // (ceil(N/8), ceil(M/8))
    uint2 tid2                [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                  [[thread_index_in_simdgroup]])      // 0..31
{
    uint tid = tid2.x;
    uint n0 = tg_id.x * 8;
    uint m0 = tg_id.y * 8;
    uint m_cnt = min(8u, M - m0);

    uint ng = K >> 6;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = g0 + g_per_sg;

    threadgroup half sX[4][8 * 64];
    threadgroup half sW[4][8 * 64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xm = lid >> 2;        // 0..7
    uint xk = (lid & 3) * 16;  // 0, 16, 32, 48
    uint xm_g = m0 + min(xm, m_cnt - 1);
    uint g_row = n0 + xm;
    bool valid_r = (g_row < N);

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64;
        threadgroup half4* xd = (threadgroup half4*)(sX[sg_id] + xm * 64 + xk);
        if (in_f32) {
            device const float4* xs = (device const float4*)(((device const float*)x_h) + uint64_t(xm_g) * K + kb + xk);
            xd[0] = half4(xs[0]); xd[1] = half4(xs[1]); xd[2] = half4(xs[2]); xd[3] = half4(xs[3]);
        } else {
            device const half4* xs = (device const half4*)(x_h + uint64_t(xm_g) * K + kb + xk);
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        }
        threadgroup half4* wd = (threadgroup half4*)(sW[sg_id] + xm * 64 + xk);
        if (valid_r) {
            device const half4* ws = (device const half4*)(W + uint64_t(g_row) * K + kb + xk);
            wd[0] = ws[0]; wd[1] = ws[1]; wd[2] = ws[2]; wd[3] = ws[3];
        } else {
            wd[0] = half4(0); wd[1] = half4(0); wd[2] = half4(0); wd[3] = half4(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, sX[sg_id] + kk, 64);
            simdgroup_load(b, sW[sg_id] + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[4][64];
    simdgroup_store(acc, sOut[sg_id], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 8) {
        uint lm = tid >> 3, ln = tid & 7;
        if (n0 + ln < N) {
            out_f[uint64_t(m0 + lm) * N + n0 + ln] = (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
        }
    }
}

// 4. Grouped Dynamic Depthwise Conv (side=0: prepare input -> FP16 [B, 2048])
//    dyn: [B, 512] = [B, side=2, tap=2, group=128], base: [2, 2, 2048] half
//    Grid: (2048, B)
kernel void df_dyn_conv_prepare(
    device const float* xn    [[buffer(0)]], // [B, 2048]
    device const float* dyn   [[buffer(1)]], // [B, 512]
    device const half*  base  [[buffer(2)]], // [2, 2, 2048] half (side=0 at offset 0)
    device half*        out_h [[buffer(3)]], // [B, 2048] half
    constant uint&      B     [[buffer(4)]],
    uint2 gid                 [[thread_position_in_grid]]) // (2048, B)
{
    uint c = gid.x, t = gid.y;
    if (c >= 2048 || t >= B) return;
    uint g = c >> 4; // group_size = 16 -> 128 groups
    float c0 = float(base[0 * 2048 + c]) + dyn[t * 512 + 0 * 128 + g];
    float acc = c0 * xn[t * 2048 + c];
    if (t >= 1) {
        float c1 = float(base[1 * 2048 + c]) + dyn[t * 512 + 1 * 128 + g];
        acc += c1 * xn[(t - 1) * 2048 + c];
    }
    out_h[t * 2048 + c] = half(acc);
}

// 5. Grouped Dynamic Depthwise Conv (side=1: finish sublayer output + residual add into x[B, 2048])
kernel void df_dyn_conv_finish_add(
    device const float* sub_out [[buffer(0)]], // [B, 2048]
    device const float* dyn     [[buffer(1)]], // [B, 512] (side=1 starts at +256)
    device const half*  base    [[buffer(2)]], // [2, 2, 2048] half (side=1 starts at +4096)
    device float*       x_io    [[buffer(3)]], // [B, 2048]
    constant uint&      B       [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]]) // (2048, B)
{
    uint c = gid.x, t = gid.y;
    if (c >= 2048 || t >= B) return;
    uint g = c >> 4;
    float c0 = float(base[2 * 2048 + c]) + dyn[t * 512 + 2 * 128 + g];
    float acc = c0 * sub_out[t * 2048 + c];
    if (t >= 1) {
        float c1 = float(base[3 * 2048 + c]) + dyn[t * 512 + 3 * 128 + g];
        acc += c1 * sub_out[(t - 1) * 2048 + c];
    }
    x_io[t * 2048 + c] += acc;
}

// 6. QK-Norm + Full NeoX RoPE (HD=128, theta=1e7) + Ring KV Store (cap=2112)
//    Grid: (do_q ? 18 : 2, M, 1) x 128t
//    tg_id.x < 2: K/V heads 0..1 -> ring_k/v[(pos0 + m) % cap, h, 128] (half)
//    tg_id.x >= 2: Q heads 0..15 -> q_out[m, h, 128] (float)
kernel void df_qk_norm_rope_store(
    device const float* q_raw   [[buffer(0)]], // [M, 2048] (unused if do_q==0)
    device const float* k_raw   [[buffer(1)]], // [M, 256]
    device const float* v_raw   [[buffer(2)]], // [M, 256]
    device const half*  q_norm  [[buffer(3)]], // [128]
    device const half*  k_norm  [[buffer(4)]], // [128]
    device float*       q_out   [[buffer(5)]], // [M, 2048]
    device half*        ring_k  [[buffer(6)]], // [2, cap, 128] half
    device half*        ring_v  [[buffer(7)]], // [2, cap, 128] half
    constant uint&      pos0    [[buffer(8)]],
    constant uint&      cap     [[buffer(9)]],
    constant float&     theta   [[buffer(10)]],
    constant float&     eps     [[buffer(11)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x; // 0..127
    uint m = tg_id.y;
    uint pos = pos0 + m;
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];

    if (tg_id.x < 2) {
        uint h = tg_id.x;
        float kv = k_raw[uint64_t(m) * 256 + h * 128 + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = kv * sg_buf[0] * float(k_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ov;
        if (tid < 64) {
            float ang = float(pos) / pow(theta, float(2 * tid) / 128.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 64] * sin(ang);
        } else {
            uint i = tid - 64;
            float ang = float(pos) / pow(theta, float(2 * i) / 128.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        uint slot = pos % cap;
        uint64_t dst = (uint64_t(h) * cap + slot) * 128 + tid;
        ring_k[dst] = half(ov);
        ring_v[dst] = half(v_raw[uint64_t(m) * 256 + h * 128 + tid]);
    } else {
        uint h = tg_id.x - 2; // 0..15
        float qv = q_raw[uint64_t(m) * 2048 + h * 128 + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = qv * sg_buf[0] * float(q_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ov;
        if (tid < 64) {
            float ang = float(pos) / pow(theta, float(2 * tid) / 128.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 64] * sin(ang);
        } else {
            uint i = tid - 64;
            float ang = float(pos) / pow(theta, float(2 * i) / 128.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[uint64_t(m) * 2048 + h * 128 + tid] = ov;
    }
}

// 7. Causal Sliding-Window GQA Attention (16 Q / 2 KV, HD=128, window=2048, cap=2112)
//    Grid: (16, B, 1) x 128t (4 SGs/TG) -> outputs FP16 out_h[B, 2048]
kernel void df_gqa_window_attn(
    device const float* q_in    [[buffer(0)]], // [B, 2048]
    device const half*  ring_k  [[buffer(1)]], // [2, cap, 128]
    device const half*  ring_v  [[buffer(2)]], // [2, cap, 128]
    device half*        out_h   [[buffer(3)]], // [B, 2048] half
    constant uint&      pos0    [[buffer(4)]],
    constant uint&      min_pos [[buffer(5)]],
    constant uint&      window  [[buffer(6)]],
    constant uint&      cap     [[buffer(7)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]], // (16, B)
    uint2 tid2                  [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                  [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                    [[thread_index_in_simdgroup]])      // 0..31
{
    uint tid = tid2.x, qh = tg_id.x, m = tg_id.y;
    uint kvh = qh >> 3;
    uint q_pos = pos0 + m;
    uint k_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    if (k_start < min_pos) k_start = min_pos;
    uint k_end = q_pos + 1u; // causal!

    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float4 q4 = (*(device const float4*)(q_in + uint64_t(m) * 2048 + qh * 128 + lid * 4)) * scale;

    float4 o4 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    uint64_t kv_base = uint64_t(kvh) * cap * 128;

    for (uint kp = k_start + sg_id; kp < k_end; kp += 4) {
        uint slot = kp % cap;
        uint64_t off = kv_base + uint64_t(slot) * 128 + lid * 4;
        float4 k4 = float4(*(device const half4*)(ring_k + off));
        float score = simd_sum(dot(q4, k4));

        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;

        float4 v4 = float4(*(device const half4*)(ring_v + off));
        o4 = o4 * f + p * v4;
    }

    threadgroup float s_m[4], s_l[4], s_o[4][128];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 4]) = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        float w = exp(s_m[s] - gm);
        gl += s_l[s] * w;
        go += s_o[s][tid] * w;
    }
    out_h[uint64_t(m) * 2048 + qh * 128 + tid] = half((gl > 0.0f) ? (go / gl) : 0.0f);
}

// 8. SwiGLU -> FP16 for DFlash 2 MLP
kernel void df_swiglu_f16(
    device const float* gate  [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    device half*        out_h [[buffer(2)]],
    constant uint&      total [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]])
{
    if (tid >= total) return;
    out_h[tid] = half(fast_silu(gate[tid]) * up[tid]);
}
