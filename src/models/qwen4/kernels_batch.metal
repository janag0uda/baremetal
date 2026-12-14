// ============================================================================
// QWEN4-35B-A3B M1 ULTRA BATCHED PREFILL KERNELS (Hardware AMX simdgroup_half8x8)
// Pure Q8 affine (group_size=64), D=2048, 4*D=8192, hc_lowrank=256, E=256, K=8
// ============================================================================
#include <metal_simdgroup_matrix>

struct IndirectArgs {
    uint x;
    uint y;
    uint z;
};

struct ExpertTile32 {
    uint eid;
    uint cnt;
    uint tok[32];
    uint slot[32];
};

// 1. Batched embedding -> 4-stream HC [M, 8192]
kernel void embed_tile_hc_batch_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_ids [[buffer(3)]],
    device float*        hc_out  [[buffer(4)]],
    constant uint&       D       [[buffer(5)]],
    constant uint&       M       [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    uint tok_id = tok_ids[m];
    uint g = d >> 6, word_idx = d >> 2, byt = d & 3;
    uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
    float val = float((packed >> (8 * byt)) & 0xFFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
              + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    uint64_t base = uint64_t(m) * (4 * D);
    for (uint s = 0; s < 4; ++s) hc_out[base + s * D + d] = val;
}

// 1b. Multimodal batched embedding -> 4-stream HC [M, 8192] (replaces <|image_pad|> slots with ViT embeddings)
kernel void embed_tile_hc_batch_mm_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_ids [[buffer(3)]],
    device float*        hc_out  [[buffer(4)]],
    device const float*  vis_emb [[buffer(5)]], // [N_vis, D]
    device const int*    vis_idx [[buffer(6)]], // [M]: -1 -> text token, >=0 -> vis_emb row
    constant uint&       D       [[buffer(7)]],
    constant uint&       M       [[buffer(8)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    int vidx = vis_idx[m];
    float val;
    if (vidx >= 0) {
        val = vis_emb[uint64_t(vidx) * D + d];
    } else {
        uint tok_id = tok_ids[m];
        uint g = d >> 6, word_idx = d >> 2, byt = d & 3;
        uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
        val = float((packed >> (8 * byt)) & 0xFFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
            + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    }
    uint64_t base = uint64_t(m) * (4 * D);
    for (uint s = 0; s < 4; ++s) hc_out[base + s * D + d] = val;
}

// Interleaved 3D M-RoPE helper (Qwen4 mrope_section = [11, 11, 10] across 32 rotary pairs)
static inline float qwen4_mrope_pos(uint i, int4 p3) {
    uint r = i % 3;
    if (r == 1 && i < 33) return float(p3.y); // H: 1,4,7,...,31
    if (r == 2 && i < 30) return float(p3.z); // W: 2,5,8,...,29
    return float(p3.x);                       // T: 0,3,6,...,30
}

// 2. Batched HC Norm: grid = (4, M, 1), 256 threads/TG
kernel void hc_norm_batch(
    device const float*  hc_in    [[buffer(0)]],
    device const ushort* norm_w   [[buffer(1)]],
    device float*        norm_out [[buffer(2)]],
    constant uint&       D        [[buffer(3)]],
    constant float&      eps      [[buffer(4)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, s = tg_id.x, m = tg_id.y;
    uint64_t m_off = uint64_t(m) * (4 * D);
    uint s_off = s * D;

    float ss = 0.0f;
    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        float4 v = ((device const float4*)(hc_in + m_off + s_off))[v4];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float total = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_buf[0];

    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        uint idx = s_off + (v4 << 2);
        float4 v = *(device const float4*)(hc_in + m_off + idx);
        ushort4 nw = *(device const ushort4*)(norm_w + idx);
        *(device float4*)(norm_out + m_off + idx) =
            v * inv_rms * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w));
    }
}

// 3. Hardware AMX simdgroup_half8x8 64x64 K=32 128T Q8 Prefill GEMM (9.60 TFLOPS, 8 KB union SRAM!)
kernel void qgemm_prefill_sgmm64_q8(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device float*        aux_buf  [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       M        [[buffer(8)]],
    constant uint&       op_mode  [[buffer(9)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (ceil(N/64), ceil(M/64))
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 0..127 (4 SGs)
    uint n0 = tg_id.x * 64;
    uint m0 = tg_id.y * 64;
    uint n_groups = K >> 6;
    uint w_stride = K >> 2;

    uint sg_m = sg_id >> 1; // 0..1 -> 32 tokens each = 64 tokens
    uint sg_n = sg_id & 1;  // 0..1 -> 32 rows each = 64 rows

    // 8 KB union SRAM -> high occupancy, 2.0 MACs/load!
    threadgroup union {
        struct {
            half sA[64 * 32]; // 4 KB
            half sB[64 * 32]; // 4 KB
        } ab;
        float sC[64 * 32];    // 8 KB (reused for left 32 cols then right 32 cols!)
    } smem;

    simdgroup_float8x8 C[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 1;         // 0..63
    uint c0 = (tid & 1) * 16;  // 0 or 16
    uint gm_ld = min(m0 + r, M - 1);
    device const float* x_row = x + uint64_t(gm_ld) * K;
    uint gn_ld = min(n0 + r, N - 1);

    for (uint g = 0; g < n_groups; ++g) {
        half hsc = half(bf16_to_f32(S[uint64_t(gn_ld) * n_groups + g]));
        half hbi = half(bf16_to_f32(B[uint64_t(gn_ld) * n_groups + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            threadgroup half4* sa_dst = (threadgroup half4*)(smem.ab.sA + r * 32 + c0);
            device const float4* xa_src = (device const float4*)(x_row + kb + c0);
            sa_dst[0] = half4(xa_src[0]);
            sa_dst[1] = half4(xa_src[1]);
            sa_dst[2] = half4(xa_src[2]);
            sa_dst[3] = half4(xa_src[3]);

            uint4 p = *(device const uint4*)(W + uint64_t(gn_ld) * w_stride + ((kb + c0) >> 2));
            threadgroup half4* sb_dst = (threadgroup half4*)(smem.ab.sB + r * 32 + c0);
            sb_dst[0] = fma(half4(as_type<uchar4>(p.x)), hsc, hbi);
            sb_dst[1] = fma(half4(as_type<uchar4>(p.y)), hsc, hbi);
            sb_dst[2] = fma(half4(as_type<uchar4>(p.z)), hsc, hbi);
            sb_dst[3] = fma(half4(as_type<uchar4>(p.w)), hsc, hbi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 A[4], Bm[4];
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(A[i], smem.ab.sA + (sg_m * 32 + i * 8) * 32 + kk, 32, ulong2(0), false);
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(Bm[j], smem.ab.sB + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                for (uint i = 0; i < 4; ++i)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], Bm[j], C[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (op_mode == 0 && m0 + 64 <= M && n0 + 64 <= N) {
        // Direct global store on interior op_mode=0 tiles (ZERO smem epilogue!)
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(C[i][j], out + uint64_t(m0 + sg_m * 32 + i * 8) * N + (n0 + sg_n * 32 + j * 8), N);
        return;
    }

    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n) {
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(C[i][j], smem.sC + (sg_m * 32 + i * 8) * 32 + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < 2048; i += 128) {
            uint lm = i >> 5;
            uint ln = i & 31;
            uint gm = m0 + lm;
            uint gn = col_base + ln;
            if (gm < M && gn < N) {
                float v = smem.sC[i];
                if (op_mode == 0) {
                    out[uint64_t(gm) * N + gn] = v;
                } else if (op_mode == 2) {
                    float4 iw = *(device const float4*)(aux_buf + gm * 4);
                    uint64_t hb = uint64_t(gm) * (4 * N);
                    out[hb + 0 * N + gn] += v * iw.x;
                    out[hb + 1 * N + gn] += v * iw.y;
                    out[hb + 2 * N + gn] += v * iw.z;
                    out[hb + 3 * N + gn] += v * iw.w;
                } else if (op_mode == 3) {
                    if (gn < 256u) {
                        out[uint64_t(gm) * 256 + gn] = fast_silu(v * 0.25f);
                    } else {
                        aux_buf[uint64_t(gm) * 4 + (gn - 256u)] = 2.0f * fast_sigmoid(v * 0.25f);
                    }
                }
            }
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4. HC up_reduce epilogue: mixes sigmoid(up_raw[m, s, d]) * normed[m, s, d] -> mean -> out[m, d]
kernel void hc_up_reduce_epilogue(
    device const float* up_raw [[buffer(0)]], // [M, 8192]
    device const float* normed [[buffer(1)]], // [M, 8192]
    device float*       out    [[buffer(2)]], // [M, 2048]
    constant uint&      D      [[buffer(3)]],
    constant uint&      M      [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    uint64_t base = uint64_t(m) * (4 * D);
    float acc = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        uint64_t idx = base + s * D + d;
        acc += fast_sigmoid(up_raw[idx]) * normed[idx];
    }
    out[uint64_t(m) * D + d] = acc * 0.25f;
}

// 5. Batched PLE Gate + Dilated-3 Conv1d + HC Add (M tokens sequentially per stream)
kernel void ple_gate_conv_add_batch(
    device float*        hc_state    [[buffer(0)]],
    device const float*  keys_raw    [[buffer(1)]],
    device const float*  values      [[buffer(2)]],
    device const ushort* norm_key_w  [[buffer(3)]],
    device const ushort* norm_qry_w  [[buffer(4)]],
    device const ushort* norm_cnv_w  [[buffer(5)]],
    device const ushort* conv_w      [[buffer(6)]],
    device float*        conv_state  [[buffer(7)]],
    constant uint&       D           [[buffer(8)]],
    constant uint&       M           [[buffer(9)]],
    constant float&      eps         [[buffer(10)]],
    uint tg_id                       [[threadgroup_position_in_grid]], // 0..3
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint s_off = tg_id * D;
    uint full_D = 4 * D;
    threadgroup float sg_k[8], sg_q[8], sg_g[8], sg_c[8];

    for (uint m = 0; m < M; ++m) {
        uint64_t hbase = uint64_t(m) * full_D;
        uint64_t vbase = uint64_t(m) * D;

        float sk = 0.0f, sq = 0.0f;
        for (uint i = tid; i < D; i += 256) {
            float kv = keys_raw[hbase + s_off + i];
            float qv = hc_state[hbase + s_off + i];
            sk += kv * kv; sq += qv * qv;
        }
        sk = simd_sum(sk); sq = simd_sum(sq);
        if (lid == 0) { sg_k[sg_id] = sk; sg_q[sg_id] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tk = simd_sum((lid < 8) ? sg_k[lid] : 0.0f);
            float tq = simd_sum((lid < 8) ? sg_q[lid] : 0.0f);
            if (lid == 0) {
                sg_k[0] = rsqrt(tk / float(D) + eps);
                sg_q[0] = rsqrt(tq / float(D) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_k = sg_k[0], inv_q = sg_q[0];

        float gd = 0.0f;
        for (uint i = tid; i < D; i += 256) {
            uint idx = s_off + i;
            gd += (keys_raw[hbase + idx] * inv_k * bf16_to_f32(norm_key_w[idx])) *
                  (hc_state[hbase + idx] * inv_q * bf16_to_f32(norm_qry_w[idx]));
        }
        gd = simd_sum(gd);
        if (lid == 0) sg_g[sg_id] = gd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tg = simd_sum((lid < 8) ? sg_g[lid] : 0.0f);
            if (lid == 0) {
                float g = tg * rsqrt(float(D));
                float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                sg_g[0] = fast_sigmoid(sgn * sqrt(max(abs(g), 1e-6f)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gate_sig = sg_g[0];

        float sc = 0.0f;
        for (uint i = tid; i < D; i += 256) {
            float gv = gate_sig * values[vbase + i];
            sc += gv * gv;
        }
        sc = simd_sum(sc);
        if (lid == 0) sg_c[sg_id] = sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tc = simd_sum((lid < 8) ? sg_c[lid] : 0.0f);
            if (lid == 0) sg_c[0] = rsqrt(tc / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_c = sg_c[0];

        for (uint i = tid; i < D; i += 256) {
            uint idx = s_off + i;
            float gv = gate_sig * values[vbase + i];
            float nv = gv * inv_c * bf16_to_f32(norm_cnv_w[idx]);

            float t0 = conv_state[0 * full_D + idx];
            float t1 = conv_state[3 * full_D + idx];
            float t2 = conv_state[6 * full_D + idx];
            for (uint st = 0; st < 8; ++st) conv_state[st * full_D + idx] = conv_state[(st + 1) * full_D + idx];
            conv_state[8 * full_D + idx] = nv;

            float conv_out = fast_silu(t0 * bf16_to_f32(conv_w[idx * 4 + 0]) +
                                       t1 * bf16_to_f32(conv_w[idx * 4 + 1]) +
                                       t2 * bf16_to_f32(conv_w[idx * 4 + 2]) +
                                       nv * bf16_to_f32(conv_w[idx * 4 + 3]));
            hc_state[hbase + idx] += gv + conv_out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 6. Batched Gated DeltaNet Prefill (Splash-style Register-Resident Scan, 256 TGs!)
kernel void deltanet_conv1d_batch(
    device const float*  qkv_in     [[buffer(0)]], // [M, 8192]
    device float*        conv_state [[buffer(1)]], // [3, 8192]
    device const ushort* conv_w     [[buffer(2)]], // [8192, 4]
    device float*        conv_out   [[buffer(3)]], // [M, 8192]
    constant uint&       C          [[buffer(4)]],
    constant uint&       M          [[buffer(5)]],
    uint tid                        [[thread_position_in_grid]])
{
    if (tid >= C) return;
    float s0 = conv_state[0 * C + tid];
    float s1 = conv_state[1 * C + tid];
    float s2 = conv_state[2 * C + tid];
    float w0 = bf16_to_f32(conv_w[tid * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[tid * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[tid * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[tid * 4 + 3]);

    for (uint m = 0; m < M; ++m) {
        float x = qkv_in[uint64_t(m) * C + tid];
        conv_out[uint64_t(m) * C + tid] = fast_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * C + tid] = s0;
    conv_state[1 * C + tid] = s1;
    conv_state[2 * C + tid] = s2;
}

kernel void deltanet_prefill_prep(
    device float*        conv_out [[buffer(0)]], // [M, 8192]
    device float*        a_io     [[buffer(1)]], // [M, 32]
    device float*        b_io     [[buffer(2)]], // [M, 32]
    device const ushort* A_log    [[buffer(3)]], // [32]
    device const ushort* dt_bias  [[buffer(4)]], // [32]
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (16, M)
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint hk = tg_id.x; // 0..15
    uint m  = tg_id.y; // 0..M-1
    uint64_t row_base = uint64_t(m) * 8192;
    float qv = conv_out[row_base + hk * 128 + tid];
    float kv = conv_out[row_base + 2048 + hk * 128 + tid];
    float q2 = simd_sum(qv * qv);
    float k2 = simd_sum(kv * kv);

    threadgroup float sq[4], sk[4];
    if (lid == 0) { sq[sg_id] = q2; sk[sg_id] = k2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tq = simd_sum((lid < 4) ? sq[lid] : 0.0f);
        float tk = simd_sum((lid < 4) ? sk[lid] : 0.0f);
        if (lid == 0) {
            sq[0] = rsqrt(tq + 1e-6f) * rsqrt(128.0f);
            sk[0] = rsqrt(tk + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    conv_out[row_base + hk * 128 + tid]        = qv * sq[0];
    conv_out[row_base + 2048 + hk * 128 + tid] = kv * sk[0];

    if (tid < 2) {
        uint hv = hk * 2 + tid;
        float A = exp(bf16_to_f32(A_log[hv]));
        float dtb = bf16_to_f32(dt_bias[hv]);
        a_io[m * 32 + hv] = exp(-A * fast_softplus(a_io[m * 32 + hv] + dtb));
        b_io[m * 32 + hv] = fast_sigmoid(b_io[m * 32 + hv]);
    }
}

kernel void deltanet_prefill_scan(
    device const float* conv_out [[buffer(0)]], // [M, 8192]
    device const float* decay_in [[buffer(1)]], // [M, 32]
    device const float* beta_in  [[buffer(2)]], // [M, 32]
    device float*       state    [[buffer(3)]], // [32, 128, 128]
    device float*       y_out    [[buffer(4)]], // [M, 4096]
    constant uint&      M        [[buffer(5)]],
    uint group                   [[threadgroup_position_in_grid]], // 0..255 (32 heads x 8 row-blocks)
    uint tid                     [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])
{
    constexpr uint Block = 16;
    uint hv       = group >> 3;          // 0..31
    uint hk       = hv >> 1;             // 0..15
    uint row_base = (group & 7u) * 16u;  // 0, 16, ..., 112
    uint row      = sg_id * 4u + (lid >> 3); // 0..15
    uint col      = (lid & 7u) * 16u;        // 0, 16, ..., 112

    device float4* st_ptr = (device float4*)(state + (uint64_t(hv) * 128 + row_base + row) * 128 + col);
    float4 st0 = st_ptr[0];
    float4 st1 = st_ptr[1];
    float4 st2 = st_ptr[2];
    float4 st3 = st_ptr[3];

    threadgroup float sk[Block * 128]; // 8 KB
    threadgroup float sq[Block * 128]; // 8 KB
    threadgroup float sv[Block * 16];  // 1 KB
    threadgroup float sd[Block];
    threadgroup float sb[Block];

    uint t_qk = tid >> 3;        // 0..15
    uint c_qk = (tid & 7u) * 16u;// 0, 16, ..., 112
    uint t_v  = tid >> 2;        // 0..15
    uint r_v  = (tid & 3u) * 4u; // 0, 4, 8, 12

    float4 kf0 = 0.0f, kf1 = 0.0f, kf2 = 0.0f, kf3 = 0.0f;
    float4 qf0 = 0.0f, qf1 = 0.0f, qf2 = 0.0f, qf3 = 0.0f;
    float4 vf  = 0.0f;
    float df = 0.0f, bf = 0.0f;

    if (t_qk < M) {
        uint64_t rb = uint64_t(t_qk) * 8192;
        device const float4* qp = (device const float4*)(conv_out + rb + hk * 128 + c_qk);
        device const float4* kp = (device const float4*)(conv_out + rb + 2048 + hk * 128 + c_qk);
        qf0 = qp[0]; qf1 = qp[1]; qf2 = qp[2]; qf3 = qp[3];
        kf0 = kp[0]; kf1 = kp[1]; kf2 = kp[2]; kf3 = kp[3];
    }
    if (tid < 64 && t_v < M) {
        vf = *(device const float4*)(conv_out + uint64_t(t_v) * 8192 + 4096 + hv * 128 + row_base + r_v);
    }
    if (tid < Block && tid < M) {
        df = decay_in[tid * 32 + hv];
        bf = beta_in[tid * 32 + hv];
    }

    {
        threadgroup float4* qdst = (threadgroup float4*)(sq + t_qk * 128 + c_qk);
        threadgroup float4* kdst = (threadgroup float4*)(sk + t_qk * 128 + c_qk);
        qdst[0] = qf0; qdst[1] = qf1; qdst[2] = qf2; qdst[3] = qf3;
        kdst[0] = kf0; kdst[1] = kf1; kdst[2] = kf2; kdst[3] = kf3;
        if (tid < 64) *(threadgroup float4*)(sv + t_v * 16 + r_v) = vf;
        if (tid < Block) { sd[tid] = df; sb[tid] = bf; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint start = 0; start < M; start += Block) {
        bool more = (start + Block) < M;
        if (more) {
            uint nt_qk = start + Block + t_qk;
            if (nt_qk < M) {
                uint64_t rb = uint64_t(nt_qk) * 8192;
                device const float4* qp = (device const float4*)(conv_out + rb + hk * 128 + c_qk);
                device const float4* kp = (device const float4*)(conv_out + rb + 2048 + hk * 128 + c_qk);
                qf0 = qp[0]; qf1 = qp[1]; qf2 = qp[2]; qf3 = qp[3];
                kf0 = kp[0]; kf1 = kp[1]; kf2 = kp[2]; kf3 = kp[3];
            }
            uint nt_v = start + Block + t_v;
            if (tid < 64 && nt_v < M) {
                vf = *(device const float4*)(conv_out + uint64_t(nt_v) * 8192 + 4096 + hv * 128 + row_base + r_v);
            }
            if (tid < Block && (start + Block + tid) < M) {
                df = decay_in[(start + Block + tid) * 32 + hv];
                bf = beta_in[(start + Block + tid) * 32 + hv];
            }
        }

        uint count = min(Block, M - start);
        for (uint t = 0; t < count; ++t) {
            float d = sd[t];
            float b = sb[t];
            const threadgroup float4* kp = (const threadgroup float4*)(sk + t * 128 + col);
            const threadgroup float4* qp = (const threadgroup float4*)(sq + t * 128 + col);
            float4 kv0 = kp[0], kv1 = kp[1], kv2 = kp[2], kv3 = kp[3];

            st0 *= d; st1 *= d; st2 *= d; st3 *= d;
            float4 pm = fma(st0, kv0, fma(st1, kv1, fma(st2, kv2, st3 * kv3)));
            float mem = (pm.x + pm.y) + (pm.z + pm.w);
            mem += simd_shuffle_xor(mem, 1);
            mem += simd_shuffle_xor(mem, 2);
            mem += simd_shuffle_xor(mem, 4);

            float delta = (sv[t * 16 + row] - mem) * b;
            st0 = fma(kv0, delta, st0);
            st1 = fma(kv1, delta, st1);
            st2 = fma(kv2, delta, st2);
            st3 = fma(kv3, delta, st3);

            float4 po = fma(st0, qp[0], fma(st1, qp[1], fma(st2, qp[2], st3 * qp[3])));
            float res = (po.x + po.y) + (po.z + po.w);
            res += simd_shuffle_xor(res, 1);
            res += simd_shuffle_xor(res, 2);
            res += simd_shuffle_xor(res, 4);

            if ((lid & 7u) == 0) {
                y_out[uint64_t(start + t) * 4096 + hv * 128 + row_base + row] = res;
            }
        }

        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float4* qdst = (threadgroup float4*)(sq + t_qk * 128 + c_qk);
            threadgroup float4* kdst = (threadgroup float4*)(sk + t_qk * 128 + c_qk);
            qdst[0] = qf0; qdst[1] = qf1; qdst[2] = qf2; qdst[3] = qf3;
            kdst[0] = kf0; kdst[1] = kf1; kdst[2] = kf2; kdst[3] = kf3;
            if (tid < 64) *(threadgroup float4*)(sv + t_v * 16 + r_v) = vf;
            if (tid < Block) { sd[tid] = df; sb[tid] = bf; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    st_ptr[0] = st0;
    st_ptr[1] = st1;
    st_ptr[2] = st2;
    st_ptr[3] = st3;
}

kernel void deltanet_prefill_norm_gate(
    device float*        y_io   [[buffer(0)]], // [M, 4096]
    device const float*  z_in   [[buffer(1)]], // [M, 4096]
    device const ushort* norm_w [[buffer(2)]], // [128]
    constant float&      eps    [[buffer(3)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]], // (32, M)
    uint2 tid2                  [[thread_position_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint hv = tg_id.x; // 0..31
    uint m  = tg_id.y; // 0..M-1
    uint64_t idx = uint64_t(m) * 4096 + hv * 128 + tid;
    float yv = y_io[idx];
    float y2 = simd_sum(yv * yv);
    threadgroup float sy[4];
    if (lid == 0) sy[sg_id] = y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float ty = simd_sum((lid < 4) ? sy[lid] : 0.0f);
        if (lid == 0) sy[0] = rsqrt(ty / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nw = bf16_to_f32(norm_w[tid]);
    y_io[idx] = (yv * sy[0] * nw) * fast_sigmoid(z_in[idx]);
}

// 7. Batched Full Attention + QSA Indexer (16 Q heads, 2 KV heads)
kernel void attn_prep_q_batch(
    device const float*  q_raw      [[buffer(0)]], // [M, 8192]
    device const ushort* q_norm     [[buffer(1)]],
    device float*        q_out      [[buffer(2)]], // [M, 4096]
    device float*        gate_out   [[buffer(3)]], // [M, 4096]
    constant uint&       pos0       [[buffer(4)]],
    constant float&      theta      [[buffer(5)]],
    constant float&      eps        [[buffer(6)]],
    device const int4*   pos3d      [[buffer(7)]],
    constant uint&       use_mrope  [[buffer(8)]],
    constant int&        rope_delta [[buffer(9)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (16, M)
    uint2 tid2                      [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, h = tg_id.x, m = tg_id.y;
    uint pos = pos0 + m;
    uint64_t rbase = uint64_t(m) * 8192 + h * 512;
    uint64_t obase = uint64_t(m) * 4096 + h * 256;

    float qv = q_raw[rbase + tid];
    gate_out[obase + tid] = q_raw[rbase + 256 + tid];

    float ss = simd_sum(qv * qv);
    threadgroup float sg_buf[8];
    threadgroup float s_q[256];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_q[tid] = qv * sg_buf[0] * bf16_to_f32(q_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = s_q[tid];
    if (tid < 32) {
        float rp = (use_mrope != 0u) ? qwen4_mrope_pos(tid, pos3d[m]) : float(int(pos) + rope_delta);
        float ang = rp / pow(theta, float(2 * tid) / 64.0f);
        out_v = s_q[tid] * cos(ang) - s_q[tid + 32] * sin(ang);
    } else if (tid < 64) {
        uint i = tid - 32;
        float rp = (use_mrope != 0u) ? qwen4_mrope_pos(i, pos3d[m]) : float(int(pos) + rope_delta);
        float ang = rp / pow(theta, float(2 * i) / 64.0f);
        out_v = s_q[tid] * cos(ang) + s_q[i] * sin(ang);
    }
    q_out[obase + tid] = out_v;
}

kernel void attn_prep_kv_batch(
    device const float*  k_raw      [[buffer(0)]], // [M, 512]
    device const float*  v_raw      [[buffer(1)]], // [M, 512]
    device const ushort* k_norm     [[buffer(2)]],
    device half*         k_cache    [[buffer(3)]],
    device half*         v_cache    [[buffer(4)]],
    constant uint&       pos0       [[buffer(5)]],
    constant uint&       max_seq    [[buffer(6)]],
    constant float&      theta      [[buffer(7)]],
    constant float&      eps        [[buffer(8)]],
    device const int4*   pos3d      [[buffer(9)]],
    constant uint&       use_mrope  [[buffer(10)]],
    constant int&        rope_delta [[buffer(11)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (2, M)
    uint2 tid2                      [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, h = tg_id.x, m = tg_id.y;
    uint pos = pos0 + m;
    float kv = k_raw[uint64_t(m) * 512 + h * 256 + tid];

    float ss = simd_sum(kv * kv);
    threadgroup float sg_buf[8];
    threadgroup float s_k[256];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_k[tid] = kv * sg_buf[0] * bf16_to_f32(k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_k = s_k[tid];
    if (tid < 32) {
        float rp = (use_mrope != 0u) ? qwen4_mrope_pos(tid, pos3d[m]) : float(int(pos) + rope_delta);
        float ang = rp / pow(theta, float(2 * tid) / 64.0f);
        out_k = s_k[tid] * cos(ang) - s_k[tid + 32] * sin(ang);
    } else if (tid < 64) {
        uint i = tid - 32;
        float rp = (use_mrope != 0u) ? qwen4_mrope_pos(i, pos3d[m]) : float(int(pos) + rope_delta);
        float ang = rp / pow(theta, float(2 * i) / 64.0f);
        out_k = s_k[tid] * cos(ang) + s_k[i] * sin(ang);
    }
    uint64_t dst = (uint64_t(h) * max_seq + pos) * 256 + tid;
    k_cache[dst] = half(out_k);
    v_cache[dst] = half(v_raw[uint64_t(m) * 512 + h * 256 + tid]);
}

kernel void qsa_indexer_batch(
    device const float*  qk_raw      [[buffer(0)]], // [M, 640]
    device const ushort* q_norm      [[buffer(1)]],
    device const ushort* k_norm      [[buffer(2)]],
    device float*        iq_out      [[buffer(3)]], // [M, 512]
    device half*         raw_k_cache [[buffer(4)]],
    device half*         blk_k_cache [[buffer(5)]],
    constant uint&       pos0        [[buffer(6)]],
    constant uint&       M           [[buffer(7)]],
    constant float&      theta       [[buffer(8)]],
    constant float&      eps         [[buffer(9)]],
    device const int4*   pos3d       [[buffer(10)]],
    constant uint&       use_mrope   [[buffer(11)]],
    constant int&        rope_delta  [[buffer(12)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]], // (5, M)
    uint2 tid2                       [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, h = tg_id.x, m = tg_id.y;
    uint pos = pos0 + m;
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];

    if (h < 4) {
        float qv = qk_raw[uint64_t(m) * 640 + h * 128 + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = qv * sg_buf[0] * bf16_to_f32(q_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        if (tid < 32) {
            float rp = (use_mrope != 0u) ? qwen4_mrope_pos(tid, pos3d[m]) : float(int(pos) + rope_delta);
            float ang = rp / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float rp = (use_mrope != 0u) ? qwen4_mrope_pos(i, pos3d[m]) : float(int(pos) + rope_delta);
            float ang = rp / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        iq_out[uint64_t(m) * 512 + h * 128 + tid] = ov;
    } else {
        float kv = qk_raw[uint64_t(m) * 640 + 512 + tid];
        raw_k_cache[uint64_t(pos) * 128 + tid] = half(kv);
    }
}

kernel void qsa_compress_blocks_batch(
    device const half*   raw_k_cache [[buffer(0)]],
    device const ushort* k_norm      [[buffer(1)]],
    device half*         blk_k_cache [[buffer(2)]],
    constant uint&       blk0        [[buffer(3)]],
    constant float&      theta       [[buffer(4)]],
    constant float&      eps         [[buffer(5)]],
    constant int&        rope_delta  [[buffer(6)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint blk = blk0 + tg_id;
    uint b0 = blk << 2;
    float m = 0.25f * (float(raw_k_cache[uint64_t(b0 + 0) * 128 + tid]) +
                       float(raw_k_cache[uint64_t(b0 + 1) * 128 + tid]) +
                       float(raw_k_cache[uint64_t(b0 + 2) * 128 + tid]) +
                       float(raw_k_cache[uint64_t(b0 + 3) * 128 + tid]));
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];
    float ss = simd_sum(m * m);
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_buf[tid] = m * sg_buf[0] * bf16_to_f32(k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ov = s_buf[tid];
    float rb0 = float(int(b0) + rope_delta);
    if (tid < 32) {
        float ang = rb0 / pow(theta, float(2 * tid) / 64.0f);
        ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
    } else if (tid < 64) {
        uint i = tid - 32;
        float ang = rb0 / pow(theta, float(2 * i) / 64.0f);
        ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
    }
    blk_k_cache[uint64_t(blk) * 128 + tid] = half(ov);
}

kernel void qsa_score_blocks_batch(
    device const float* iq          [[buffer(0)]], // [M, 512]
    device const half*  blk_k_cache [[buffer(1)]],
    device float*       scores      [[buffer(2)]], // [M, stride]
    constant uint&      pos0        [[buffer(3)]],
    constant uint&      stride      [[buffer(4)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (stride, M)
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint blk = tg_id.x, m = tg_id.y;
    uint num_blks = (pos0 + m + 1u) >> 2;
    if (blk >= num_blks) {
        if (lid == 0) scores[uint64_t(m) * stride + blk] = -3.4e38f;
        return;
    }
    float4 k4 = float4(*(device const half4*)(blk_k_cache + uint64_t(blk) * 128 + lid * 4));
    float total = 0.0f;
    uint64_t iq_base = uint64_t(m) * 512;
    for (uint h = 0; h < 4; ++h) {
        float4 q4 = *(device const float4*)(iq + iq_base + h * 128 + lid * 4);
        total += max(simd_sum(dot(q4, k4)), 0.0f);
    }
    if (lid == 0) scores[uint64_t(m) * stride + blk] = total * rsqrt(128.0f);
}

kernel void qsa_select_top512_batch(
    device const float* scores     [[buffer(0)]],
    device uint*        sel_blocks [[buffer(1)]], // [M, 512]
    constant uint&      pos0       [[buffer(2)]],
    constant uint&      stride     [[buffer(3)]],
    uint m                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]])
{
    uint num_blocks = (pos0 + m + 1u) >> 2;
    if (num_blocks <= 512u) return;
    device const float* sc = scores + uint64_t(m) * stride;
    device uint* dst = sel_blocks + uint64_t(m) * 512;

    threadgroup float s_lo, s_hi;
    threadgroup atomic_uint s_cnt;
    threadgroup float p_min[256], p_max[256];

    float mn = 1e30f, mx = -1e30f;
    for (uint i = tid; i < num_blocks; i += 256) {
        float v = sc[i]; mn = min(mn, v); mx = max(mx, v);
    }
    p_min[tid] = mn; p_max[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            p_min[tid] = min(p_min[tid], p_min[tid + s]);
            p_max[tid] = max(p_max[tid], p_max[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { s_lo = p_min[0]; s_hi = p_max[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int iter = 0; iter < 28; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c = 0;
        for (uint i = tid; i < num_blocks; i += 256) if (sc[i] > mid) c++;
        atomic_fetch_add_explicit(&s_cnt, c, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            if (atomic_load_explicit(&s_cnt, memory_order_relaxed) >= 512u) s_lo = mid;
            else s_hi = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float thresh = s_lo;
    if (tid == 0) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < num_blocks; i += 256) {
        if (sc[i] > thresh) {
            uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < 512u) dst[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < num_blocks; i += 256) {
        if (sc[i] == thresh) {
            uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < 512u) dst[pos] = i;
        }
    }
}

kernel void attn_gqa_sdpa_batch(
    device const float* q_in       [[buffer(0)]], // [M, 4096]
    device const float* gate_in    [[buffer(1)]], // [M, 4096]
    device const half*  k_cache    [[buffer(2)]],
    device const half*  v_cache    [[buffer(3)]],
    device const uint*  sel_blocks [[buffer(4)]], // [M, 512]
    device float*       out        [[buffer(5)]], // [M, 4096]
    constant uint&      pos0       [[buffer(6)]],
    constant uint&      max_seq    [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]], // (16, M)
    uint2 tid2                     [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, qh = tg_id.x, m = tg_id.y;
    uint seq_len = pos0 + m + 1u;
    uint kvh = qh >> 3;
    constexpr float scale = 0.0625f;

    uint64_t qbase = uint64_t(m) * 4096 + qh * 256;
    device const float* q_ptr = q_in + qbase + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;

    uint64_t kv_base = uint64_t(kvh) * max_seq * 256;
    uint num_blks = seq_len >> 2;
    bool use_sparse = (num_blks > 512u);
    uint complete_toks = num_blks << 2;
    uint tail_toks = seq_len - complete_toks;
    uint total_iters = use_sparse ? (2048u + tail_toks) : seq_len;
    device const uint* sb = sel_blocks + uint64_t(m) * 512;

    for (uint idx = sg_id; idx < total_iters; idx += 8) {
        uint tok_pos = use_sparse
            ? ((idx < 2048u) ? ((sb[idx >> 2] << 2) + (idx & 3u)) : (complete_toks + (idx - 2048u)))
            : idx;

        uint64_t off = kv_base + uint64_t(tok_pos) * 256 + lid * 8;
        float4 k0 = float4(*(device const half4*)(k_cache + off));
        float4 k1 = float4(*(device const half4*)(k_cache + off + 4));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));

        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;

        float4 v0 = float4(*(device const half4*)(v_cache + off));
        float4 v1 = float4(*(device const half4*)(v_cache + off + 4));
        o0 = o0 * f + p * v0;
        o1 = o1 * f + p * v1;
    }

    threadgroup float s_m[8], s_l[8], s_o[8][256];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 8])     = o0;
    *(threadgroup float4*)(&s_o[sg_id][lid * 8 + 4]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -3.4e38f;
    for (uint s = 0; s < 8; ++s) gm = max(gm, s_m[s]);
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < 8; ++s) {
        float w = exp(s_m[s] - gm);
        gl += s_l[s] * w;
        go += s_o[s][tid] * w;
    }
    float res = (gl > 0.0f) ? (go / gl) : 0.0f;
    out[qbase + tid] = res * fast_sigmoid(gate_in[qbase + tid]);
}

// 8. Batched MoE Router: Hardware AMX 64x32 BF16 GEMM (64x fewer DRAM reads than GEMV!)
//    Grid: (9, ceil(M/64), 1) x 256 threads:
//    tg_id.x = 0..7 -> BF16 [256, 2048] router (8 x 32 = 256 rows) via simdgroup_half8x8!
//    tg_id.x = 8    -> Q8 [1, 2048] shared_expert_gate for up to 64 tokens!
kernel void moe_router_bf16_batch(
    device const float*  x          [[buffer(0)]], // [M, 2048]
    device const ushort* gate_w     [[buffer(1)]], // BF16 [256, 2048]
    device const uint*   sh_W       [[buffer(2)]], // Q8 [1, 512]
    device const ushort* sh_S       [[buffer(3)]], // BF16 [1, 32]
    device const ushort* sh_B       [[buffer(4)]], // BF16 [1, 32]
    device float*        logits_out [[buffer(5)]], // [M, 256]
    device float*        shared_w   [[buffer(6)]], // [M]
    constant uint&       M          [[buffer(7)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (9, ceil(M/64))
    uint2 tid2                      [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 64;

    if (tg_id.x == 8) {
        // 8 SGs loop over up to 64 tokens (8 tokens/SG) computing Q8 [1, 2048] shared_expert_gate!
        uint g_sub = lid >> 2, w_sub = lid & 3;
        for (uint lm = sg_id; lm < 64; lm += 8) {
            uint gm = m0 + lm;
            if (gm >= M) break;
            device const float* xm = x + uint64_t(gm) * 2048;
            float a = 0.0f;
            for (uint g = g_sub; g < 32; g += 8) {
                uint kb = g * 64 + w_sub * 16;
                device const float4* xp = (device const float4*)(xm + kb);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float4 xs = (x0 + x1) + (x2 + x3);
                float sx = (xs.x + xs.y) + (xs.z + xs.w);
                uint4 p = *(device const uint4*)(sh_W + (kb >> 2));
                float d = dot(x0, float4(as_type<uchar4>(p.x))) + dot(x1, float4(as_type<uchar4>(p.y)))
                        + dot(x2, float4(as_type<uchar4>(p.z))) + dot(x3, float4(as_type<uchar4>(p.w)));
                a = fma(bf16_to_f32(sh_S[g]), d, fma(bf16_to_f32(sh_B[g]), sx, a));
            }
            a = simd_sum(a);
            if (lid == 0) shared_w[gm] = fast_sigmoid(a);
        }
        return;
    }

    uint n0 = tg_id.x * 32;
    uint sg_m = sg_id >> 1; // 0..3 -> 16 tokens each
    uint sg_n = sg_id & 1;  // 0..1 -> 16 rows each

    threadgroup union {
        struct {
            half sA[64 * 64]; // 8 KB
            half sB[32 * 64]; // 4 KB
        } ab;
        float sC[64 * 32];    // 8 KB
    } smem;

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_row = tid >> 2;
    uint a_col = (tid & 3) * 16;
    uint gm_ld = min(m0 + a_row, M - 1);
    device const float* x_row = x + uint64_t(gm_ld) * 2048;

    uint b_row = tid >> 3;
    uint b_col = (tid & 7) * 8;
    uint gn_ld = n0 + b_row;
    device const ushort* w_row = gate_w + uint64_t(gn_ld) * 2048;

    for (uint g = 0; g < 32; ++g) {
        uint ka = g * 64 + a_col;
        threadgroup half4* sa_dst = (threadgroup half4*)(smem.ab.sA + a_row * 64 + a_col);
        device const float4* xa_src = (device const float4*)(x_row + ka);
        sa_dst[0] = half4(xa_src[0]); sa_dst[1] = half4(xa_src[1]);
        sa_dst[2] = half4(xa_src[2]); sa_dst[3] = half4(xa_src[3]);

        uint kb = g * 64 + b_col;
        device const ushort4* wb_src = (device const ushort4*)(w_row + kb);
        ushort4 w0 = wb_src[0], w1 = wb_src[1];
        threadgroup half4* sb_dst = (threadgroup half4*)(smem.ab.sB + b_row * 64 + b_col);
        sb_dst[0] = half4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w));
        sb_dst[1] = half4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, smem.ab.sA + (sg_m * 16 + 0) * 64 + kk, 64, ulong2(0), false);
            simdgroup_load(A1, smem.ab.sA + (sg_m * 16 + 8) * 64 + kk, 64, ulong2(0), false);
            simdgroup_load(B0, smem.ab.sB + (sg_n * 16 + 0) * 64 + kk, 64, ulong2(0), true);
            simdgroup_load(B1, smem.ab.sB + (sg_n * 16 + 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            simdgroup_multiply_accumulate(C10, A1, B0, C10);
            simdgroup_multiply_accumulate(C11, A1, B1, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C00, smem.sC + (sg_m * 16 + 0) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(C01, smem.sC + (sg_m * 16 + 0) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(C10, smem.sC + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(C11, smem.sC + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 2048; i += 256) {
        uint lm = i >> 5, ln = i & 31;
        uint gm = m0 + lm;
        if (gm < M) logits_out[uint64_t(gm) * 256 + n0 + ln] = smem.sC[i];
    }
}

kernel void moe_topk8_batch(
    device const float* logits  [[buffer(0)]], // [M, 256]
    device uint*        top_idx [[buffer(1)]], // [M, 8]
    device float*       top_w   [[buffer(2)]], // [M, 8]
    uint m                      [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* lg = logits + uint64_t(m) * 256;
    float p[8];
    float lmax = -3.4e38f;
    for (uint j = 0; j < 8; ++j) {
        p[j] = lg[lid * 8 + j];
        lmax = max(lmax, p[j]);
    }
    float gm = simd_max(lmax);
    float esum = 0.0f;
    for (uint j = 0; j < 8; ++j) { p[j] = exp(p[j] - gm); esum += p[j]; }
    float inv_sum = 1.0f / simd_sum(esum);
    for (uint j = 0; j < 8; ++j) p[j] *= inv_sum;

    float chosen_w[8];
    uint  chosen_i[8];
    float w_tot = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        float bv = -1.0f; uint bi = 0;
        for (uint j = 0; j < 8; ++j) if (p[j] > bv) { bv = p[j]; bi = lid * 8 + j; }
        float gbv = bv; uint gbi = bi;
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(gbv, off);
            uint  oi = simd_shuffle_xor(gbi, off);
            if (ov > gbv || (ov == gbv && oi < gbi)) { gbv = ov; gbi = oi; }
        }
        chosen_i[k] = gbi; chosen_w[k] = gbv; w_tot += gbv;
        if ((gbi >> 3) == lid) p[gbi & 7u] = -1.0f;
    }
    if (lid < 8) {
        top_idx[uint64_t(m) * 8 + lid] = chosen_i[lid];
        top_w[uint64_t(m) * 8 + lid] = chosen_w[lid] / max(w_tot, 1e-12f);
    }
}

kernel void moe_group_experts32(
    device const uint*   top_idx [[buffer(0)]], // [M * 8]
    device ExpertTile32* tiles   [[buffer(1)]],
    device IndirectArgs* ind_gu  [[buffer(2)]],
    device IndirectArgs* ind_dn  [[buffer(3)]],
    constant uint&       M       [[buffer(4)]],
    uint tid                     [[thread_position_in_threadgroup]], // 0..255 (1 thread per expert!)
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursor[256];
    threadgroup uint tile_base[256];
    threadgroup uint sg_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = M * 8u;
    for (uint i = tid; i < total; i += 256) {
        atomic_fetch_add_explicit(&counts[top_idx[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint t = (n + 31u) >> 5;

    uint sg_off = simd_prefix_exclusive_sum(t);
    uint sg_tot = simd_sum(t);
    if (lid == 0) sg_totals[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0;
    for (uint s = 0; s < sg_id; ++s) base += sg_totals[s];
    uint b = base + sg_off;
    tile_base[tid] = b;

    for (uint k = 0; k < t; ++k) {
        tiles[b + k].eid = tid;
        tiles[b + k].cnt = min(32u, n - k * 32u);
    }
    if (tid == 255) {
        uint total_tiles = b + t;
        ind_gu[0] = {8u,  total_tiles, 1u}; // 8  * 64 = 512 inter
        ind_dn[0] = {32u, total_tiles, 1u}; // 32 * 64 = 2048 hidden
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256) {
        uint m = i >> 3;
        uint sl = i & 7u;
        uint e = top_idx[i];
        uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        uint ti = tile_base[e] + (pos >> 5);
        uint lane = pos & 31u;
        tiles[ti].tok[lane] = m;
        tiles[ti].slot[lane] = sl;
    }
}

// 32-token x 64-row K=32 128T AMX MoE Gate+Up+SwiGLU (10 KB union SRAM, 2x fewer sX gathers, 2x higher AMX density!)
kernel void moe_routed_amx32_gu_q8(
    device const float*        x       [[buffer(0)]], // [M, 2048]
    device const ExpertTile32* tiles   [[buffer(1)]],
    device const uint*         Wg      [[buffer(2)]], // [256, 512, 512]
    device const ushort*       Sg      [[buffer(3)]], // [256, 512, 32]
    device const ushort*       Bg      [[buffer(4)]],
    device const uint*         Wu      [[buffer(5)]],
    device const ushort*       Su      [[buffer(6)]],
    device const ushort*       Bu      [[buffer(7)]],
    device half*               moe_act [[buffer(8)]], // [M, 8, 512]
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 128 threads = 4 SGs
    device const ExpertTile32& tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 64;

    uint sg_m = sg_id >> 1; // 0..1 -> 16 tokens each = 32 tokens
    uint sg_n = sg_id & 1;  // 0..1 -> 32 rows each = 64 rows
    uint m_off = sg_m * 16;
    bool has_h0 = (m_off < cnt);
    bool has_h1 = (m_off + 8 < cnt);

    threadgroup union {
        struct {
            half sX[32 * 32];  // 2 KB
            half sWg[64 * 32]; // 4 KB
            half sWu[64 * 32]; // 4 KB -> 10 KB
        } ab;
        struct {
            float sG[32 * 32]; // 4 KB
            float sU[32 * 32]; // 4 KB -> 8 KB
        } c;
    } smem;

    simdgroup_float8x8 Cg0[4], Cg1[4], Cu0[4], Cu1[4];
    for (uint j = 0; j < 4; ++j) {
        Cg0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cg1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint x_tok = tid >> 2;        // 0..31
    uint x_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    uint m_ld  = (x_tok < cnt) ? tile.tok[x_tok] : tile.tok[0];
    device const float* x_row = x + uint64_t(m_ld) * 2048;

    uint w_row = tid >> 1;        // 0..63
    uint w_col = (tid & 1u) * 16u;// 0 or 16
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (512 * 512) + uint64_t(gn) * 512;
    uint64_t es_row = uint64_t(eid) * (512 * 32)  + uint64_t(gn) * 32;

    for (uint g = 0; g < 32; ++g) {
        half hscg = half(bf16_to_f32(Sg[es_row + g])), hbig = half(bf16_to_f32(Bg[es_row + g]));
        half hscu = half(bf16_to_f32(Su[es_row + g])), hbiu = half(bf16_to_f32(Bu[es_row + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            device const float4* xs = (device const float4*)(x_row + kb + x_col);
            threadgroup half4*   xd = (threadgroup half4*)(smem.ab.sX + x_tok * 32 + x_col);
            xd[0] = half4(xs[0]);
            xd[1] = half4(xs[1]);

            uint wc = (kb + w_col) >> 2;
            uint4 pg = *(device const uint4*)(Wg + ew_row + wc);
            threadgroup half4* dgw = (threadgroup half4*)(smem.ab.sWg + w_row * 32 + w_col);
            dgw[0] = fma(half4(as_type<uchar4>(pg.x)), hscg, hbig);
            dgw[1] = fma(half4(as_type<uchar4>(pg.y)), hscg, hbig);
            dgw[2] = fma(half4(as_type<uchar4>(pg.z)), hscg, hbig);
            dgw[3] = fma(half4(as_type<uchar4>(pg.w)), hscg, hbig);

            uint4 pu = *(device const uint4*)(Wu + ew_row + wc);
            threadgroup half4* duw = (threadgroup half4*)(smem.ab.sWu + w_row * 32 + w_col);
            duw[0] = fma(half4(as_type<uchar4>(pu.x)), hscu, hbiu);
            duw[1] = fma(half4(as_type<uchar4>(pu.y)), hscu, hbiu);
            duw[2] = fma(half4(as_type<uchar4>(pu.z)), hscu, hbiu);
            duw[3] = fma(half4(as_type<uchar4>(pu.w)), hscu, hbiu);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_h0) {
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, smem.ab.sX + m_off * 32 + kk, 32, ulong2(0), false);
                    if (has_h1) simdgroup_load(A1, smem.ab.sX + (m_off + 8) * 32 + kk, 32, ulong2(0), false);
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 Bgm, Bum;
                        simdgroup_load(Bgm, smem.ab.sWg + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(Cg0[j], A0, Bgm, Cg0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(Cg1[j], A1, Bgm, Cg1[j]);
                        simdgroup_load(Bum, smem.ab.sWu + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(Cu0[j], A0, Bum, Cu0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(Cu1[j], A1, Bum, Cu1[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint total_out = cnt * 32u;
    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n && has_h0) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(Cg0[j], smem.c.sG + m_off * 32 + j * 8, 32);
                simdgroup_store(Cu0[j], smem.c.sU + m_off * 32 + j * 8, 32);
                if (has_h1) {
                    simdgroup_store(Cg1[j], smem.c.sG + (m_off + 8) * 32 + j * 8, 32);
                    simdgroup_store(Cu1[j], smem.c.sU + (m_off + 8) * 32 + j * 8, 32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < total_out; i += 128) {
            uint lk = i >> 5;
            uint lr = i & 31;
            float gv = smem.c.sG[i];
            float act = fast_silu(gv) * smem.c.sU[i];
            moe_act[uint64_t(tile.tok[lk]) * (8 * 512) + tile.slot[lk] * 512 + col_base + lr] = half(act);
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 32-token x 64-row K=32 128T AMX MoE Down (6 KB union SRAM, 2x fewer sX gathers, 2x higher AMX density!)
kernel void moe_routed_amx32_down_q8(
    device const half*         moe_act  [[buffer(0)]], // [M, 8, 512]
    device const ExpertTile32* tiles    [[buffer(1)]],
    device const float*        top_w    [[buffer(2)]], // [M, 8]
    device const uint*         Wd       [[buffer(3)]], // [256, 2048, 128]
    device const ushort*       Sd       [[buffer(4)]], // [256, 2048, 8]
    device const ushort*       Bd       [[buffer(5)]],
    device float*              slot_out [[buffer(6)]], // [M, 8, 2048]
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 128 threads = 4 SGs
    device const ExpertTile32& tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 64;

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1;
    uint m_off = sg_m * 16;
    bool has_h0 = (m_off < cnt);
    bool has_h1 = (m_off + 8 < cnt);

    threadgroup union {
        struct {
            half sX[32 * 32]; // 2 KB
            half sW[64 * 32]; // 4 KB -> 6 KB
        } ab;
        float sC[32 * 32];    // 4 KB
    } smem;

    simdgroup_float8x8 C0[4], C1[4];
    for (uint j = 0; j < 4; ++j) {
        C0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint x_tok = tid >> 2;        // 0..31
    uint x_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    uint lk_ld = (x_tok < cnt) ? x_tok : 0u;
    device const half* x_row = moe_act + uint64_t(tile.tok[lk_ld]) * (8 * 512) + tile.slot[lk_ld] * 512;

    uint w_row = tid >> 1;        // 0..63
    uint w_col = (tid & 1u) * 16u;// 0 or 16
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (2048 * 128) + uint64_t(gn) * 128;
    uint64_t es_row = uint64_t(eid) * (2048 * 8)   + uint64_t(gn) * 8;

    for (uint g = 0; g < 8; ++g) {
        half hsc = half(bf16_to_f32(Sd[es_row + g])), hbi = half(bf16_to_f32(Bd[es_row + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            device const half4* xs = (device const half4*)(x_row + kb + x_col);
            threadgroup half4*  xd = (threadgroup half4*)(smem.ab.sX + x_tok * 32 + x_col);
            xd[0] = xs[0];
            xd[1] = xs[1];

            uint wc = (kb + w_col) >> 2;
            uint4 p = *(device const uint4*)(Wd + ew_row + wc);
            threadgroup half4* dw = (threadgroup half4*)(smem.ab.sW + w_row * 32 + w_col);
            dw[0] = fma(half4(as_type<uchar4>(p.x)), hsc, hbi);
            dw[1] = fma(half4(as_type<uchar4>(p.y)), hsc, hbi);
            dw[2] = fma(half4(as_type<uchar4>(p.z)), hsc, hbi);
            dw[3] = fma(half4(as_type<uchar4>(p.w)), hsc, hbi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_h0) {
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, smem.ab.sX + m_off * 32 + kk, 32, ulong2(0), false);
                    if (has_h1) simdgroup_load(A1, smem.ab.sX + (m_off + 8) * 32 + kk, 32, ulong2(0), false);
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 B;
                        simdgroup_load(B, smem.ab.sW + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(C0[j], A0, B, C0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(C1[j], A1, B, C1[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint total_out = cnt * 32u;
    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n && has_h0) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(C0[j], smem.sC + m_off * 32 + j * 8, 32);
                if (has_h1) simdgroup_store(C1[j], smem.sC + (m_off + 8) * 32 + j * 8, 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < total_out; i += 128) {
            uint lk = i >> 5;
            uint lr = i & 31;
            uint m = tile.tok[lk];
            uint sl = tile.slot[lk];
            slot_out[uint64_t(m) * (8 * 2048) + sl * 2048 + col_base + lr] = top_w[m * 8 + sl] * smem.sC[i];
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Q4 (bits=4, gs=64) 32-token x 64-row K=32 128T AMX MoE Gate+Up+SwiGLU for Prefill
kernel void moe_routed_amx32_gu_q4(
    device const float*        x       [[buffer(0)]], // [M, 2048]
    device const ExpertTile32* tiles   [[buffer(1)]],
    device const uint*         Wg      [[buffer(2)]], // [256, 512, 256]
    device const ushort*       Sg      [[buffer(3)]], // [256, 512, 32]
    device const ushort*       Bg      [[buffer(4)]],
    device const uint*         Wu      [[buffer(5)]],
    device const ushort*       Su      [[buffer(6)]],
    device const ushort*       Bu      [[buffer(7)]],
    device half*               moe_act [[buffer(8)]], // [M, 8, 512]
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    device const ExpertTile32& tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 64;

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1;
    uint m_off = sg_m * 16;
    bool has_h0 = (m_off < cnt);
    bool has_h1 = (m_off + 8 < cnt);

    threadgroup union {
        struct {
            half sX[32 * 32];
            half sWg[64 * 32];
            half sWu[64 * 32];
        } ab;
        struct {
            float sG[32 * 32];
            float sU[32 * 32];
        } c;
    } smem;

    simdgroup_float8x8 Cg0[4], Cg1[4], Cu0[4], Cu1[4];
    for (uint j = 0; j < 4; ++j) {
        Cg0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cg1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint x_tok = tid >> 2;
    uint x_col = (tid & 3u) * 8u;
    uint m_ld  = (x_tok < cnt) ? tile.tok[x_tok] : tile.tok[0];
    device const float* x_row = x + uint64_t(m_ld) * 2048;

    uint w_row = tid >> 1;
    uint w_col = (tid & 1u) * 16u;
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (512 * 256) + uint64_t(gn) * 256;
    uint64_t es_row = uint64_t(eid) * (512 * 32)  + uint64_t(gn) * 32;

    for (uint g = 0; g < 32; ++g) {
        half hscg = half(bf16_to_f32(Sg[es_row + g])), hbig = half(bf16_to_f32(Bg[es_row + g]));
        half hscu = half(bf16_to_f32(Su[es_row + g])), hbiu = half(bf16_to_f32(Bu[es_row + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            device const float4* xs = (device const float4*)(x_row + kb + x_col);
            threadgroup half4*   xd = (threadgroup half4*)(smem.ab.sX + x_tok * 32 + x_col);
            xd[0] = half4(xs[0]);
            xd[1] = half4(xs[1]);

            uint wc = (kb + w_col) >> 3;
            half4 v0, v1, v2, v3;
            unpack_q4_16(*(device const uint2*)(Wg + ew_row + wc), v0, v1, v2, v3);
            threadgroup half4* dgw = (threadgroup half4*)(smem.ab.sWg + w_row * 32 + w_col);
            dgw[0] = fma(v0, hscg, hbig);
            dgw[1] = fma(v1, hscg, hbig);
            dgw[2] = fma(v2, hscg, hbig);
            dgw[3] = fma(v3, hscg, hbig);

            unpack_q4_16(*(device const uint2*)(Wu + ew_row + wc), v0, v1, v2, v3);
            threadgroup half4* duw = (threadgroup half4*)(smem.ab.sWu + w_row * 32 + w_col);
            duw[0] = fma(v0, hscu, hbiu);
            duw[1] = fma(v1, hscu, hbiu);
            duw[2] = fma(v2, hscu, hbiu);
            duw[3] = fma(v3, hscu, hbiu);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_h0) {
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, smem.ab.sX + m_off * 32 + kk, 32, ulong2(0), false);
                    if (has_h1) simdgroup_load(A1, smem.ab.sX + (m_off + 8) * 32 + kk, 32, ulong2(0), false);
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 Bgm, Bum;
                        simdgroup_load(Bgm, smem.ab.sWg + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(Cg0[j], A0, Bgm, Cg0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(Cg1[j], A1, Bgm, Cg1[j]);
                        simdgroup_load(Bum, smem.ab.sWu + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(Cu0[j], A0, Bum, Cu0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(Cu1[j], A1, Bum, Cu1[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint total_out = cnt * 32u;
    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n && has_h0) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(Cg0[j], smem.c.sG + m_off * 32 + j * 8, 32);
                simdgroup_store(Cu0[j], smem.c.sU + m_off * 32 + j * 8, 32);
                if (has_h1) {
                    simdgroup_store(Cg1[j], smem.c.sG + (m_off + 8) * 32 + j * 8, 32);
                    simdgroup_store(Cu1[j], smem.c.sU + (m_off + 8) * 32 + j * 8, 32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < total_out; i += 128) {
            uint lk = i >> 5;
            uint lr = i & 31;
            float gv = smem.c.sG[i];
            float act = fast_silu(gv) * smem.c.sU[i];
            moe_act[uint64_t(tile.tok[lk]) * (8 * 512) + tile.slot[lk] * 512 + col_base + lr] = half(act);
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Q4 (bits=4, gs=64) 32-token x 64-row K=32 128T AMX MoE Down for Prefill
kernel void moe_routed_amx32_down_q4(
    device const half*         moe_act  [[buffer(0)]], // [M, 8, 512]
    device const ExpertTile32* tiles    [[buffer(1)]],
    device const float*        top_w    [[buffer(2)]], // [M, 8]
    device const uint*         Wd       [[buffer(3)]], // [256, 2048, 64]
    device const ushort*       Sd       [[buffer(4)]], // [256, 2048, 8]
    device const ushort*       Bd       [[buffer(5)]],
    device float*              slot_out [[buffer(6)]], // [M, 8, 2048]
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    device const ExpertTile32& tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 64;

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1;
    uint m_off = sg_m * 16;
    bool has_h0 = (m_off < cnt);
    bool has_h1 = (m_off + 8 < cnt);

    threadgroup union {
        struct {
            half sX[32 * 32];
            half sW[64 * 32];
        } ab;
        float sC[32 * 32];
    } smem;

    simdgroup_float8x8 C0[4], C1[4];
    for (uint j = 0; j < 4; ++j) {
        C0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint x_tok = tid >> 2;
    uint x_col = (tid & 3u) * 8u;
    uint lk_ld = (x_tok < cnt) ? x_tok : 0u;
    device const half* x_row = moe_act + uint64_t(tile.tok[lk_ld]) * (8 * 512) + tile.slot[lk_ld] * 512;

    uint w_row = tid >> 1;
    uint w_col = (tid & 1u) * 16u;
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (2048 * 64) + uint64_t(gn) * 64;
    uint64_t es_row = uint64_t(eid) * (2048 * 8)  + uint64_t(gn) * 8;

    for (uint g = 0; g < 8; ++g) {
        half hsc = half(bf16_to_f32(Sd[es_row + g])), hbi = half(bf16_to_f32(Bd[es_row + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            device const half4* xs = (device const half4*)(x_row + kb + x_col);
            threadgroup half4*  xd = (threadgroup half4*)(smem.ab.sX + x_tok * 32 + x_col);
            xd[0] = xs[0];
            xd[1] = xs[1];

            uint wc = (kb + w_col) >> 3;
            half4 v0, v1, v2, v3;
            unpack_q4_16(*(device const uint2*)(Wd + ew_row + wc), v0, v1, v2, v3);
            threadgroup half4* dw = (threadgroup half4*)(smem.ab.sW + w_row * 32 + w_col);
            dw[0] = fma(v0, hsc, hbi);
            dw[1] = fma(v1, hsc, hbi);
            dw[2] = fma(v2, hsc, hbi);
            dw[3] = fma(v3, hsc, hbi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_h0) {
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, smem.ab.sX + m_off * 32 + kk, 32, ulong2(0), false);
                    if (has_h1) simdgroup_load(A1, smem.ab.sX + (m_off + 8) * 32 + kk, 32, ulong2(0), false);
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 B;
                        simdgroup_load(B, smem.ab.sW + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(C0[j], A0, B, C0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(C1[j], A1, B, C1[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint total_out = cnt * 32u;
    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n && has_h0) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(C0[j], smem.sC + m_off * 32 + j * 8, 32);
                if (has_h1) simdgroup_store(C1[j], smem.sC + (m_off + 8) * 32 + j * 8, 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < total_out; i += 128) {
            uint lk = i >> 5;
            uint lr = i & 31;
            uint m = tile.tok[lk];
            uint sl = tile.slot[lk];
            slot_out[uint64_t(m) * (8 * 2048) + sl * 2048 + col_base + lr] = top_w[m * 8 + sl] * smem.sC[i];
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Q6 (bits=6, gs=64) 32-token x 64-row K=32 128T AMX MoE Gate+Up+SwiGLU for Prefill
kernel void moe_routed_amx32_gu_q6(
    device const float*        x       [[buffer(0)]], // [M, 2048]
    device const ExpertTile32* tiles   [[buffer(1)]],
    device const uint*         Wg      [[buffer(2)]], // [256, 512, 384] U32
    device const ushort*       Sg      [[buffer(3)]], // [256, 512, 32]
    device const ushort*       Bg      [[buffer(4)]],
    device const uint*         Wu      [[buffer(5)]],
    device const ushort*       Su      [[buffer(6)]],
    device const ushort*       Bu      [[buffer(7)]],
    device half*               moe_act [[buffer(8)]], // [M, 8, 512]
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    device const ExpertTile32& tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 64;

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1;
    uint m_off = sg_m * 16;
    bool has_h0 = (m_off < cnt);
    bool has_h1 = (m_off + 8 < cnt);

    threadgroup union {
        struct {
            half sX[32 * 32];
            half sWg[64 * 32];
            half sWu[64 * 32];
        } ab;
        struct {
            float sG[32 * 32];
            float sU[32 * 32];
        } c;
    } smem;

    simdgroup_float8x8 Cg0[4], Cg1[4], Cu0[4], Cu1[4];
    for (uint j = 0; j < 4; ++j) {
        Cg0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cg1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint x_tok = tid >> 2;
    uint x_col = (tid & 3u) * 8u;
    uint m_ld  = (x_tok < cnt) ? tile.tok[x_tok] : tile.tok[0];
    device const float* x_row = x + uint64_t(m_ld) * 2048;

    uint w_row = tid >> 1;
    uint w_sub = tid & 1u;
    uint w_col = w_sub * 16u;
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (512 * 384) + uint64_t(gn) * 384;
    uint64_t es_row = uint64_t(eid) * (512 * 32)  + uint64_t(gn) * 32;

    for (uint g = 0; g < 32; ++g) {
        half hscg = half(bf16_to_f32(Sg[es_row + g])), hbig = half(bf16_to_f32(Bg[es_row + g]));
        half hscu = half(bf16_to_f32(Su[es_row + g])), hbiu = half(bf16_to_f32(Bu[es_row + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            device const float4* xs = (device const float4*)(x_row + kb + x_col);
            threadgroup half4*   xd = (threadgroup half4*)(smem.ab.sX + x_tok * 32 + x_col);
            xd[0] = half4(xs[0]);
            xd[1] = half4(xs[1]);

            uint wc = g * 12 + (half_g * 2 + w_sub) * 3;
            half4 v0, v1, v2, v3;
            device const uint* pg = Wg + ew_row + wc;
            unpack_q6_16(pg[0], pg[1], pg[2], v0, v1, v2, v3);
            threadgroup half4* dgw = (threadgroup half4*)(smem.ab.sWg + w_row * 32 + w_col);
            dgw[0] = fma(v0, hscg, hbig);
            dgw[1] = fma(v1, hscg, hbig);
            dgw[2] = fma(v2, hscg, hbig);
            dgw[3] = fma(v3, hscg, hbig);

            device const uint* pu = Wu + ew_row + wc;
            unpack_q6_16(pu[0], pu[1], pu[2], v0, v1, v2, v3);
            threadgroup half4* duw = (threadgroup half4*)(smem.ab.sWu + w_row * 32 + w_col);
            duw[0] = fma(v0, hscu, hbiu);
            duw[1] = fma(v1, hscu, hbiu);
            duw[2] = fma(v2, hscu, hbiu);
            duw[3] = fma(v3, hscu, hbiu);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_h0) {
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, smem.ab.sX + m_off * 32 + kk, 32, ulong2(0), false);
                    if (has_h1) simdgroup_load(A1, smem.ab.sX + (m_off + 8) * 32 + kk, 32, ulong2(0), false);
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 Bgm, Bum;
                        simdgroup_load(Bgm, smem.ab.sWg + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(Cg0[j], A0, Bgm, Cg0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(Cg1[j], A1, Bgm, Cg1[j]);
                        simdgroup_load(Bum, smem.ab.sWu + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(Cu0[j], A0, Bum, Cu0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(Cu1[j], A1, Bum, Cu1[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint total_out = cnt * 32u;
    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n && has_h0) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(Cg0[j], smem.c.sG + m_off * 32 + j * 8, 32);
                simdgroup_store(Cu0[j], smem.c.sU + m_off * 32 + j * 8, 32);
                if (has_h1) {
                    simdgroup_store(Cg1[j], smem.c.sG + (m_off + 8) * 32 + j * 8, 32);
                    simdgroup_store(Cu1[j], smem.c.sU + (m_off + 8) * 32 + j * 8, 32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < total_out; i += 128) {
            uint lk = i >> 5;
            uint lr = i & 31;
            float gv = smem.c.sG[i];
            float act = fast_silu(gv) * smem.c.sU[i];
            moe_act[uint64_t(tile.tok[lk]) * (8 * 512) + tile.slot[lk] * 512 + col_base + lr] = half(act);
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Q6 (bits=6, gs=64) 32-token x 64-row K=32 128T AMX MoE Down for Prefill
kernel void moe_routed_amx32_down_q6(
    device const half*         moe_act  [[buffer(0)]], // [M, 8, 512]
    device const ExpertTile32* tiles    [[buffer(1)]],
    device const float*        top_w    [[buffer(2)]], // [M, 8]
    device const uint*         Wd       [[buffer(3)]], // [256, 2048, 96]
    device const ushort*       Sd       [[buffer(4)]], // [256, 2048, 8]
    device const ushort*       Bd       [[buffer(5)]],
    device float*              slot_out [[buffer(6)]], // [M, 8, 2048]
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    device const ExpertTile32& tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 64;

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1;
    uint m_off = sg_m * 16;
    bool has_h0 = (m_off < cnt);
    bool has_h1 = (m_off + 8 < cnt);

    threadgroup union {
        struct {
            half sX[32 * 32];
            half sW[64 * 32];
        } ab;
        float sC[32 * 32];
    } smem;

    simdgroup_float8x8 C0[4], C1[4];
    for (uint j = 0; j < 4; ++j) {
        C0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint x_tok = tid >> 2;
    uint x_col = (tid & 3u) * 8u;
    uint lk_ld = (x_tok < cnt) ? x_tok : 0u;
    device const half* x_row = moe_act + uint64_t(tile.tok[lk_ld]) * (8 * 512) + tile.slot[lk_ld] * 512;

    uint w_row = tid >> 1;
    uint w_sub = tid & 1u;
    uint w_col = w_sub * 16u;
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (2048 * 96) + uint64_t(gn) * 96;
    uint64_t es_row = uint64_t(eid) * (2048 * 8)  + uint64_t(gn) * 8;

    for (uint g = 0; g < 8; ++g) {
        half hsc = half(bf16_to_f32(Sd[es_row + g])), hbi = half(bf16_to_f32(Bd[es_row + g]));
        for (uint half_g = 0; half_g < 2; ++half_g) {
            uint kb = g * 64 + half_g * 32;
            device const half4* xs = (device const half4*)(x_row + kb + x_col);
            threadgroup half4*  xd = (threadgroup half4*)(smem.ab.sX + x_tok * 32 + x_col);
            xd[0] = xs[0];
            xd[1] = xs[1];

            uint wc = g * 12 + (half_g * 2 + w_sub) * 3;
            half4 v0, v1, v2, v3;
            device const uint* pd = Wd + ew_row + wc;
            unpack_q6_16(pd[0], pd[1], pd[2], v0, v1, v2, v3);
            threadgroup half4* dw = (threadgroup half4*)(smem.ab.sW + w_row * 32 + w_col);
            dw[0] = fma(v0, hsc, hbi);
            dw[1] = fma(v1, hsc, hbi);
            dw[2] = fma(v2, hsc, hbi);
            dw[3] = fma(v3, hsc, hbi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_h0) {
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, smem.ab.sX + m_off * 32 + kk, 32, ulong2(0), false);
                    if (has_h1) simdgroup_load(A1, smem.ab.sX + (m_off + 8) * 32 + kk, 32, ulong2(0), false);
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 B;
                        simdgroup_load(B, smem.ab.sW + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0), true);
                        simdgroup_multiply_accumulate(C0[j], A0, B, C0[j]);
                        if (has_h1) simdgroup_multiply_accumulate(C1[j], A1, B, C1[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint total_out = cnt * 32u;
    for (uint half_n = 0; half_n < 2; ++half_n) {
        if (sg_n == half_n && has_h0) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(C0[j], smem.sC + m_off * 32 + j * 8, 32);
                if (has_h1) simdgroup_store(C1[j], smem.sC + (m_off + 8) * 32 + j * 8, 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32;
        for (uint i = tid; i < total_out; i += 128) {
            uint lk = i >> 5;
            uint lr = i & 31;
            uint m = tile.tok[lk];
            uint sl = tile.slot[lk];
            slot_out[uint64_t(m) * (8 * 2048) + sl * 2048 + col_base + lr] = top_w[m * 8 + sl] * smem.sC[i];
        }
        if (half_n == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void swiglu_batch(
    device float*       gate_io [[buffer(0)]],
    device const float* up_in   [[buffer(1)]],
    constant uint&      total   [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]])
{
    if (tid >= total) return;
    gate_io[tid] = fast_silu(gate_io[tid]) * up_in[tid];
}

kernel void moe_reduce_hc_batch(
    device const float* slot_out   [[buffer(0)]], // [M, 8, 2048]
    device const float* shared_out [[buffer(1)]], // [M, 2048]
    device const float* shared_w   [[buffer(2)]], // [M]
    device const float* inject_w   [[buffer(3)]], // [M, 4]
    device float*       hc_state   [[buffer(4)]], // [M, 8192]
    constant uint&      M          [[buffer(5)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= 2048 || m >= M) return;
    uint64_t sbase = uint64_t(m) * (8 * 2048) + d;
    float acc = shared_w[m] * shared_out[uint64_t(m) * 2048 + d];
    for (uint e = 0; e < 8; ++e) acc += slot_out[sbase + e * 2048];
    float4 iw = *(device const float4*)(inject_w + m * 4);
    uint64_t hb = uint64_t(m) * 8192;
    hc_state[hb + 0 * 2048 + d] += acc * iw.x;
    hc_state[hb + 1 * 2048 + d] += acc * iw.y;
    hc_state[hb + 2 * 2048 + d] += acc * iw.z;
    hc_state[hb + 3 * 2048 + d] += acc * iw.w;
}

// ============================================================================
// 10. Batched INT8 Symmetric KV Cache Variants
// ============================================================================
kernel void attn_prep_kv_batch_i8(
    device const float*  k_raw      [[buffer(0)]], // [M, 512]
    device const float*  v_raw      [[buffer(1)]], // [M, 512]
    device const ushort* k_norm     [[buffer(2)]],
    device char*         k_cache    [[buffer(3)]],
    device char*         v_cache    [[buffer(4)]],
    device half*         k_scale    [[buffer(5)]],
    device half*         v_scale    [[buffer(6)]],
    constant uint&       pos0       [[buffer(7)]],
    constant uint&       max_seq    [[buffer(8)]],
    constant float&      theta      [[buffer(9)]],
    constant float&      eps        [[buffer(10)]],
    device const int4*   pos3d      [[buffer(11)]],
    constant uint&       use_mrope  [[buffer(12)]],
    constant int&        rope_delta [[buffer(13)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (2, M)
    uint2 tid2                      [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, h = tg_id.x, m = tg_id.y;
    uint pos = pos0 + m;
    float kv = k_raw[uint64_t(m) * 512 + h * 256 + tid];
    float vv = v_raw[uint64_t(m) * 512 + h * 256 + tid];

    float ss = simd_sum(kv * kv);
    threadgroup float sg_buf[8], sg_buf2[8];
    threadgroup float s_k[256];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_k[tid] = kv * sg_buf[0] * bf16_to_f32(k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_k = s_k[tid];
    if (tid < 32) {
        float rp = (use_mrope != 0u) ? qwen4_mrope_pos(tid, pos3d[m]) : float(int(pos) + rope_delta);
        float ang = rp / pow(theta, float(2 * tid) / 64.0f);
        out_k = s_k[tid] * cos(ang) - s_k[tid + 32] * sin(ang);
    } else if (tid < 64) {
        uint i = tid - 32;
        float rp = (use_mrope != 0u) ? qwen4_mrope_pos(i, pos3d[m]) : float(int(pos) + rope_delta);
        float ang = rp / pow(theta, float(2 * i) / 64.0f);
        out_k = s_k[tid] * cos(ang) + s_k[i] * sin(ang);
    }

    float kmx = simd_max(abs(out_k));
    float vmx = simd_max(abs(vv));
    if (lid == 0) { sg_buf[sg_id] = kmx; sg_buf2[sg_id] = vmx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float gk = simd_max((lid < 8) ? sg_buf[lid] : 0.0f);
        float gv = simd_max((lid < 8) ? sg_buf2[lid] : 0.0f);
        if (lid == 0) {
            sg_buf[0]  = max(gk / 127.0f, 1e-7f);
            sg_buf2[0] = max(gv / 127.0f, 1e-7f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ks = sg_buf[0], vs = sg_buf2[0];
    uint64_t sc_idx = uint64_t(h) * max_seq + pos;
    if (tid == 0) { k_scale[sc_idx] = half(ks); v_scale[sc_idx] = half(vs); }
    uint64_t dst = sc_idx * 256 + tid;
    k_cache[dst] = char(clamp(rint(out_k / ks), -127.0f, 127.0f));
    v_cache[dst] = char(clamp(rint(vv / vs), -127.0f, 127.0f));
}

kernel void attn_gqa_sdpa_batch_i8(
    device const float* q_in       [[buffer(0)]], // [M, 4096]
    device const float* gate_in    [[buffer(1)]], // [M, 4096]
    device const char*  k_cache    [[buffer(2)]],
    device const char*  v_cache    [[buffer(3)]],
    device const half*  k_scale    [[buffer(4)]],
    device const half*  v_scale    [[buffer(5)]],
    device const uint*  sel_blocks [[buffer(6)]], // [M, 512]
    device float*       out        [[buffer(7)]], // [M, 4096]
    constant uint&      pos0       [[buffer(8)]],
    constant uint&      max_seq    [[buffer(9)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]], // (16, M)
    uint2 tid2                     [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, qh = tg_id.x, m = tg_id.y;
    uint seq_len = pos0 + m + 1u;
    uint kvh = qh >> 3;
    constexpr float scale = 0.0625f;

    uint64_t qbase = uint64_t(m) * 4096 + qh * 256;
    device const float* q_ptr = q_in + qbase + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;

    uint64_t sc_base = uint64_t(kvh) * max_seq;
    uint64_t kv_base = sc_base * 256;
    uint num_blks = seq_len >> 2;
    bool use_sparse = (num_blks > 512u);
    uint complete_toks = num_blks << 2;
    uint tail_toks = seq_len - complete_toks;
    uint total_iters = use_sparse ? (2048u + tail_toks) : seq_len;
    device const uint* sb = sel_blocks + uint64_t(m) * 512;

    for (uint idx = sg_id; idx < total_iters; idx += 8) {
        uint tok_pos = use_sparse
            ? ((idx < 2048u) ? ((sb[idx >> 2] << 2) + (idx & 3u)) : (complete_toks + (idx - 2048u)))
            : idx;

        float ks = float(k_scale[sc_base + tok_pos]);
        float vs = float(v_scale[sc_base + tok_pos]);
        uint64_t off = kv_base + uint64_t(tok_pos) * 256 + lid * 8;
        float4 k0 = float4(*(device const char4*)(k_cache + off));
        float4 k1 = float4(*(device const char4*)(k_cache + off + 4));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * ks;

        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;

        float4 v0 = float4(*(device const char4*)(v_cache + off));
        float4 v1 = float4(*(device const char4*)(v_cache + off + 4));
        float pv = p * vs;
        o0 = o0 * f + pv * v0;
        o1 = o1 * f + pv * v1;
    }

    threadgroup float s_m[8], s_l[8], s_o[8][256];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 8])     = o0;
    *(threadgroup float4*)(&s_o[sg_id][lid * 8 + 4]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -3.4e38f;
    for (uint s = 0; s < 8; ++s) gm = max(gm, s_m[s]);
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < 8; ++s) {
        float w = exp(s_m[s] - gm);
        gl += s_l[s] * w;
        go += s_o[s][tid] * w;
    }
    float res = (gl > 0.0f) ? (go / gl) : 0.0f;
    out[qbase + tid] = res * fast_sigmoid(gate_in[qbase + tid]);
}
