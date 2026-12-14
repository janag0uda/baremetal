// ============================================================================
// qwen4flash v9 — Peak-BW Small-M (M=1..8) Speculative Verify & Commit Kernels
//   * Zero-copy verify: NEVER mutates dn_rec_state, dn_conv_state, or ple_conv_state!
//   * Weight-reuse Q8 GEMM (qgemm_smallm_q8): reads each weight ONCE for all M<=8 tokens!
//   * Unique-expert grouped MoE verify: reads each unique expert ONCE across M<=8 tokens!
//   * Inline DFlash 2 hidden-state tap capture at layers [20, 24, 28, 32, 36]!
//   * Batched M<=8 lm_head argmax / logits + top-16 candidate extraction for DFlash 2!
// ============================================================================

struct UniqueExp8 {
    uint eid;
    uint cnt;
    uint tok[8];
    uint slot[8];
};

// Apple7/8 (M1/M2) register-matrix helpers (adapted from splash-m1 sgmatrix.h):
// Zero threadgroup memory, zero K-loop barriers, 2-op IEEE-754 half unpack via 0x6400 (1024.0h, ULP=1),
// and deferred per-group affine scaling (acc += scale * dot + bias * sum_x).
static inline uint sg_lane_fm(uint lid) {
    uint qid = lid >> 2;
    return (qid & 4u) | ((lid >> 1) & 3u);
}
static inline uint sg_lane_fn(uint lid) {
    uint qid = lid >> 2;
    return ((qid & 2u) << 1) | ((lid & 1u) << 1);
}
static inline void sg_mma_hhf(thread float2& c, half2 a, half2 b) {
    simdgroup_half8x8 A, B;
    simdgroup_float8x8 C, D;
    reinterpret_cast<thread half2&>(A.thread_elements()) = a;
    reinterpret_cast<thread half2&>(B.thread_elements()) = b;
    reinterpret_cast<thread float2&>(C.thread_elements()) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = reinterpret_cast<thread float2&>(D.thread_elements());
}
static inline half2 q8_pair_to_half2(uint b0, uint b1) {
    return as_type<half2>((b0 | (b1 << 16)) | 0x64006400u) - half2(1024.0h);
}
// Accumulates one 64-element Q8 quant group g into `acc` [row=g_row, tokens=(m0,m1)] completely in registers!
// Uses permutation k(col, s) = col*8 + s so lane (fm, fn) reads ONE contiguous uint4 of W and TWO contiguous
// half4 pairs of X with zero weight repacking, zero smem, and zero barriers.
static inline void q8_reg_mma_group(
    device const half*   x_h,
    device const uint*   W,
    device const ushort* S,
    device const ushort* B,
    uint g_row, bool valid_r,
    uint m0, uint m1,
    uint K, uint ku, uint ng,
    uint g, uint fm, uint fn,
    thread float2& acc)
{
    uint kb = g * 64 + fm * 8;
    device const half4* xp0 = (device const half4*)(x_h + uint64_t(m0) * K + kb);
    device const half4* xp1 = (device const half4*)(x_h + uint64_t(m1) * K + kb);
    half4 x0a = xp0[0], x0b = xp0[1];
    half4 x1a = xp1[0], x1b = xp1[1];

    // Group sum of X over all 64 elements (lane XOR masks 2, 4, 16 sweep all 8 values of fm at fixed fn!)
    half4 s0h = x0a + x0b;
    half4 s1h = x1a + x1b;
    float2 sx = float2(float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                       float(s1h.x + s1h.y) + float(s1h.z + s1h.w));
    sx += simd_shuffle_xor(sx, 2);
    sx += simd_shuffle_xor(sx, 4);
    sx += simd_shuffle_xor(sx, 16);

    uint4 wp = valid_r ? *(device const uint4*)(W + uint64_t(g_row) * ku + g * 16 + fn * 2) : uint4(0);
    float2 dot = float2(0.0f);

    sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
    sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));

    if (valid_r) {
        float sc = bf16_to_f32(S[uint64_t(g_row) * ng + g]);
        float bi = bf16_to_f32(B[uint64_t(g_row) * ng + g]);
        acc = fma(dot, sc, fma(sx, bi, acc));
    }
}

// 1. Small-M HC Norm: Grid (4, M, 1) x 256t -> writes BOTH FP32 norm_out AND FP16 norm_out_h
kernel void hc_norm_smallm(
    device const float*  hc_in      [[buffer(0)]], // [M, 8192]
    device const ushort* norm_w     [[buffer(1)]], // [8192] bf16
    device float*        norm_out   [[buffer(2)]], // [M, 8192]
    device half*         norm_out_h [[buffer(3)]], // [M, 8192]
    constant uint&       D          [[buffer(4)]],
    constant float&      eps        [[buffer(5)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (4, M)
    uint2 tid2                      [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint s = tg_id.x, m = tg_id.y, tid = tid2.x;
    uint64_t m_off = uint64_t(m) * (4 * D);
    uint s_off = s * D;
    uint idx0 = s_off + (tid << 2);
    uint idx1 = s_off + ((tid + 256) << 2);

    float4 v0 = *(device const float4*)(hc_in + m_off + idx0);
    float4 v1 = *(device const float4*)(hc_in + m_off + idx1);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_buf[0];

    ushort4 nw0 = *(device const ushort4*)(norm_w + idx0);
    float4 nv0 = v0 * inv_rms * float4(bf16_to_f32(nw0.x), bf16_to_f32(nw0.y), bf16_to_f32(nw0.z), bf16_to_f32(nw0.w));
    *(device float4*)(norm_out + m_off + idx0) = nv0;
    *(device half4*)(norm_out_h + m_off + idx0) = half4(nv0);

    ushort4 nw1 = *(device const ushort4*)(norm_w + idx1);
    float4 nv1 = v1 * inv_rms * float4(bf16_to_f32(nw1.x), bf16_to_f32(nw1.y), bf16_to_f32(nw1.z), bf16_to_f32(nw1.w));
    *(device float4*)(norm_out + m_off + idx1) = nv1;
    *(device half4*)(norm_out_h + m_off + idx1) = half4(nv1);
}

// 2a. Zero-Smem Register-Matrix AMX8 SplitK4 Q8 GEMM for M = 1..8, N > 1024!
//     (4 SGs split K into 4 quarters; ZERO smem & ZERO barriers in K-loop; 0x6400 half unpack + deferred scale/bias!)
//     Grid: ceil(N / 8) TGs x 128 threads
kernel void qgemm_smallm_q8(
    device const half*   x_h     [[buffer(0)]], // [M, K] half
    device const uint*   W       [[buffer(1)]], // [N, K/4]
    device const ushort* S       [[buffer(2)]], // [N, K/64]
    device const ushort* B       [[buffer(3)]], // [N, K/64]
    device float*        out_f   [[buffer(4)]], // op 0/2: float*, op 1/3: half*
    device float*        aux     [[buffer(5)]], // op 2: inj[M,4], op 3: inj_out[M,4]
    constant uint&       N       [[buffer(6)]],
    constant uint&       K       [[buffer(7)]],
    constant uint&       M       [[buffer(8)]],
    constant uint&       op_mode [[buffer(9)]],
    uint tg_id                   [[threadgroup_position_in_grid]], // ceil(N / 8)
    uint tid                     [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint n0 = tg_id * 8;
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = g0 + g_per_sg;

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    bool valid_r = (g_row < N);
    uint m0 = min(fn, M - 1);
    uint m1 = min(fn + 1, M - 1);

    float2 acc = float2(0.0f);
    for (uint g = g0; g < g1; ++g) {
        q8_reg_mma_group(x_h, W, S, B, g_row, valid_r, m0, m1, K, ku, ng, g, fm, fn, acc);
    }

    threadgroup float sOut[4][64]; // only 1 KB total (down from 8 KB!)
    sOut[sg_id][fn * 8 + fm] = acc.x;
    sOut[sg_id][(fn + 1) * 8 + fm] = acc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8) {
        uint m = tid >> 3;
        uint row = n0 + (tid & 7);
        if (row < N) {
            float v = (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
            if (op_mode == 0) {
                out_f[uint64_t(m) * N + row] = v;
            } else if (op_mode == 1) {
                ((device half*)out_f)[uint64_t(m) * N + row] = half(v);
            } else if (op_mode == 2) {
                float4 iw = *(device const float4*)(aux + m * 4);
                uint64_t hb = uint64_t(m) * 8192;
                out_f[hb + 0 * 2048 + row] += v * iw.x;
                out_f[hb + 1 * 2048 + row] += v * iw.y;
                out_f[hb + 2 * 2048 + row] += v * iw.z;
                out_f[hb + 3 * 2048 + row] += v * iw.w;
            } else {
                if (row < 256) ((device half*)out_f)[uint64_t(m) * 256 + row] = half(fast_silu(v * 0.25f));
                else           aux[uint64_t(m) * 4 + (row - 256)] = 2.0f * fast_sigmoid(v * 0.25f);
            }
        }
    }
}

// 2b. Zero-Spill Unrolled 1-SG-per-Row Q8 GEMM for small-N (N <= 1024, e.g. hc_down [260x8192] -> 260 TGs = 5.4 TGs/core!)
//     Grid: N TGs x 32 threads (1 row/TG, ZERO smem, ZERO barriers!)
kernel void qgemm_smallm_unroll_q8(
    device const half*   x_h     [[buffer(0)]],
    device const uint*   W       [[buffer(1)]],
    device const ushort* S       [[buffer(2)]],
    device const ushort* B       [[buffer(3)]],
    device float*        out_f   [[buffer(4)]],
    device float*        aux     [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       K       [[buffer(7)]],
    constant uint&       M       [[buffer(8)]],
    constant uint&       op_mode [[buffer(9)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    if (row >= N) return;
    uint ng = K >> 6, ku = K >> 2;
    uint g_sub = lid >> 2, w_sub = lid & 3;
    device const uint*   wr = W + uint64_t(row) * ku;
    device const ushort* sr = S + uint64_t(row) * ng;
    device const ushort* br = B + uint64_t(row) * ng;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    uint m1 = min(1u, M - 1), m2 = min(2u, M - 1), m3 = min(3u, M - 1);
    uint m4 = min(4u, M - 1), m5 = min(5u, M - 1), m6 = min(6u, M - 1), m7 = min(7u, M - 1);

    for (uint g = g_sub; g < ng; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        uint4 p = *(device const uint4*)(wr + (kb >> 2));
        float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
        #define DM_U(idx, ac) { \
            device const half4* xp = (device const half4*)(x_h + uint64_t(idx) * K + kb); \
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
            half4 d = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)), fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w))))); \
            half4 s = (x0 + x1) + (x2 + x3); \
            ac = fma(sc, float(d.x + d.y) + float(d.z + d.w), fma(bi, float(s.x + s.y) + float(s.z + s.w), ac)); \
        }
        DM_U(0, a0); DM_U(m1, a1); DM_U(m2, a2); DM_U(m3, a3);
        DM_U(m4, a4); DM_U(m5, a5); DM_U(m6, a6); DM_U(m7, a7);
        #undef DM_U
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lid == 0) {
        #define STORE_U(m_idx, val) if (M > m_idx) { \
            if (op_mode == 0) out_f[uint64_t(m_idx) * N + row] = val; \
            else if (op_mode == 1) ((device half*)out_f)[uint64_t(m_idx) * N + row] = half(val); \
            else if (op_mode == 2) { \
                float4 iw = *(device const float4*)(aux + m_idx * 4); \
                uint64_t hb = uint64_t(m_idx) * 8192; \
                out_f[hb + 0 * 2048 + row] += val * iw.x; out_f[hb + 1 * 2048 + row] += val * iw.y; \
                out_f[hb + 2 * 2048 + row] += val * iw.z; out_f[hb + 3 * 2048 + row] += val * iw.w; \
            } else { \
                if (row < 256) ((device half*)out_f)[uint64_t(m_idx) * 256 + row] = half(fast_silu(val * 0.25f)); \
                else           aux[uint64_t(m_idx) * 4 + (row - 256)] = 2.0f * fast_sigmoid(val * 0.25f); \
            } \
        }
        STORE_U(0, a0); STORE_U(1, a1); STORE_U(2, a2); STORE_U(3, a3);
        STORE_U(4, a4); STORE_U(5, a5); STORE_U(6, a6); STORE_U(7, a7);
        #undef STORE_U
    }
}

// 2c. Fused 4-Matrix AMX8 SplitK4 Q8 GEMM (K=2048): runs qkv+z+a+b OR q+k+v+idx_qk in ONE single launch!
//     Grid: (N0+N1+N2+N3)/8 TGs x 128 threads (all N_i are multiples of 8!)
kernel void qgemm_multi4_amx8_q8(
    device const half*   x_h  [[buffer(0)]], // [M, 2048]
    device const uint*   W0   [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* O0 [[buffer(4)]],
    device const uint*   W1   [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* O1 [[buffer(8)]],
    device const uint*   W2   [[buffer(9)]], device const ushort* S2 [[buffer(10)]], device const ushort* B2 [[buffer(11)]], device float* O2 [[buffer(12)]],
    device const uint*   W3   [[buffer(13)]], device const ushort* S3 [[buffer(14)]], device const ushort* B3 [[buffer(15)]], device float* O3 [[buffer(16)]],
    constant uint4&      Ns   [[buffer(17)]], // (N0, N1, N2, N3)
    constant uint&       M    [[buffer(18)]],
    uint tg_id                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]],
    uint sg_id                [[simdgroup_index_in_threadgroup]],
    uint lid                  [[thread_index_in_simdgroup]])
{
    uint gr = tg_id * 8;
    device const uint*   W;
    device const ushort* S;
    device const ushort* B;
    device float*        O;
    uint N, n0;
    if (gr < Ns.x) {
        W = W0; S = S0; B = B0; O = O0; N = Ns.x; n0 = gr;
    } else if (gr < Ns.x + Ns.y) {
        W = W1; S = S1; B = B1; O = O1; N = Ns.y; n0 = gr - Ns.x;
    } else if (gr < Ns.x + Ns.y + Ns.z) {
        W = W2; S = S2; B = B2; O = O2; N = Ns.z; n0 = gr - Ns.x - Ns.y;
    } else {
        W = W3; S = S3; B = B3; O = O3; N = Ns.w; n0 = gr - Ns.x - Ns.y - Ns.z;
    }

    uint g0 = sg_id * 8;
    uint g1 = g0 + 8;

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    uint m0 = min(fn, M - 1);
    uint m1 = min(fn + 1, M - 1);

    float2 acc = float2(0.0f);
    for (uint g = g0; g < g1; ++g) {
        q8_reg_mma_group(x_h, W, S, B, g_row, true, m0, m1, 2048, 512, 32, g, fm, fn, acc);
    }

    threadgroup float sOut[4][64];
    sOut[sg_id][fn * 8 + fm] = acc.x;
    sOut[sg_id][(fn + 1) * 8 + fm] = acc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8) {
        uint m = tid >> 3, ln = tid & 7;
        O[uint64_t(m) * N + n0 + ln] = (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
    }
}

// 3. Hardware AMX8 4-Stream HC Mix-Up + Reduce + Inline DFlash2 Tap Capture!
//    Grid: 256 TGs x 128 threads (8 dims/TG, 4 SGs = 4 streams in parallel, shared sX[8*64] -> 1.54x faster!)
kernel void hc_up_reduce_smallm_q8(
    device const half*   x_h      [[buffer(0)]], // [M, 256] half
    device const uint*   W        [[buffer(1)]], // [8192, 64]
    device const ushort* S        [[buffer(2)]], // [8192, 4]
    device const ushort* B        [[buffer(3)]], // [8192, 4]
    device const float*  normed   [[buffer(4)]], // [M, 8192]
    device half*         out_h    [[buffer(5)]], // [M, 2048] half
    device float*        df_taps  [[buffer(6)]], // [M, 5 * 2048] float (or dummy)
    constant uint&       M        [[buffer(7)]],
    constant int&        tap_slot [[buffer(8)]], // 0..4 or -1
    uint tg_id                    [[threadgroup_position_in_grid]], // 0..255 (d0 = tg_id * 8)
    uint tid                      [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..3 = stream s
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint d0 = tg_id * 8;
    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = sg_id * 2048 + d0 + fm;
    uint m0 = min(fn, M - 1);
    uint m1 = min(fn + 1, M - 1);

    float2 acc = float2(0.0f);
    for (uint g = 0; g < 4; ++g) {
        q8_reg_mma_group(x_h, W, S, B, g_row, true, m0, m1, 256, 64, 4, g, fm, fn, acc);
    }

    threadgroup float sOut[4][64];
    sOut[sg_id][fn * 8 + fm] = acc.x;
    sOut[sg_id][(fn + 1) * 8 + fm] = acc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8) {
        uint m = tid >> 3, ln = tid & 7;
        uint d = d0 + ln;
        uint64_t nb = uint64_t(m) * 8192 + d;
        float val = (fast_sigmoid(sOut[0][tid]) * normed[nb + 0 * 2048] +
                     fast_sigmoid(sOut[1][tid]) * normed[nb + 1 * 2048] +
                     fast_sigmoid(sOut[2][tid]) * normed[nb + 2 * 2048] +
                     fast_sigmoid(sOut[3][tid]) * normed[nb + 3 * 2048]) * 0.25f;
        out_h[uint64_t(m) * 2048 + d] = half(val);
        if (tap_slot >= 0) {
            df_taps[uint64_t(m) * 10240 + uint64_t(tap_slot) * 2048 + d] = val;
        }
    }
}

// Helper to copy a slice of buf_x [row0 .. row0 + n_rows - 1, 2048] into df_taps during prefill
kernel void tap_copy_batch(
    device const float* x_in     [[buffer(0)]],
    device float*       df_taps  [[buffer(1)]],
    constant uint&      row0     [[buffer(2)]],
    constant uint&      n_rows   [[buffer(3)]],
    constant uint&      tap_slot [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]) // (2048, n_rows)
{
    uint d = gid.x, r = gid.y;
    if (d >= 2048 || r >= n_rows) return;
    df_taps[uint64_t(r) * 10240 + uint64_t(tap_slot) * 2048 + d] = x_in[uint64_t(row0 + r) * 2048 + d];
}

// Helper to copy single-token buf_x_h [2048] half into df_taps[0, tap_slot, 2048] float during M=1
kernel void tap_copy_m1_h(
    device const half*  x_h      [[buffer(0)]],
    device float*       df_taps  [[buffer(1)]],
    constant uint&      tap_slot [[buffer(2)]],
    uint d                       [[thread_position_in_grid]])
{
    if (d >= 2048) return;
    df_taps[uint64_t(tap_slot) * 2048 + d] = float(x_h[d]);
}

// 4. Zero-Copy PLE Verify + Commit (NEVER mutates ple_conv_state during verify!)
kernel void ple_gate_conv_add_verify(
    device float*        hc_state    [[buffer(0)]], // [M, 8192]
    device const float*  keys_raw    [[buffer(1)]], // [M, 8192]
    device const float*  values      [[buffer(2)]], // [M, 2048]
    device const ushort* norm_key_w  [[buffer(3)]],
    device const ushort* norm_qry_w  [[buffer(4)]],
    device const ushort* norm_cnv_w  [[buffer(5)]],
    device const ushort* conv_w      [[buffer(6)]],
    device const float*  conv_state  [[buffer(7)]], // [9, 8192] READ-ONLY
    device float*        conv_work   [[buffer(8)]], // [9, 8192] scratch copy
    device float*        ver_nv      [[buffer(9)]], // [M, 8192] saved nv for commit
    constant uint&       D           [[buffer(10)]],
    constant uint&       M           [[buffer(11)]],
    constant float&      eps         [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]], // 0..3
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint s_off = tg_id * D;
    uint full_D = 4 * D;
    threadgroup float sg_k[8], sg_q[8], sg_g[8], sg_c[8];

    for (uint st = 0; st < 9; ++st) {
        for (uint i = tid; i < D; i += 256) {
            conv_work[st * full_D + s_off + i] = conv_state[st * full_D + s_off + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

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
            ver_nv[hbase + idx] = nv;

            float t0 = conv_work[0 * full_D + idx];
            float t1 = conv_work[3 * full_D + idx];
            float t2 = conv_work[6 * full_D + idx];
            for (uint st = 0; st < 8; ++st) conv_work[st * full_D + idx] = conv_work[(st + 1) * full_D + idx];
            conv_work[8 * full_D + idx] = nv;

            float conv_out = fast_silu(t0 * bf16_to_f32(conv_w[idx * 4 + 0]) +
                                       t1 * bf16_to_f32(conv_w[idx * 4 + 1]) +
                                       t2 * bf16_to_f32(conv_w[idx * 4 + 2]) +
                                       nv * bf16_to_f32(conv_w[idx * 4 + 3]));
            hc_state[hbase + idx] += gv + conv_out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ple_commit_conv_state(
    device float*       conv_state [[buffer(0)]], // [9, 8192]
    device const float* ver_nv     [[buffer(1)]], // [M, 8192]
    constant uint&      n_accept   [[buffer(2)]], // 1..8
    uint c                         [[thread_position_in_grid]]) // 0..8191
{
    if (c >= 8192) return;
    float s[9];
    for (uint i = 0; i < 9; ++i) s[i] = conv_state[i * 8192 + c];
    for (uint m = 0; m < n_accept; ++m) {
        for (uint i = 0; i < 8; ++i) s[i] = s[i + 1];
        s[8] = ver_nv[uint64_t(m) * 8192 + c];
    }
    for (uint i = 0; i < 9; ++i) conv_state[i * 8192 + c] = s[i];
}

// 5-FUSED. Single-Kernel Gated DeltaNet Verify (fuses conv1d_verify + prep_ab_verify + verify_scan!)
//          Cuts 90 GPU dispatches/round -> 30 GPU dispatches/round across 30 DeltaNet layers and
//          eliminates device-RAM readback of ver_conv[M, 8192] & a/b on the hot scan path!
//          Grid: 128 TGs x 128 threads (4 TGs/V-head = 100% 48-core M1 Ultra saturation)
kernel void deltanet_verify_fused(
    device const float*  qkv_in     [[buffer(0)]],  // [M, 8192]
    device const float*  a_in       [[buffer(1)]],  // [M, 32]
    device const float*  b_in       [[buffer(2)]],  // [M, 32]
    device const float*  conv_state [[buffer(3)]],  // [3, 8192] READ-ONLY
    device const ushort* conv_w     [[buffer(4)]],  // [8192, 4] BF16
    device const ushort* A_log      [[buffer(5)]],  // [32] BF16
    device const ushort* dt_bias    [[buffer(6)]],  // [32] BF16
    device const float*  state      [[buffer(7)]],  // [32, 128, 128] READ-ONLY
    device float*        y_raw      [[buffer(8)]],  // [M, 4096]
    device float*        ver_qkv    [[buffer(9)]],  // [M, 8192] saved for conv commit
    device float*        ver_conv   [[buffer(10)]], // [M, 8192] saved for rec commit
    device float*        ver_ab     [[buffer(11)]], // [M, 64] saved for rec commit
    constant uint&       M          [[buffer(12)]],
    uint tg_id                      [[threadgroup_position_in_grid]], // 0..127
    uint tid                        [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint hv = tg_id >> 2;
    uint blk = tg_id & 3u;
    uint hk = hv >> 1;
    uint dv_start = blk * 32 + sg_id * 8;
    bool write_qk = (blk == 0 && (hv & 1u) == 0);

    // 1. Pre-load recurrent state rows into registers immediately (overlaps DRAM read with conv1d/gates!)
    device const float* st_head = state + uint64_t(hv) * (128 * 128);
    float4 st[8];
    for (uint r = 0; r < 8; ++r) {
        st[r] = *(device const float4*)(st_head + (dv_start + r) * 128 + lid * 4);
    }

    // 2. Load conv1d weights & states for Q (tid), K (tid), and this block's 32 V channels (tid < 32)
    uint qc = hk * 128 + tid;
    uint kc = 2048 + hk * 128 + tid;
    float qw0 = bf16_to_f32(conv_w[qc * 4 + 0]), qw1 = bf16_to_f32(conv_w[qc * 4 + 1]);
    float qw2 = bf16_to_f32(conv_w[qc * 4 + 2]), qw3 = bf16_to_f32(conv_w[qc * 4 + 3]);
    float qs0 = conv_state[0 * 8192 + qc], qs1 = conv_state[1 * 8192 + qc], qs2 = conv_state[2 * 8192 + qc];

    float kw0 = bf16_to_f32(conv_w[kc * 4 + 0]), kw1 = bf16_to_f32(conv_w[kc * 4 + 1]);
    float kw2 = bf16_to_f32(conv_w[kc * 4 + 2]), kw3 = bf16_to_f32(conv_w[kc * 4 + 3]);
    float ks0 = conv_state[0 * 8192 + kc], ks1 = conv_state[1 * 8192 + kc], ks2 = conv_state[2 * 8192 + kc];

    threadgroup float s_v[8][32];
    threadgroup float s_g[8], s_beta[8];

    if (tid < 32) {
        uint vc = 4096 + hv * 128 + blk * 32 + tid;
        float vw0 = bf16_to_f32(conv_w[vc * 4 + 0]), vw1 = bf16_to_f32(conv_w[vc * 4 + 1]);
        float vw2 = bf16_to_f32(conv_w[vc * 4 + 2]), vw3 = bf16_to_f32(conv_w[vc * 4 + 3]);
        float vs0 = conv_state[0 * 8192 + vc], vs1 = conv_state[1 * 8192 + vc], vs2 = conv_state[2 * 8192 + vc];
        for (uint m = 0; m < M; ++m) {
            float vx = qkv_in[uint64_t(m) * 8192 + vc];
            float vcv = fast_silu(vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vx * vw3);
            s_v[m][tid] = vcv;
            ver_qkv[uint64_t(m) * 8192 + vc] = vx;
            ver_conv[uint64_t(m) * 8192 + vc] = vcv;
            vs0 = vs1; vs1 = vs2; vs2 = vx;
        }
    }
    if (tid < M) {
        float av = a_in[tid * 32 + hv] + bf16_to_f32(dt_bias[hv]);
        float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
        float dec = exp(-exp(bf16_to_f32(A_log[hv])) * sp);
        float bet = fast_sigmoid(b_in[tid * 32 + hv]);
        s_g[tid] = dec;
        s_beta[tid] = bet;
        if (blk == 0) {
            ver_ab[tid * 64 + hv] = dec;
            ver_ab[tid * 64 + 32 + hv] = bet;
        }
    }

    threadgroup float s_q[128], s_k[128], sg_tmp[4], sg_tmp2[4];
    for (uint m = 0; m < M; ++m) {
        uint64_t row_off = uint64_t(m) * 8192;
        float qx = qkv_in[row_off + qc];
        float qv = fast_silu(qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qx * qw3);
        qs0 = qs1; qs1 = qs2; qs2 = qx;

        float kx = qkv_in[row_off + kc];
        float kv = fast_silu(ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kx * kw3);
        ks0 = ks1; ks1 = ks2; ks2 = kx;

        if (write_qk) {
            ver_qkv[row_off + qc] = qx;
            ver_conv[row_off + qc] = qv;
            ver_qkv[row_off + kc] = kx;
            ver_conv[row_off + kc] = kv;
        }

        float q2 = simd_sum(qv * qv);
        float k2 = simd_sum(kv * kv);
        if (lid == 0) { sg_tmp[sg_id] = q2; sg_tmp2[sg_id] = k2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tq = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
            float tk = simd_sum((lid < 4) ? sg_tmp2[lid] : 0.0f);
            if (lid == 0) {
                sg_tmp[0] = rsqrt(tq + 1e-6f) * rsqrt(128.0f);
                sg_tmp[1] = rsqrt(tk + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_q[tid] = qv * sg_tmp[0];
        s_k[tid] = kv * sg_tmp[1];
        float g = s_g[m];
        float beta = s_beta[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 k4 = *(threadgroup const float4*)(s_k + lid * 4);
        float4 q4 = *(threadgroup const float4*)(s_q + lid * 4);
        uint v_local_base = sg_id * 8;

        for (uint r = 0; r < 8; ++r) {
            uint dv = dv_start + r;
            st[r] = st[r] * g;
            float kv_mem = simd_sum(dot(st[r], k4));
            float delta = (s_v[m][v_local_base + r] - kv_mem) * beta;
            st[r] = fma(k4, delta, st[r]);
            float o = simd_sum(dot(st[r], q4));
            if (lid == 0) y_raw[uint64_t(m) * 4096 + hv * 128 + dv] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 5. Zero-Copy Gated DeltaNet Verify + Commit (EXACT match to deltanet_rec_state_128tg!)
kernel void deltanet_conv1d_verify(
    device const float*  qkv_in     [[buffer(0)]], // [M, 8192]
    device const float*  conv_state [[buffer(1)]], // [3, 8192] READ-ONLY
    device const ushort* conv_w     [[buffer(2)]], // [8192, 4]
    device float*        ver_qkv    [[buffer(3)]], // [M, 8192] saved for conv commit
    device float*        ver_conv   [[buffer(4)]], // [M, 8192] used by scan + saved for rec commit
    constant uint&       M          [[buffer(5)]],
    uint c                          [[thread_position_in_grid]]) // 0..8191
{
    if (c >= 8192) return;
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    float s0 = conv_state[0 * 8192 + c];
    float s1 = conv_state[1 * 8192 + c];
    float s2 = conv_state[2 * 8192 + c];

    for (uint m = 0; m < M; ++m) {
        float x = qkv_in[uint64_t(m) * 8192 + c];
        ver_qkv[uint64_t(m) * 8192 + c] = x;
        ver_conv[uint64_t(m) * 8192 + c] = fast_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        s0 = s1; s1 = s2; s2 = x;
    }
}

kernel void deltanet_prep_ab_verify(
    device float*        a_io    [[buffer(0)]], // [M, 32] -> exp(-exp(A_log)*softplus(a+dt_bias))
    device float*        b_io    [[buffer(1)]], // [M, 32] -> sigmoid(b)
    device const ushort* A_log   [[buffer(2)]], // [32] BF16!
    device const ushort* dt_bias [[buffer(3)]], // [32] BF16!
    device float*        ver_ab  [[buffer(4)]], // [M, 64]: [0..31]=decay, [32..63]=beta
    uint2 gid                    [[thread_position_in_grid]]) // (32, M)
{
    uint h = gid.x, m = gid.y;
    if (h >= 32) return;
    float av = a_io[m * 32 + h] + bf16_to_f32(dt_bias[h]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float decay = exp(-exp(bf16_to_f32(A_log[h])) * sp);
    float beta = fast_sigmoid(b_io[m * 32 + h]);
    a_io[m * 32 + h] = decay;
    b_io[m * 32 + h] = beta;
    ver_ab[m * 64 + h] = decay;
    ver_ab[m * 64 + 32 + h] = beta;
}

// Grid: 128 TGs x 128 threads (4 TGs per V-head, 4 SGs/TG, 8 V-rows/SG = 32 V-rows/TG!)
// Reads state[hv, dv, dk] READ-ONLY into float4 st[8] registers, runs M<=8 steps, NEVER mutates state!
kernel void deltanet_verify_scan(
    device const float* conv_out [[buffer(0)]], // [M, 8192]
    device const float* decay_in [[buffer(1)]], // [M, 32]
    device const float* beta_in  [[buffer(2)]], // [M, 32]
    device const float* state    [[buffer(3)]], // [32, 128, 128] READ-ONLY!
    device float*       y_raw    [[buffer(4)]], // [M, 4096]
    constant uint&      M        [[buffer(5)]],
    uint tg_id                   [[threadgroup_position_in_grid]], // 0..127
    uint tid                     [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint hv = tg_id >> 2;
    uint blk = tg_id & 3u;
    uint hk = hv >> 1;
    uint dv_start = blk * 32 + sg_id * 8;

    device const float* st_head = state + uint64_t(hv) * (128 * 128);
    float4 st[8];
    for (uint r = 0; r < 8; ++r) {
        st[r] = *(device const float4*)(st_head + (dv_start + r) * 128 + lid * 4);
    }

    threadgroup float s_q[128], s_k[128], sg_tmp[4], sg_tmp2[4];
    for (uint m = 0; m < M; ++m) {
        device const float* cm = conv_out + uint64_t(m) * 8192;
        float qv = cm[hk * 128 + tid];
        float kv = cm[2048 + hk * 128 + tid];
        float q2 = simd_sum(qv * qv);
        float k2 = simd_sum(kv * kv);
        if (lid == 0) { sg_tmp[sg_id] = q2; sg_tmp2[sg_id] = k2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tq = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
            float tk = simd_sum((lid < 4) ? sg_tmp2[lid] : 0.0f);
            if (lid == 0) {
                sg_tmp[0] = rsqrt(tq + 1e-6f) * rsqrt(128.0f);
                sg_tmp[1] = rsqrt(tk + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_q[tid] = qv * sg_tmp[0];
        s_k[tid] = kv * sg_tmp[1];
        float g = decay_in[m * 32 + hv];
        float beta = beta_in[m * 32 + hv];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 k4 = *(threadgroup const float4*)(s_k + lid * 4);
        float4 q4 = *(threadgroup const float4*)(s_q + lid * 4);
        device const float* v_head = cm + 4096 + hv * 128;

        for (uint r = 0; r < 8; ++r) {
            uint dv = dv_start + r;
            st[r] = st[r] * g;
            float kv_mem = simd_sum(dot(st[r], k4));
            float delta = (v_head[dv] - kv_mem) * beta;
            st[r] = fma(k4, delta, st[r]);
            float o = simd_sum(dot(st[r], q4));
            if (lid == 0) y_raw[uint64_t(m) * 4096 + hv * 128 + dv] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid: (32, M, 1) x 32t -> writes half y_out_h[M, 4096]
kernel void deltanet_rec_norm_smallm(
    device const float*  y_raw   [[buffer(0)]], // [M, 4096]
    device const float*  z_in    [[buffer(1)]], // [M, 4096]
    device const ushort* norm_w  [[buffer(2)]], // [128]
    device half*         y_out_h [[buffer(3)]], // [M, 4096] half
    constant float&      eps     [[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (32, M)
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint hv = tg_id.x, m = tg_id.y;
    uint64_t idx = uint64_t(m) * 4096 + hv * 128 + lid * 4;
    float4 yv = *(device const float4*)(y_raw + idx);
    float inv = rsqrt(simd_sum(dot(yv, yv)) / 128.0f + eps);
    ushort4 nw = *(device const ushort4*)(norm_w + lid * 4);
    float4 zv = *(device const float4*)(z_in + idx);
    float4 ny = yv * inv * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w));
    *(device half4*)(y_out_h + idx) = half4(ny * float4(fast_sigmoid(zv.x), fast_sigmoid(zv.y), fast_sigmoid(zv.z), fast_sigmoid(zv.w)));
}

// Commit exact n_accept (1..8) tokens into dn_conv_state[i] and dn_rec_state[i]!
kernel void deltanet_commit_conv(
    device float*       conv_state [[buffer(0)]], // [3, 8192]
    device const float* ver_qkv    [[buffer(1)]], // [M, 8192]
    constant uint&      n_accept   [[buffer(2)]], // 1..8
    uint c                         [[thread_position_in_grid]]) // 0..8191
{
    if (c >= 8192) return;
    float s0 = conv_state[0 * 8192 + c];
    float s1 = conv_state[1 * 8192 + c];
    float s2 = conv_state[2 * 8192 + c];
    for (uint m = 0; m < n_accept; ++m) {
        float x = ver_qkv[uint64_t(m) * 8192 + c];
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * 8192 + c] = s0;
    conv_state[1 * 8192 + c] = s1;
    conv_state[2 * 8192 + c] = s2;
}

kernel void deltanet_commit_rec(
    device const float* ver_conv [[buffer(0)]], // [M, 8192]
    device const float* ver_ab   [[buffer(1)]], // [M, 64]
    device float*       state    [[buffer(2)]], // [32, 128, 128]
    constant uint&      n_accept [[buffer(3)]], // 1..8
    uint tg_id                   [[threadgroup_position_in_grid]], // 0..127
    uint tid                     [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint hv = tg_id >> 2;
    uint blk = tg_id & 3u;
    uint hk = hv >> 1;
    uint dv_start = blk * 32 + sg_id * 8;

    device float* st_head = state + uint64_t(hv) * (128 * 128);
    float4 st[8];
    for (uint r = 0; r < 8; ++r) {
        st[r] = *(device const float4*)(st_head + (dv_start + r) * 128 + lid * 4);
    }

    threadgroup float s_k[128], sg_tmp[4];
    for (uint m = 0; m < n_accept; ++m) {
        device const float* cm = ver_conv + uint64_t(m) * 8192;
        float kv = cm[2048 + hk * 128 + tid];
        float k2 = simd_sum(kv * kv);
        if (lid == 0) sg_tmp[sg_id] = k2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tk = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
            if (lid == 0) sg_tmp[0] = rsqrt(tk + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_k[tid] = kv * sg_tmp[0];
        float g    = ver_ab[m * 64 + hv];
        float beta = ver_ab[m * 64 + 32 + hv];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 k4 = *(threadgroup const float4*)(s_k + lid * 4);
        device const float* v_head = cm + 4096 + hv * 128;

        for (uint r = 0; r < 8; ++r) {
            uint dv = dv_start + r;
            st[r] = st[r] * g;
            float kv_mem = simd_sum(dot(st[r], k4));
            float delta = (v_head[dv] - kv_mem) * beta;
            st[r] = fma(k4, delta, st[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0; r < 8; ++r) {
        *(device float4*)(st_head + (dv_start + r) * 128 + lid * 4) = st[r];
    }
}

// 6. Peak-BW Grouped MoE Verify for M = 1..8!
//    a) Zero-Spill Unrolled 1-SG-per-Row Router + Shared Expert Gate: Grid 257 TGs x 32t! (5.4 TGs/core!)
kernel void moe_router_smallm(
    device const half*   x_h        [[buffer(0)]], // [M, 2048] half
    device const ushort* gate_w     [[buffer(1)]], // BF16 [256, 2048]
    device const uint*   sh_W       [[buffer(2)]], // Q8 [1, 512]
    device const ushort* sh_S       [[buffer(3)]], // BF16 [1, 32]
    device const ushort* sh_B       [[buffer(4)]], // BF16 [1, 32]
    device float*        logits_out [[buffer(5)]], // [M, 256]
    device float*        shared_w   [[buffer(6)]], // [M]
    constant uint&       M          [[buffer(7)]],
    uint row                        [[threadgroup_position_in_grid]], // 0..255 router, 256 shared
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    if (row == 256) {
        uint g_sub = lid >> 2, w_sub = lid & 3;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        uint m1 = min(1u, M - 1), m2 = min(2u, M - 1), m3 = min(3u, M - 1);
        uint m4 = min(4u, M - 1), m5 = min(5u, M - 1), m6 = min(6u, M - 1), m7 = min(7u, M - 1);
        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16;
            uint4 p = *(device const uint4*)(sh_W + (kb >> 2));
            float sc = bf16_to_f32(sh_S[g]), bi = bf16_to_f32(sh_B[g]);
            #define DM_SH(idx, ac) { \
                device const half4* xp = (device const half4*)(x_h + uint64_t(idx) * 2048 + kb); \
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                half4 d = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)), fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w))))); \
                half4 xs = (x0 + x1) + (x2 + x3); \
                ac = fma(sc, float(d.x + d.y) + float(d.z + d.w), fma(bi, float(xs.x + xs.y) + float(xs.z + xs.w), ac)); \
            }
            DM_SH(0, a0); DM_SH(m1, a1); DM_SH(m2, a2); DM_SH(m3, a3);
            DM_SH(m4, a4); DM_SH(m5, a5); DM_SH(m6, a6); DM_SH(m7, a7);
            #undef DM_SH
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
        if (lid == 0) {
            shared_w[0] = fast_sigmoid(a0);
            if (M > 1) shared_w[1] = fast_sigmoid(a1); if (M > 2) shared_w[2] = fast_sigmoid(a2);
            if (M > 3) shared_w[3] = fast_sigmoid(a3); if (M > 4) shared_w[4] = fast_sigmoid(a4);
            if (M > 5) shared_w[5] = fast_sigmoid(a5); if (M > 6) shared_w[6] = fast_sigmoid(a6);
            if (M > 7) shared_w[7] = fast_sigmoid(a7);
        }
        return;
    }

    device const ushort* wr = gate_w + uint64_t(row) * 2048;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    uint m1 = min(1u, M - 1), m2 = min(2u, M - 1), m3 = min(3u, M - 1);
    uint m4 = min(4u, M - 1), m5 = min(5u, M - 1), m6 = min(6u, M - 1), m7 = min(7u, M - 1);

    for (uint k = lid * 8; k < 2048; k += 256) {
        device const ushort4* wp = (device const ushort4*)(wr + k);
        ushort4 u0 = wp[0], u1 = wp[1];
        float4 wf0 = float4(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w));
        float4 wf1 = float4(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w));
        #define DM_R(idx, ac) { \
            device const half4* xp = (device const half4*)(x_h + uint64_t(idx) * 2048 + k); \
            ac += dot(float4(xp[0]), wf0) + dot(float4(xp[1]), wf1); \
        }
        DM_R(0, a0); DM_R(m1, a1); DM_R(m2, a2); DM_R(m3, a3);
        DM_R(m4, a4); DM_R(m5, a5); DM_R(m6, a6); DM_R(m7, a7);
        #undef DM_R
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lid == 0) {
        logits_out[0 * 256 + row] = a0;
        if (M > 1) logits_out[1 * 256 + row] = a1; if (M > 2) logits_out[2 * 256 + row] = a2;
        if (M > 3) logits_out[3 * 256 + row] = a3; if (M > 4) logits_out[4 * 256 + row] = a4;
        if (M > 5) logits_out[5 * 256 + row] = a5; if (M > 6) logits_out[6 * 256 + row] = a6;
        if (M > 7) logits_out[7 * 256 + row] = a7;
    }
}

//    b) Group up to M*8 <= 64 assignments into unique experts (1 TG x 256 threads)
//       Splits into tiles[0..63] (cnt==1 -> 496 GB/s lean kernel), tiles[64..127] (cnt>=2 -> pass2 kernel),
//       and tiles[128..191] (ALL unique experts -> 567 GB/s 4-row/SG down kernel)!
kernel void moe_group_unique_smallm(
    device const uint*   top_idx   [[buffer(0)]], // [M, 8]
    device UniqueExp8*   tiles     [[buffer(1)]], // [192]: [0..63]=c1, [64..127]=cm, [128..191]=all
    device uint*         ind_gu_c1 [[buffer(2)]], // IndirectArgs {64, n_c1, 1}
    device uint*         ind_gu_cm [[buffer(3)]], // IndirectArgs {64, n_cm, 1}
    device uint*         ind_dn    [[buffer(4)]], // IndirectArgs {128, n_all, 1}
    constant uint&       M         [[buffer(5)]],
    uint tid                       [[thread_position_in_threadgroup]]) // 0..255
{
    threadgroup atomic_uint n_c1, n_cm, n_all;
    if (tid == 0) {
        atomic_store_explicit(&n_c1,  0u, memory_order_relaxed);
        atomic_store_explicit(&n_cm,  0u, memory_order_relaxed);
        atomic_store_explicit(&n_all, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = 0;
    uint toks[8], slots[8];
    uint total = M * 8;
    for (uint p = 0; p < total; ++p) {
        if (top_idx[p] == tid) {
            toks[cnt] = p >> 3;
            slots[cnt] = p & 7u;
            cnt++;
        }
    }
    if (cnt > 0) {
        uint ia = atomic_fetch_add_explicit(&n_all, 1u, memory_order_relaxed);
        tiles[128 + ia].eid = tid;
        tiles[128 + ia].cnt = cnt;
        for (uint k = 0; k < cnt; ++k) {
            tiles[128 + ia].tok[k] = toks[k];
            tiles[128 + ia].slot[k] = slots[k];
        }
        if (cnt == 1) {
            uint i1 = atomic_fetch_add_explicit(&n_c1, 1u, memory_order_relaxed);
            tiles[i1].eid = tid;
            tiles[i1].cnt = 1u;
            tiles[i1].tok[0] = toks[0];
            tiles[i1].slot[0] = slots[0];
        } else {
            uint im = atomic_fetch_add_explicit(&n_cm, 1u, memory_order_relaxed);
            tiles[64 + im].eid = tid;
            tiles[64 + im].cnt = cnt;
            for (uint k = 0; k < cnt; ++k) {
                tiles[64 + im].tok[k] = toks[k];
                tiles[64 + im].slot[k] = slots[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint c1 = atomic_load_explicit(&n_c1,  memory_order_relaxed);
        uint cm = atomic_load_explicit(&n_cm,  memory_order_relaxed);
        uint na = atomic_load_explicit(&n_all, memory_order_relaxed);
        ind_gu_c1[0] = 64u;  ind_gu_c1[1] = c1; ind_gu_c1[2] = 1u;
        ind_gu_cm[0] = 64u;  ind_gu_cm[1] = cm; ind_gu_cm[2] = 1u;
        ind_dn[0]    = 128u; ind_dn[1]    = na; ind_dn[2]    = 1u;
    }
}

//    c) Shared expert Gate + Up + SwiGLU for M<=8 via Zero-Spill Unrolled 4-SG!
//       Grid: 128 TGs x 128t (4 rows/TG = 512 rows, 1 row/SG, ZERO smem, ZERO barriers!)
kernel void moe_shared_smallm_gu_q8(
    device const half*   x_h     [[buffer(0)]], // [M, 2048]
    device const uint*   Wsg     [[buffer(1)]], // [512, 512]
    device const ushort* Ssg     [[buffer(2)]], // [512, 32]
    device const ushort* Bsg     [[buffer(3)]],
    device const uint*   Wsu     [[buffer(4)]],
    device const ushort* Ssu     [[buffer(5)]],
    device const ushort* Bsu     [[buffer(6)]],
    device half*         moe_act [[buffer(7)]], // [M, 9, 512]
    constant uint&       M       [[buffer(8)]],
    uint tg_id                   [[threadgroup_position_in_grid]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4 + sg_id;
    uint g_sub = lid >> 2, w_sub = lid & 3;
    device const uint*   pWg = Wsg + uint64_t(row) * 512;
    device const ushort* pSg = Ssg + uint64_t(row) * 32, *pBg = Bsg + uint64_t(row) * 32;
    device const uint*   pWu = Wsu + uint64_t(row) * 512;
    device const ushort* pSu = Ssu + uint64_t(row) * 32, *pBu = Bsu + uint64_t(row) * 32;

    // Process 4 tokens per pass -> max 2 passes for M<=8, ZERO register spilling!
    for (uint base = 0; base < M; base += 4) {
        uint rem = min(4u, M - base);
        float g0 = 0, u0 = 0, g1 = 0, u1 = 0, g2 = 0, u2 = 0, g3 = 0, u3 = 0;
        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16, wc = kb >> 2;
            uint4 pg = *(device const uint4*)(pWg + wc);
            uint4 pu = *(device const uint4*)(pWu + wc);
            float sg = bf16_to_f32(pSg[g]), bg = bf16_to_f32(pBg[g]);
            float su = bf16_to_f32(pSu[g]), bu = bf16_to_f32(pBu[g]);
            #define DO_SH(mm, ag, au) { \
                device const half4* xp = (device const half4*)(x_h + uint64_t(mm) * 2048 + kb); \
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                half4 xs = (x0 + x1) + (x2 + x3); float sx = float(xs.x + xs.y) + float(xs.z + xs.w); \
                half4 mg = fma(x0, half4(as_type<uchar4>(pg.x)), fma(x1, half4(as_type<uchar4>(pg.y)), fma(x2, half4(as_type<uchar4>(pg.z)), x3 * half4(as_type<uchar4>(pg.w))))); \
                ag = fma(sg, float(mg.x + mg.y) + float(mg.z + mg.w), fma(bg, sx, ag)); \
                half4 mu = fma(x0, half4(as_type<uchar4>(pu.x)), fma(x1, half4(as_type<uchar4>(pu.y)), fma(x2, half4(as_type<uchar4>(pu.z)), x3 * half4(as_type<uchar4>(pu.w))))); \
                au = fma(su, float(mu.x + mu.y) + float(mu.z + mu.w), fma(bu, sx, au)); \
            }
            DO_SH(base, g0, u0);
            if (rem > 1) { DO_SH(base + 1, g1, u1); }
            if (rem > 2) { DO_SH(base + 2, g2, u2); }
            if (rem > 3) { DO_SH(base + 3, g3, u3); }
            #undef DO_SH
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        if (lid == 0) moe_act[uint64_t(base) * (9 * 512) + 8 * 512 + row] = half(fast_silu(g0) * u0);
        if (rem > 1) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lid == 0) moe_act[uint64_t(base + 1) * (9 * 512) + 8 * 512 + row] = half(fast_silu(g1) * u1); }
        if (rem > 2) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lid == 0) moe_act[uint64_t(base + 2) * (9 * 512) + 8 * 512 + row] = half(fast_silu(g2) * u2); }
        if (rem > 3) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lid == 0) moe_act[uint64_t(base + 3) * (9 * 512) + 8 * 512 + row] = half(fast_silu(g3) * u3); }
    }
}

//    d1) Ultra-lean cnt==1 Gate + Up + SwiGLU: Indirect Grid (64, n_c1, 1) x 128t (4 SGs, 2 rows/SG -> ~496 GB/s!)
kernel void moe_verify_gu_c1_q8(
    device const half*       x_h     [[buffer(0)]], // [M, 2048]
    device const UniqueExp8* tiles   [[buffer(1)]], // tiles[0..n_c1-1]
    device const uint*       Wg      [[buffer(2)]],
    device const ushort*     Sg      [[buffer(3)]],
    device const ushort*     Bg      [[buffer(4)]],
    device const uint*       Wu      [[buffer(5)]],
    device const ushort*     Su      [[buffer(6)]],
    device const ushort*     Bu      [[buffer(7)]],
    device half*             moe_act [[buffer(8)]], // [M, 9, 512]
    uint2 tg_id                      [[threadgroup_position_in_grid]], // (64, n_c1)
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 2;
    device const UniqueExp8* tp = tiles + tg_id.y;
    uint eid = tp->eid, t0 = tp->tok[0], sl0 = tp->slot[0];
    uint g_sub = lid >> 2, w_sub = lid & 3;
    uint64_t ew = uint64_t(eid) * (512 * 512) + uint64_t(row0) * 512;
    uint64_t es = uint64_t(eid) * (512 * 32)  + uint64_t(row0) * 32;
    device const half* xr = x_h + uint64_t(t0) * 2048;

    float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16, wc = kb >> 2;
        device const half4* xp = (device const half4*)(xr + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        uint4 pg0 = *(device const uint4*)(Wg + ew + wc);
        half4 mg0 = fma(x0, half4(as_type<uchar4>(pg0.x)), fma(x1, half4(as_type<uchar4>(pg0.y)), fma(x2, half4(as_type<uchar4>(pg0.z)), x3 * half4(as_type<uchar4>(pg0.w)))));
        g0 = fma(bf16_to_f32(Sg[es + g]), float(mg0.x+mg0.y)+float(mg0.z+mg0.w), fma(bf16_to_f32(Bg[es + g]), sx, g0));

        uint4 pu0 = *(device const uint4*)(Wu + ew + wc);
        half4 mu0 = fma(x0, half4(as_type<uchar4>(pu0.x)), fma(x1, half4(as_type<uchar4>(pu0.y)), fma(x2, half4(as_type<uchar4>(pu0.z)), x3 * half4(as_type<uchar4>(pu0.w)))));
        u0 = fma(bf16_to_f32(Su[es + g]), float(mu0.x+mu0.y)+float(mu0.z+mu0.w), fma(bf16_to_f32(Bu[es + g]), sx, u0));

        uint4 pg1 = *(device const uint4*)(Wg + ew + 512 + wc);
        half4 mg1 = fma(x0, half4(as_type<uchar4>(pg1.x)), fma(x1, half4(as_type<uchar4>(pg1.y)), fma(x2, half4(as_type<uchar4>(pg1.z)), x3 * half4(as_type<uchar4>(pg1.w)))));
        g1 = fma(bf16_to_f32(Sg[es + 32 + g]), float(mg1.x+mg1.y)+float(mg1.z+mg1.w), fma(bf16_to_f32(Bg[es + 32 + g]), sx, g1));

        uint4 pu1 = *(device const uint4*)(Wu + ew + 512 + wc);
        half4 mu1 = fma(x0, half4(as_type<uchar4>(pu1.x)), fma(x1, half4(as_type<uchar4>(pu1.y)), fma(x2, half4(as_type<uchar4>(pu1.z)), x3 * half4(as_type<uchar4>(pu1.w)))));
        u1 = fma(bf16_to_f32(Su[es + 32 + g]), float(mu1.x+mu1.y)+float(mu1.z+mu1.w), fma(bf16_to_f32(Bu[es + 32 + g]), sx, u1));
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lid == 0) {
        uint64_t ob = uint64_t(t0) * (9 * 512) + uint64_t(sl0) * 512 + row0;
        moe_act[ob]     = half(fast_silu(g0) * u0);
        moe_act[ob + 1] = half(fast_silu(g1) * u1);
    }
}

//    d2) Lean multi-token (cnt>=2) Gate + Up + SwiGLU: Indirect Grid (64, n_cm, 1) x 128t (4 SGs, 2 rows/SG, pass-of-2!)
kernel void moe_verify_gu_q8(
    device const half*       x_h     [[buffer(0)]], // [M, 2048]
    device const UniqueExp8* tiles   [[buffer(1)]], // tiles[64..64+n_cm-1]
    device const uint*       Wg      [[buffer(2)]],
    device const ushort*     Sg      [[buffer(3)]],
    device const ushort*     Bg      [[buffer(4)]],
    device const uint*       Wu      [[buffer(5)]],
    device const ushort*     Su      [[buffer(6)]],
    device const ushort*     Bu      [[buffer(7)]],
    device half*             moe_act [[buffer(8)]], // [M, 9, 512]
    uint2 tg_id                      [[threadgroup_position_in_grid]], // (64, n_cm)
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 2;
    device const UniqueExp8* tp = tiles + 64 + tg_id.y;
    uint eid = tp->eid, cnt = tp->cnt;
    uint g_sub = lid >> 2, w_sub = lid & 3;
    uint64_t ew = uint64_t(eid) * (512 * 512) + uint64_t(row0) * 512;
    uint64_t es = uint64_t(eid) * (512 * 32)  + uint64_t(row0) * 32;

    for (uint base = 0; base < cnt; base += 2) {
        uint t0 = tp->tok[base];
        bool has1 = (base + 1 < cnt);
        uint t1 = has1 ? tp->tok[base + 1] : t0;
        float g00 = 0, u00 = 0, g10 = 0, u10 = 0;
        float g01 = 0, u01 = 0, g11 = 0, u11 = 0;
        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16, wc = kb >> 2;
            uint4 pg0 = *(device const uint4*)(Wg + ew + wc);
            uint4 pu0 = *(device const uint4*)(Wu + ew + wc);
            uint4 pg1 = *(device const uint4*)(Wg + ew + 512 + wc);
            uint4 pu1 = *(device const uint4*)(Wu + ew + 512 + wc);
            float sg0 = bf16_to_f32(Sg[es + g]),      bg0 = bf16_to_f32(Bg[es + g]);
            float su0 = bf16_to_f32(Su[es + g]),      bu0 = bf16_to_f32(Bu[es + g]);
            float sg1 = bf16_to_f32(Sg[es + 32 + g]), bg1 = bf16_to_f32(Bg[es + 32 + g]);
            float su1 = bf16_to_f32(Su[es + 32 + g]), bu1 = bf16_to_f32(Bu[es + 32 + g]);

            #define DO2_GU(tx, ag0, au0, ag1, au1) { \
                device const half4* xp = (device const half4*)(x_h + uint64_t(tx) * 2048 + kb); \
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                half4 xs = (x0 + x1) + (x2 + x3); float sx = float(xs.x + xs.y) + float(xs.z + xs.w); \
                half4 m; \
                m = fma(x0, half4(as_type<uchar4>(pg0.x)), fma(x1, half4(as_type<uchar4>(pg0.y)), fma(x2, half4(as_type<uchar4>(pg0.z)), x3 * half4(as_type<uchar4>(pg0.w))))); \
                ag0 = fma(sg0, float(m.x + m.y) + float(m.z + m.w), fma(bg0, sx, ag0)); \
                m = fma(x0, half4(as_type<uchar4>(pu0.x)), fma(x1, half4(as_type<uchar4>(pu0.y)), fma(x2, half4(as_type<uchar4>(pu0.z)), x3 * half4(as_type<uchar4>(pu0.w))))); \
                au0 = fma(su0, float(m.x + m.y) + float(m.z + m.w), fma(bu0, sx, au0)); \
                m = fma(x0, half4(as_type<uchar4>(pg1.x)), fma(x1, half4(as_type<uchar4>(pg1.y)), fma(x2, half4(as_type<uchar4>(pg1.z)), x3 * half4(as_type<uchar4>(pg1.w))))); \
                ag1 = fma(sg1, float(m.x + m.y) + float(m.z + m.w), fma(bg1, sx, ag1)); \
                m = fma(x0, half4(as_type<uchar4>(pu1.x)), fma(x1, half4(as_type<uchar4>(pu1.y)), fma(x2, half4(as_type<uchar4>(pu1.z)), x3 * half4(as_type<uchar4>(pu1.w))))); \
                au1 = fma(su1, float(m.x + m.y) + float(m.z + m.w), fma(bu1, sx, au1)); \
            }
            DO2_GU(t0, g00, u00, g10, u10);
            if (has1) { DO2_GU(t1, g01, u01, g11, u11); }
            #undef DO2_GU
        }
        g00 = simd_sum(g00); u00 = simd_sum(u00); g10 = simd_sum(g10); u10 = simd_sum(u10);
        if (lid == 0) {
            uint64_t ob = uint64_t(t0) * (9 * 512) + uint64_t(tp->slot[base]) * 512 + row0;
            moe_act[ob]     = half(fast_silu(g00) * u00);
            moe_act[ob + 1] = half(fast_silu(g10) * u10);
        }
        if (has1) {
            g01 = simd_sum(g01); u01 = simd_sum(u01); g11 = simd_sum(g11); u11 = simd_sum(u11);
            if (lid == 0) {
                uint64_t ob = uint64_t(t1) * (9 * 512) + uint64_t(tp->slot[base + 1]) * 512 + row0;
                moe_act[ob]     = half(fast_silu(g01) * u01);
                moe_act[ob + 1] = half(fast_silu(g11) * u11);
            }
        }
    }
}

//    e) Peak-BW Unique-expert grouped Down: Indirect Grid (128, n_all, 1) x 128t (4 SGs, 4 rows/SG -> 567 GB/s!)
kernel void moe_verify_dn_q8(
    device const half*       moe_act  [[buffer(0)]], // [M, 9, 512]
    device const UniqueExp8* tiles    [[buffer(1)]], // tiles[128..128+n_all-1]
    device const float*      top_w    [[buffer(2)]], // [M, 8]
    device const uint*       Wd       [[buffer(3)]], // [256, 2048, 128]
    device const ushort*     Sd       [[buffer(4)]], // [256, 2048, 8]
    device const ushort*     Bd       [[buffer(5)]],
    device float*            slot_out [[buffer(6)]], // [M, 8, 2048]
    uint2 tg_id                       [[threadgroup_position_in_grid]], // (128, n_all)
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lid                          [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 4;
    device const UniqueExp8* tp = tiles + 128 + tg_id.y;
    uint eid = tp->eid, cnt = tp->cnt;
    uint g = lid >> 2, kb = lid * 16, wc = lid * 4;
    uint64_t ew_base = uint64_t(eid) * (2048 * 128) + uint64_t(row0) * 128 + wc;
    uint64_t es_base = uint64_t(eid) * (2048 * 8)   + uint64_t(row0) * 8   + g;

    uint4 p0 = *(device const uint4*)(Wd + ew_base);
    uint4 p1 = *(device const uint4*)(Wd + ew_base + 128);
    uint4 p2 = *(device const uint4*)(Wd + ew_base + 256);
    uint4 p3 = *(device const uint4*)(Wd + ew_base + 384);
    float s0 = bf16_to_f32(Sd[es_base]),      b0 = bf16_to_f32(Bd[es_base]);
    float s1 = bf16_to_f32(Sd[es_base + 8]),  b1 = bf16_to_f32(Bd[es_base + 8]);
    float s2 = bf16_to_f32(Sd[es_base + 16]), b2 = bf16_to_f32(Bd[es_base + 16]);
    float s3 = bf16_to_f32(Sd[es_base + 24]), b3 = bf16_to_f32(Bd[es_base + 24]);

    for (uint k = 0; k < cnt; ++k) {
        uint m = tp->tok[k], sl = tp->slot[k];
        device const half4* xp = (device const half4*)(moe_act + uint64_t(m) * (9 * 512) + uint64_t(sl) * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)), fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)), fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        half4 m2 = fma(x0, half4(as_type<uchar4>(p2.x)), fma(x1, half4(as_type<uchar4>(p2.y)), fma(x2, half4(as_type<uchar4>(p2.z)), x3 * half4(as_type<uchar4>(p2.w)))));
        half4 m3 = fma(x0, half4(as_type<uchar4>(p3.x)), fma(x1, half4(as_type<uchar4>(p3.y)), fma(x2, half4(as_type<uchar4>(p3.z)), x3 * half4(as_type<uchar4>(p3.w)))));
        float t0 = simd_sum(s0 * (float(m0.x + m0.y) + float(m0.z + m0.w)) + b0 * sx);
        float t1 = simd_sum(s1 * (float(m1.x + m1.y) + float(m1.z + m1.w)) + b1 * sx);
        float t2 = simd_sum(s2 * (float(m2.x + m2.y) + float(m2.z + m2.w)) + b2 * sx);
        float t3 = simd_sum(s3 * (float(m3.x + m3.y) + float(m3.z + m3.w)) + b3 * sx);
        if (lid == 0) {
            float ew = top_w[m * 8 + sl];
            uint64_t ob = uint64_t(m) * (8 * 2048) + uint64_t(sl) * 2048 + row0;
            *(device float4*)(slot_out + ob) = float4(t0, t1, t2, t3) * ew;
        }
    }
}

//    d1-Q4) Ultra-lean cnt==1 Gate + Up + SwiGLU (Q4, bits=4, gs=64): Indirect Grid (64, n_c1, 1) x 128t
kernel void moe_verify_gu_c1_q4(
    device const half*       x_h     [[buffer(0)]], // [M, 2048]
    device const UniqueExp8* tiles   [[buffer(1)]], // tiles[0..n_c1-1]
    device const uint*       Wg      [[buffer(2)]], // [256, 512, 256]
    device const ushort*     Sg      [[buffer(3)]], // [256, 512, 32]
    device const ushort*     Bg      [[buffer(4)]],
    device const uint*       Wu      [[buffer(5)]],
    device const ushort*     Su      [[buffer(6)]],
    device const ushort*     Bu      [[buffer(7)]],
    device half*             moe_act [[buffer(8)]], // [M, 9, 512]
    uint2 tg_id                      [[threadgroup_position_in_grid]], // (64, n_c1)
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 2;
    device const UniqueExp8* tp = tiles + tg_id.y;
    uint eid = tp->eid, t0 = tp->tok[0], sl0 = tp->slot[0];
    uint g_sub = lid >> 2, w_sub = lid & 3;
    uint64_t ew = uint64_t(eid) * (512 * 256) + uint64_t(row0) * 256;
    uint64_t es = uint64_t(eid) * (512 * 32)  + uint64_t(row0) * 32;
    device const half* xr = x_h + uint64_t(t0) * 2048;

    float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16, wc = kb >> 3;
        device const half4* xp = (device const half4*)(xr + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w);
        half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w);

        half4 mg0 = dot_q4_16(*(device const uint2*)(Wg + ew + wc), xe0, xo0, xe1, xo1);
        g0 = fma(bf16_to_f32(Sg[es + g]), float(mg0.x+mg0.y)+float(mg0.z+mg0.w), fma(bf16_to_f32(Bg[es + g]), sx, g0));

        half4 mu0 = dot_q4_16(*(device const uint2*)(Wu + ew + wc), xe0, xo0, xe1, xo1);
        u0 = fma(bf16_to_f32(Su[es + g]), float(mu0.x+mu0.y)+float(mu0.z+mu0.w), fma(bf16_to_f32(Bu[es + g]), sx, u0));

        half4 mg1 = dot_q4_16(*(device const uint2*)(Wg + ew + 256 + wc), xe0, xo0, xe1, xo1);
        g1 = fma(bf16_to_f32(Sg[es + 32 + g]), float(mg1.x+mg1.y)+float(mg1.z+mg1.w), fma(bf16_to_f32(Bg[es + 32 + g]), sx, g1));

        half4 mu1 = dot_q4_16(*(device const uint2*)(Wu + ew + 256 + wc), xe0, xo0, xe1, xo1);
        u1 = fma(bf16_to_f32(Su[es + 32 + g]), float(mu1.x+mu1.y)+float(mu1.z+mu1.w), fma(bf16_to_f32(Bu[es + 32 + g]), sx, u1));
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lid == 0) {
        uint64_t ob = uint64_t(t0) * (9 * 512) + uint64_t(sl0) * 512 + row0;
        moe_act[ob]     = half(fast_silu(g0) * u0);
        moe_act[ob + 1] = half(fast_silu(g1) * u1);
    }
}

//    d2-Q4) Lean multi-token (cnt>=2) Gate + Up + SwiGLU (Q4): Indirect Grid (64, n_cm, 1) x 128t
kernel void moe_verify_gu_q4(
    device const half*       x_h     [[buffer(0)]],
    device const UniqueExp8* tiles   [[buffer(1)]], // tiles[64..64+n_cm-1]
    device const uint*       Wg      [[buffer(2)]],
    device const ushort*     Sg      [[buffer(3)]],
    device const ushort*     Bg      [[buffer(4)]],
    device const uint*       Wu      [[buffer(5)]],
    device const ushort*     Su      [[buffer(6)]],
    device const ushort*     Bu      [[buffer(7)]],
    device half*             moe_act [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 2;
    device const UniqueExp8* tp = tiles + 64 + tg_id.y;
    uint eid = tp->eid, cnt = tp->cnt;
    uint g_sub = lid >> 2, w_sub = lid & 3;
    uint64_t ew = uint64_t(eid) * (512 * 256) + uint64_t(row0) * 256;
    uint64_t es = uint64_t(eid) * (512 * 32)  + uint64_t(row0) * 32;

    for (uint base = 0; base < cnt; base += 2) {
        uint t0 = tp->tok[base];
        bool has1 = (base + 1 < cnt);
        uint t1 = has1 ? tp->tok[base + 1] : t0;
        float g00 = 0, u00 = 0, g10 = 0, u10 = 0;
        float g01 = 0, u01 = 0, g11 = 0, u11 = 0;
        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16, wc = kb >> 3;
            uint2 pg0 = *(device const uint2*)(Wg + ew + wc);
            uint2 pu0 = *(device const uint2*)(Wu + ew + wc);
            uint2 pg1 = *(device const uint2*)(Wg + ew + 256 + wc);
            uint2 pu1 = *(device const uint2*)(Wu + ew + 256 + wc);
            float sg0 = bf16_to_f32(Sg[es + g]),      bg0 = bf16_to_f32(Bg[es + g]);
            float su0 = bf16_to_f32(Su[es + g]),      bu0 = bf16_to_f32(Bu[es + g]);
            float sg1 = bf16_to_f32(Sg[es + 32 + g]), bg1 = bf16_to_f32(Bg[es + 32 + g]);
            float su1 = bf16_to_f32(Su[es + 32 + g]), bu1 = bf16_to_f32(Bu[es + 32 + g]);

            #define DO2_GU4(tx, ag0, au0, ag1, au1) { \
                device const half4* xp = (device const half4*)(x_h + uint64_t(tx) * 2048 + kb); \
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                half4 xs = (x0 + x1) + (x2 + x3); float sx = float(xs.x + xs.y) + float(xs.z + xs.w); \
                half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w); \
                half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w); \
                half4 m; \
                m = dot_q4_16(pg0, xe0, xo0, xe1, xo1); \
                ag0 = fma(sg0, float(m.x + m.y) + float(m.z + m.w), fma(bg0, sx, ag0)); \
                m = dot_q4_16(pu0, xe0, xo0, xe1, xo1); \
                au0 = fma(su0, float(m.x + m.y) + float(m.z + m.w), fma(bu0, sx, au0)); \
                m = dot_q4_16(pg1, xe0, xo0, xe1, xo1); \
                ag1 = fma(sg1, float(m.x + m.y) + float(m.z + m.w), fma(bg1, sx, ag1)); \
                m = dot_q4_16(pu1, xe0, xo0, xe1, xo1); \
                au1 = fma(su1, float(m.x + m.y) + float(m.z + m.w), fma(bu1, sx, au1)); \
            }
            DO2_GU4(t0, g00, u00, g10, u10);
            if (has1) { DO2_GU4(t1, g01, u01, g11, u11); }
            #undef DO2_GU4
        }
        g00 = simd_sum(g00); u00 = simd_sum(u00); g10 = simd_sum(g10); u10 = simd_sum(u10);
        if (lid == 0) {
            uint64_t ob = uint64_t(t0) * (9 * 512) + uint64_t(tp->slot[base]) * 512 + row0;
            moe_act[ob]     = half(fast_silu(g00) * u00);
            moe_act[ob + 1] = half(fast_silu(g10) * u10);
        }
        if (has1) {
            g01 = simd_sum(g01); u01 = simd_sum(u01); g11 = simd_sum(g11); u11 = simd_sum(u11);
            if (lid == 0) {
                uint64_t ob = uint64_t(t1) * (9 * 512) + uint64_t(tp->slot[base + 1]) * 512 + row0;
                moe_act[ob]     = half(fast_silu(g01) * u01);
                moe_act[ob + 1] = half(fast_silu(g11) * u11);
            }
        }
    }
}

//    e-Q4) Peak-BW Unique-expert grouped Down (Q4): Indirect Grid (128, n_all, 1) x 128t (4 SGs, 4 rows/SG)
kernel void moe_verify_dn_q4(
    device const half*       moe_act  [[buffer(0)]], // [M, 9, 512]
    device const UniqueExp8* tiles    [[buffer(1)]], // tiles[128..128+n_all-1]
    device const float*      top_w    [[buffer(2)]], // [M, 8]
    device const uint*       Wd       [[buffer(3)]], // [256, 2048, 64]
    device const ushort*     Sd       [[buffer(4)]], // [256, 2048, 8]
    device const ushort*     Bd       [[buffer(5)]],
    device float*            slot_out [[buffer(6)]], // [M, 8, 2048]
    uint2 tg_id                       [[threadgroup_position_in_grid]], // (128, n_all)
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lid                          [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 4;
    device const UniqueExp8* tp = tiles + 128 + tg_id.y;
    uint eid = tp->eid, cnt = tp->cnt;
    uint g = lid >> 2, kb = lid * 16, wc = lid * 2;
    uint64_t ew_base = uint64_t(eid) * (2048 * 64) + uint64_t(row0) * 64 + wc;
    uint64_t es_base = uint64_t(eid) * (2048 * 8)  + uint64_t(row0) * 8  + g;

    uint2 p0 = *(device const uint2*)(Wd + ew_base);
    uint2 p1 = *(device const uint2*)(Wd + ew_base + 64);
    uint2 p2 = *(device const uint2*)(Wd + ew_base + 128);
    uint2 p3 = *(device const uint2*)(Wd + ew_base + 192);
    float s0 = bf16_to_f32(Sd[es_base]),      b0 = bf16_to_f32(Bd[es_base]);
    float s1 = bf16_to_f32(Sd[es_base + 8]),  b1 = bf16_to_f32(Bd[es_base + 8]);
    float s2 = bf16_to_f32(Sd[es_base + 16]), b2 = bf16_to_f32(Bd[es_base + 16]);
    float s3 = bf16_to_f32(Sd[es_base + 24]), b3 = bf16_to_f32(Bd[es_base + 24]);

    for (uint k = 0; k < cnt; ++k) {
        uint m = tp->tok[k], sl = tp->slot[k];
        device const half4* xp = (device const half4*)(moe_act + uint64_t(m) * (9 * 512) + uint64_t(sl) * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w);
        half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w);

        half4 m0 = dot_q4_16(p0, xe0, xo0, xe1, xo1);
        half4 m1 = dot_q4_16(p1, xe0, xo0, xe1, xo1);
        half4 m2 = dot_q4_16(p2, xe0, xo0, xe1, xo1);
        half4 m3 = dot_q4_16(p3, xe0, xo0, xe1, xo1);
        float t0 = simd_sum(s0 * (float(m0.x + m0.y) + float(m0.z + m0.w)) + b0 * sx);
        float t1 = simd_sum(s1 * (float(m1.x + m1.y) + float(m1.z + m1.w)) + b1 * sx);
        float t2 = simd_sum(s2 * (float(m2.x + m2.y) + float(m2.z + m2.w)) + b2 * sx);
        float t3 = simd_sum(s3 * (float(m3.x + m3.y) + float(m3.z + m3.w)) + b3 * sx);
        if (lid == 0) {
            float ew = top_w[m * 8 + sl];
            uint64_t ob = uint64_t(m) * (8 * 2048) + uint64_t(sl) * 2048 + row0;
            *(device float4*)(slot_out + ob) = float4(t0, t1, t2, t3) * ew;
        }
    }
}

//    d1-Q6) Ultra-lean cnt==1 Gate + Up + SwiGLU (Q6, bits=6, gs=64): Indirect Grid (64, n_c1, 1) x 128t
kernel void moe_verify_gu_c1_q6(
    device const half*       x_h     [[buffer(0)]], // [M, 2048]
    device const UniqueExp8* tiles   [[buffer(1)]], // tiles[0..n_c1-1]
    device const uint*       Wg      [[buffer(2)]], // [256, 512, 384]
    device const ushort*     Sg      [[buffer(3)]], // [256, 512, 32]
    device const ushort*     Bg      [[buffer(4)]],
    device const uint*       Wu      [[buffer(5)]],
    device const ushort*     Su      [[buffer(6)]],
    device const ushort*     Bu      [[buffer(7)]],
    device half*             moe_act [[buffer(8)]], // [M, 9, 512]
    uint2 tg_id                      [[threadgroup_position_in_grid]], // (64, n_c1)
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 2;
    device const UniqueExp8* tp = tiles + tg_id.y;
    uint eid = tp->eid, t0 = tp->tok[0], sl0 = tp->slot[0];
    uint g_sub = lid >> 2, w_sub = lid & 3;
    uint64_t ew = uint64_t(eid) * (512 * 384) + uint64_t(row0) * 384;
    uint64_t es = uint64_t(eid) * (512 * 32)  + uint64_t(row0) * 32;
    device const half* xr = x_h + uint64_t(t0) * 2048;

    float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16, wc = g * 12 + w_sub * 3;
        device const half4* xp = (device const half4*)(xr + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 mg0 = dot_q6_16(Wg + ew + wc, x0, x1, x2, x3);
        g0 = fma(bf16_to_f32(Sg[es + g]), float(mg0.x+mg0.y)+float(mg0.z+mg0.w), fma(bf16_to_f32(Bg[es + g]), sx, g0));

        half4 mu0 = dot_q6_16(Wu + ew + wc, x0, x1, x2, x3);
        u0 = fma(bf16_to_f32(Su[es + g]), float(mu0.x+mu0.y)+float(mu0.z+mu0.w), fma(bf16_to_f32(Bu[es + g]), sx, u0));

        half4 mg1 = dot_q6_16(Wg + ew + 384 + wc, x0, x1, x2, x3);
        g1 = fma(bf16_to_f32(Sg[es + 32 + g]), float(mg1.x+mg1.y)+float(mg1.z+mg1.w), fma(bf16_to_f32(Bg[es + 32 + g]), sx, g1));

        half4 mu1 = dot_q6_16(Wu + ew + 384 + wc, x0, x1, x2, x3);
        u1 = fma(bf16_to_f32(Su[es + 32 + g]), float(mu1.x+mu1.y)+float(mu1.z+mu1.w), fma(bf16_to_f32(Bu[es + 32 + g]), sx, u1));
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lid == 0) {
        uint64_t ob = uint64_t(t0) * (9 * 512) + uint64_t(sl0) * 512 + row0;
        moe_act[ob]     = half(fast_silu(g0) * u0);
        moe_act[ob + 1] = half(fast_silu(g1) * u1);
    }
}

//    d2-Q6) Lean multi-token (cnt>=2) Gate + Up + SwiGLU (Q6): Indirect Grid (64, n_cm, 1) x 128t
kernel void moe_verify_gu_q6(
    device const half*       x_h     [[buffer(0)]],
    device const UniqueExp8* tiles   [[buffer(1)]], // tiles[64..64+n_cm-1]
    device const uint*       Wg      [[buffer(2)]],
    device const ushort*     Sg      [[buffer(3)]],
    device const ushort*     Bg      [[buffer(4)]],
    device const uint*       Wu      [[buffer(5)]],
    device const ushort*     Su      [[buffer(6)]],
    device const ushort*     Bu      [[buffer(7)]],
    device half*             moe_act [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 2;
    device const UniqueExp8* tp = tiles + 64 + tg_id.y;
    uint eid = tp->eid, cnt = tp->cnt;
    uint g_sub = lid >> 2, w_sub = lid & 3;
    uint64_t ew = uint64_t(eid) * (512 * 384) + uint64_t(row0) * 384;
    uint64_t es = uint64_t(eid) * (512 * 32)  + uint64_t(row0) * 32;

    for (uint base = 0; base < cnt; base += 2) {
        uint t0 = tp->tok[base];
        bool has1 = (base + 1 < cnt);
        uint t1 = has1 ? tp->tok[base + 1] : t0;
        float g00 = 0, u00 = 0, g10 = 0, u10 = 0;
        float g01 = 0, u01 = 0, g11 = 0, u11 = 0;
        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16, wc = g * 12 + w_sub * 3;
            device const uint* pg0 = Wg + ew + wc;
            device const uint* pu0 = Wu + ew + wc;
            device const uint* pg1 = Wg + ew + 384 + wc;
            device const uint* pu1 = Wu + ew + 384 + wc;
            half4 g0v0, g0v1, g0v2, g0v3, u0v0, u0v1, u0v2, u0v3;
            half4 g1v0, g1v1, g1v2, g1v3, u1v0, u1v1, u1v2, u1v3;
            unpack_q6_16(pg0[0], pg0[1], pg0[2], g0v0, g0v1, g0v2, g0v3);
            unpack_q6_16(pu0[0], pu0[1], pu0[2], u0v0, u0v1, u0v2, u0v3);
            unpack_q6_16(pg1[0], pg1[1], pg1[2], g1v0, g1v1, g1v2, g1v3);
            unpack_q6_16(pu1[0], pu1[1], pu1[2], u1v0, u1v1, u1v2, u1v3);
            float sg0 = bf16_to_f32(Sg[es + g]),      bg0 = bf16_to_f32(Bg[es + g]);
            float su0 = bf16_to_f32(Su[es + g]),      bu0 = bf16_to_f32(Bu[es + g]);
            float sg1 = bf16_to_f32(Sg[es + 32 + g]), bg1 = bf16_to_f32(Bg[es + 32 + g]);
            float su1 = bf16_to_f32(Su[es + 32 + g]), bu1 = bf16_to_f32(Bu[es + 32 + g]);

            #define DO2_GU6(tx, ag0, au0, ag1, au1) { \
                device const half4* xp = (device const half4*)(x_h + uint64_t(tx) * 2048 + kb); \
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                half4 xs = (x0 + x1) + (x2 + x3); float sx = float(xs.x + xs.y) + float(xs.z + xs.w); \
                half4 m; \
                m = fma(x0, g0v0, fma(x1, g0v1, fma(x2, g0v2, x3 * g0v3))); \
                ag0 = fma(sg0, float(m.x + m.y) + float(m.z + m.w), fma(bg0, sx, ag0)); \
                m = fma(x0, u0v0, fma(x1, u0v1, fma(x2, u0v2, x3 * u0v3))); \
                au0 = fma(su0, float(m.x + m.y) + float(m.z + m.w), fma(bu0, sx, au0)); \
                m = fma(x0, g1v0, fma(x1, g1v1, fma(x2, g1v2, x3 * g1v3))); \
                ag1 = fma(sg1, float(m.x + m.y) + float(m.z + m.w), fma(bg1, sx, ag1)); \
                m = fma(x0, u1v0, fma(x1, u1v1, fma(x2, u1v2, x3 * u1v3))); \
                au1 = fma(su1, float(m.x + m.y) + float(m.z + m.w), fma(bu1, sx, au1)); \
            }
            DO2_GU6(t0, g00, u00, g10, u10);
            if (has1) { DO2_GU6(t1, g01, u01, g11, u11); }
            #undef DO2_GU6
        }
        g00 = simd_sum(g00); u00 = simd_sum(u00); g10 = simd_sum(g10); u10 = simd_sum(u10);
        if (lid == 0) {
            uint64_t ob = uint64_t(t0) * (9 * 512) + uint64_t(tp->slot[base]) * 512 + row0;
            moe_act[ob]     = half(fast_silu(g00) * u00);
            moe_act[ob + 1] = half(fast_silu(g10) * u10);
        }
        if (has1) {
            g01 = simd_sum(g01); u01 = simd_sum(u01); g11 = simd_sum(g11); u11 = simd_sum(u11);
            if (lid == 0) {
                uint64_t ob = uint64_t(t1) * (9 * 512) + uint64_t(tp->slot[base + 1]) * 512 + row0;
                moe_act[ob]     = half(fast_silu(g01) * u01);
                moe_act[ob + 1] = half(fast_silu(g11) * u11);
            }
        }
    }
}

//    e-Q6) Peak-BW Unique-expert grouped Down (Q6): Indirect Grid (128, n_all, 1) x 128t (4 SGs, 4 rows/SG)
kernel void moe_verify_dn_q6(
    device const half*       moe_act  [[buffer(0)]], // [M, 9, 512]
    device const UniqueExp8* tiles    [[buffer(1)]], // tiles[128..128+n_all-1]
    device const float*      top_w    [[buffer(2)]], // [M, 8]
    device const uint*       Wd       [[buffer(3)]], // [256, 2048, 96]
    device const ushort*     Sd       [[buffer(4)]], // [256, 2048, 8]
    device const ushort*     Bd       [[buffer(5)]],
    device float*            slot_out [[buffer(6)]], // [M, 8, 2048]
    uint2 tg_id                       [[threadgroup_position_in_grid]], // (128, n_all)
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lid                          [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id.x * 4 + sg_id) * 4;
    device const UniqueExp8* tp = tiles + 128 + tg_id.y;
    uint eid = tp->eid, cnt = tp->cnt;
    uint g = lid >> 2, kb = lid * 16, wc = lid * 3;
    uint64_t ew_base = uint64_t(eid) * (2048 * 96) + uint64_t(row0) * 96 + wc;
    uint64_t es_base = uint64_t(eid) * (2048 * 8)  + uint64_t(row0) * 8  + g;

    half4 r0v0, r0v1, r0v2, r0v3, r1v0, r1v1, r1v2, r1v3;
    half4 r2v0, r2v1, r2v2, r2v3, r3v0, r3v1, r3v2, r3v3;
    device const uint* p0 = Wd + ew_base;
    device const uint* p1 = Wd + ew_base + 96;
    device const uint* p2 = Wd + ew_base + 192;
    device const uint* p3 = Wd + ew_base + 288;
    unpack_q6_16(p0[0], p0[1], p0[2], r0v0, r0v1, r0v2, r0v3);
    unpack_q6_16(p1[0], p1[1], p1[2], r1v0, r1v1, r1v2, r1v3);
    unpack_q6_16(p2[0], p2[1], p2[2], r2v0, r2v1, r2v2, r2v3);
    unpack_q6_16(p3[0], p3[1], p3[2], r3v0, r3v1, r3v2, r3v3);
    float s0 = bf16_to_f32(Sd[es_base]),      b0 = bf16_to_f32(Bd[es_base]);
    float s1 = bf16_to_f32(Sd[es_base + 8]),  b1 = bf16_to_f32(Bd[es_base + 8]);
    float s2 = bf16_to_f32(Sd[es_base + 16]), b2 = bf16_to_f32(Bd[es_base + 16]);
    float s3 = bf16_to_f32(Sd[es_base + 24]), b3 = bf16_to_f32(Bd[es_base + 24]);

    for (uint k = 0; k < cnt; ++k) {
        uint m = tp->tok[k], sl = tp->slot[k];
        device const half4* xp = (device const half4*)(moe_act + uint64_t(m) * (9 * 512) + uint64_t(sl) * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 m0 = fma(x0, r0v0, fma(x1, r0v1, fma(x2, r0v2, x3 * r0v3)));
        half4 m1 = fma(x0, r1v0, fma(x1, r1v1, fma(x2, r1v2, x3 * r1v3)));
        half4 m2 = fma(x0, r2v0, fma(x1, r2v1, fma(x2, r2v2, x3 * r2v3)));
        half4 m3 = fma(x0, r3v0, fma(x1, r3v1, fma(x2, r3v2, x3 * r3v3)));
        float t0 = simd_sum(s0 * (float(m0.x + m0.y) + float(m0.z + m0.w)) + b0 * sx);
        float t1 = simd_sum(s1 * (float(m1.x + m1.y) + float(m1.z + m1.w)) + b1 * sx);
        float t2 = simd_sum(s2 * (float(m2.x + m2.y) + float(m2.z + m2.w)) + b2 * sx);
        float t3 = simd_sum(s3 * (float(m3.x + m3.y) + float(m3.z + m3.w)) + b3 * sx);
        if (lid == 0) {
            float ew = top_w[m * 8 + sl];
            uint64_t ob = uint64_t(m) * (8 * 2048) + uint64_t(sl) * 2048 + row0;
            *(device float4*)(slot_out + ob) = float4(t0, t1, t2, t3) * ew;
        }
    }
}

//    f) Shared expert Down + 8-slot Reduce + HC Inject: Grid 128 TGs x 128t (4 SGs, 4 rows/SG -> float4 coalesced!)
kernel void moe_shared_smallm_dn_reduce_hc_q8(
    device const half*   moe_act  [[buffer(0)]], // [M, 9, 512]
    device const float*  slot_out [[buffer(1)]], // [M, 8, 2048]
    device const float*  shared_w [[buffer(2)]], // [M]
    device const uint*   Wsh      [[buffer(3)]], // [2048, 128]
    device const ushort* Ssh      [[buffer(4)]], // [2048, 8]
    device const ushort* Bsh      [[buffer(5)]],
    device const float*  inject_w [[buffer(6)]], // [M, 4]
    device float*        hc_state [[buffer(7)]], // [M, 8192]
    constant uint&       M        [[buffer(8)]],
    uint tg_id                    [[threadgroup_position_in_grid]], // 0..127
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 4 + sg_id) * 4;
    uint g  = lid >> 2;
    uint kb = lid * 16;
    uint wc = lid * 4;

    uint64_t w_base = uint64_t(row0) * 128 + wc;
    uint64_t s_base = uint64_t(row0) * 8   + g;

    uint4 p0 = *(device const uint4*)(Wsh + w_base);
    uint4 p1 = *(device const uint4*)(Wsh + w_base + 128);
    uint4 p2 = *(device const uint4*)(Wsh + w_base + 256);
    uint4 p3 = *(device const uint4*)(Wsh + w_base + 384);
    float s0 = bf16_to_f32(Ssh[s_base]),      b0 = bf16_to_f32(Bsh[s_base]);
    float s1 = bf16_to_f32(Ssh[s_base + 8]),  b1 = bf16_to_f32(Bsh[s_base + 8]);
    float s2 = bf16_to_f32(Ssh[s_base + 16]), b2 = bf16_to_f32(Bsh[s_base + 16]);
    float s3 = bf16_to_f32(Ssh[s_base + 24]), b3 = bf16_to_f32(Bsh[s_base + 24]);

    for (uint m = 0; m < M; ++m) {
        device const half4* xp = (device const half4*)(moe_act + uint64_t(m) * (9 * 512) + 8 * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)), fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)), fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        half4 m2 = fma(x0, half4(as_type<uchar4>(p2.x)), fma(x1, half4(as_type<uchar4>(p2.y)), fma(x2, half4(as_type<uchar4>(p2.z)), x3 * half4(as_type<uchar4>(p2.w)))));
        half4 m3 = fma(x0, half4(as_type<uchar4>(p3.x)), fma(x1, half4(as_type<uchar4>(p3.y)), fma(x2, half4(as_type<uchar4>(p3.z)), x3 * half4(as_type<uchar4>(p3.w)))));
        float t0 = simd_sum(s0 * (float(m0.x + m0.y) + float(m0.z + m0.w)) + b0 * sx);
        float t1 = simd_sum(s1 * (float(m1.x + m1.y) + float(m1.z + m1.w)) + b1 * sx);
        float t2 = simd_sum(s2 * (float(m2.x + m2.y) + float(m2.z + m2.w)) + b2 * sx);
        float t3 = simd_sum(s3 * (float(m3.x + m3.y) + float(m3.z + m3.w)) + b3 * sx);

        if (lid == 0) {
            float4 acc = float4(t0, t1, t2, t3) * shared_w[m];
            uint64_t sb = uint64_t(m) * (8 * 2048) + row0;
            for (uint e = 0; e < 8; ++e) {
                acc += *(device const float4*)(slot_out + sb + e * 2048);
            }
            float4 iw = *(device const float4*)(inject_w + m * 4);
            uint64_t hb = uint64_t(m) * 8192 + row0;
            *(device float4*)(hc_state + hb + 0 * 2048) += acc * iw.x;
            *(device float4*)(hc_state + hb + 1 * 2048) += acc * iw.y;
            *(device float4*)(hc_state + hb + 2 * 2048) += acc * iw.z;
            *(device float4*)(hc_state + hb + 3 * 2048) += acc * iw.w;
        }
    }
}

// 7. Zero-Smem Register-Matrix AMX 8x32 LM Head for M = 1..8! (4 SGs = 128t, 32 rows/TG, ZERO K-loop barriers!)
//    Grid: ceil(V / 32) TGs x 128 threads
kernel void lm_head_smallm_stage1_q8(
    device const half*   x_h         [[buffer(0)]], // [M, 2048] half
    device const uint*   W           [[buffer(1)]], // [V, 512]
    device const ushort* S           [[buffer(2)]], // [V, 32]
    device const ushort* B           [[buffer(3)]], // [V, 32]
    device float*        logits_out  [[buffer(4)]], // [M, V] if save_logits==1
    device float*        blk_val     [[buffer(5)]], // [M, n_blks]
    device uint*         blk_idx     [[buffer(6)]], // [M, n_blks]
    constant uint&       V           [[buffer(7)]],
    constant uint&       M           [[buffer(8)]],
    constant uint&       save_logits [[buffer(9)]],
    uint tg_id                       [[threadgroup_position_in_grid]], // ceil(V / 32)
    uint tid                         [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                       [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                         [[thread_index_in_simdgroup]])      // 0..31
{
    uint n0 = tg_id * 32;
    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + sg_id * 8 + fm;
    bool valid_r = (g_row < V);
    uint m0 = min(fn, M - 1);
    uint m1 = min(fn + 1, M - 1);

    float2 acc = float2(0.0f);
    for (uint g = 0; g < 32; ++g) {
        q8_reg_mma_group(x_h, W, S, B, g_row, valid_r, m0, m1, 2048, 512, 32, g, fm, fn, acc);
    }

    if (save_logits && valid_r) {
        if (fn < M)     logits_out[uint64_t(fn) * V + g_row] = acc.x;
        if (fn + 1 < M) logits_out[uint64_t(fn + 1) * V + g_row] = acc.y;
    }

    // Reduce max over the 8 rows (fm = lane XOR masks 2, 4, 16) in registers for both tokens fn and fn+1!
    float mx0 = valid_r ? acc.x : -3.4e38f;
    uint  mi0 = g_row;
    float mx1 = valid_r ? acc.y : -3.4e38f;
    uint  mi1 = g_row;
    const uint masks[3] = {2u, 4u, 16u};
    for (uint k = 0; k < 3; ++k) {
        float ov0 = simd_shuffle_xor(mx0, masks[k]);
        uint  oi0 = simd_shuffle_xor(mi0, masks[k]);
        if (ov0 > mx0 || (ov0 == mx0 && oi0 < mi0)) { mx0 = ov0; mi0 = oi0; }
        float ov1 = simd_shuffle_xor(mx1, masks[k]);
        uint  oi1 = simd_shuffle_xor(mi1, masks[k]);
        if (ov1 > mx1 || (ov1 == mx1 && oi1 < mi1)) { mx1 = ov1; mi1 = oi1; }
    }

    threadgroup float sv[4][8];
    threadgroup uint  si[4][8];
    if (fm == 0) {
        sv[sg_id][fn]     = mx0; si[sg_id][fn]     = mi0;
        sv[sg_id][fn + 1] = mx1; si[sg_id][fn + 1] = mi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M) {
        float bv = sv[0][tid]; uint bi = si[0][tid];
        for (uint s = 1; s < 4; ++s) {
            float ov = sv[s][tid]; uint oi = si[s][tid];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        uint n_blks = (V + 31u) >> 5;
        blk_val[uint64_t(tid) * n_blks + tg_id] = bv;
        blk_idx[uint64_t(tid) * n_blks + tg_id] = bi;
    }
}

// 7-Q6. Hardware AMX 8x32 LM Head for M = 1..8 (Q6, bits=6, gs=64 -> 25% less DRAM than Q8!)
//       Grid: ceil(V / 32) TGs x 128 threads
kernel void lm_head_smallm_stage1_q6(
    device const half*   x_h         [[buffer(0)]], // [M, 2048] half
    device const uint*   W           [[buffer(1)]], // [V, 384] U32
    device const ushort* S           [[buffer(2)]], // [V, 32] BF16
    device const ushort* B           [[buffer(3)]], // [V, 32] BF16
    device float*        logits_out  [[buffer(4)]], // [M, V] if save_logits==1
    device float*        blk_val     [[buffer(5)]], // [M, n_blks]
    device uint*         blk_idx     [[buffer(6)]], // [M, n_blks]
    constant uint&       V           [[buffer(7)]],
    constant uint&       M           [[buffer(8)]],
    constant uint&       save_logits [[buffer(9)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 32;
    threadgroup half sX[8 * 64];
    threadgroup half sW[32 * 64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xm = tid >> 4, xk4 = (tid & 15) * 4;
    uint xm_cl = min(xm, M - 1);
    uint wn = tid >> 2, wk_sub = tid & 3, wk = wk_sub * 16;
    uint g_row = n0 + wn;
    bool valid_r = (g_row < V);

    for (uint g = 0; g < 32; ++g) {
        uint kb = g * 64;
        *(threadgroup half4*)(sX + xm * 64 + xk4) = *(device const half4*)(x_h + uint64_t(xm_cl) * 2048 + kb + xk4);

        threadgroup half4* dst = (threadgroup half4*)(sW + wn * 64 + wk);
        if (valid_r) {
            device const uint* wp = W + uint64_t(g_row) * 384 + g * 12 + wk_sub * 3;
            half4 v0, v1, v2, v3;
            unpack_q6_16(wp[0], wp[1], wp[2], v0, v1, v2, v3);
            half sc = half(bf16_to_f32(S[uint64_t(g_row) * 32 + g]));
            half bi = half(bf16_to_f32(B[uint64_t(g_row) * 32 + g]));
            dst[0] = fma(v0, sc, bi);
            dst[1] = fma(v1, sc, bi);
            dst[2] = fma(v2, sc, bi);
            dst[3] = fma(v3, sc, bi);
        } else {
            dst[0] = half4(0); dst[1] = half4(0); dst[2] = half4(0); dst[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, sX + kk, 64);
            simdgroup_load(b, sW + (sg_id * 8) * 64 + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[8 * 32];
    simdgroup_store(acc, sOut + sg_id * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (save_logits) {
        for (uint i = tid; i < M * 32; i += 128) {
            uint lm = i >> 5, ln = i & 31;
            if (n0 + ln < V) logits_out[uint64_t(lm) * V + n0 + ln] = sOut[i];
        }
    }

    uint n_blks = (V + 31u) >> 5;
    for (uint m = sg_id; m < M; m += 4) {
        float mx = (n0 + lid < V) ? sOut[m * 32 + lid] : -3.4e38f;
        uint  mi = n0 + lid;
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(mx, off);
            uint  oi = simd_shuffle_xor(mi, off);
            if (ov > mx || (ov == mx && oi < mi)) { mx = ov; mi = oi; }
        }
        if (lid == 0) {
            blk_val[uint64_t(m) * n_blks + tg_id] = mx;
            blk_idx[uint64_t(m) * n_blks + tg_id] = mi;
        }
    }
}

// Grid: M TGs x 256t -> reduces argmax per token m = 0..M-1!
kernel void lm_head_smallm_stage2(
    device const float* blk_val [[buffer(0)]], // [M, n_blks]
    device const uint*  blk_idx [[buffer(1)]], // [M, n_blks]
    device uint*        out_tok [[buffer(2)]], // [M]
    device float*       out_val [[buffer(3)]], // [M]
    constant uint&      n_blks  [[buffer(4)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* bv = blk_val + uint64_t(m) * n_blks;
    device const uint*  bi = blk_idx + uint64_t(m) * n_blks;
    float mx = -3.4e38f;
    uint  mi = 0;
    for (uint i = tid; i < n_blks; i += 256) {
        float v = bv[i];
        if (v > mx) { mx = v; mi = bi[i]; }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(mx, off);
        uint  oi = simd_shuffle_xor(mi, off);
        if (ov > mx || (ov == mx && oi < mi)) { mx = ov; mi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint  si[8];
    if (lid == 0) { sv[sg_id] = mx; si[sg_id] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lid < 8) ? sv[lid] : -3.4e38f;
        uint  i = (lid < 8) ? si[lid] : 0u;
        for (uint off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            uint  oi = simd_shuffle_xor(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lid == 0) { out_tok[m] = i; out_val[m] = v; }
    }
}

// 8. Top-16 Reduction across Full Logits [M, V] for DFlash 2 Candidate Selector!
//    Stage 1: Grid (n_chunks=256, M) x 256t -> each chunk finds local top-16 (256 * 16 = 4096 candidates/row)
//    Stage 2: Grid (M) x 256t -> finds exact global top-16 (descending, lowest id on ties)
kernel void topk16_stage1(
    device const float* logits [[buffer(0)]], // [M, V]
    device float*       c_val  [[buffer(1)]], // [M, 256 * 16]
    device uint*        c_idx  [[buffer(2)]], // [M, 256 * 16]
    constant uint&      V      [[buffer(3)]],
    uint2 tg_id                [[threadgroup_position_in_grid]], // (256, M)
    uint2 tid2                 [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint ch = tg_id.x, m = tg_id.y;
    uint chunk_sz = (V + 255u) / 256u;
    uint start = ch * chunk_sz;
    uint end = min(start + chunk_sz, V);
    device const float* row = logits + uint64_t(m) * V;

    // Each thread scans ~4 elements -> store up to 4 elements in registers!
    float lv[5];
    uint  li[5];
    uint n = 0;
    for (uint i = start + tid; i < end; i += 256) {
        lv[n] = row[i];
        li[n] = i;
        n++;
    }

    threadgroup float sv[8];
    threadgroup uint  si[8];
    uint64_t out_base = (uint64_t(m) * 256 + ch) * 16;

    for (uint k = 0; k < 16; ++k) {
        float mx = -3.4e38f;
        uint  mi = 0xFFFFFFFFu;
        for (uint j = 0; j < n; ++j) {
            if (lv[j] > mx || (lv[j] == mx && li[j] < mi)) { mx = lv[j]; mi = li[j]; }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(mx, off);
            uint  oi = simd_shuffle_xor(mi, off);
            if (ov > mx || (ov == mx && oi < mi)) { mx = ov; mi = oi; }
        }
        if (lid == 0) { sv[sg_id] = mx; si[sg_id] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float v = (lid < 8) ? sv[lid] : -3.4e38f;
            uint  i = (lid < 8) ? si[lid] : 0xFFFFFFFFu;
            for (uint off = 4; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(v, off);
                uint  oi = simd_shuffle_xor(i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lid == 0) { sv[0] = v; si[0] = i; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint win_i = si[0];
        if (tid == 0) { c_val[out_base + k] = sv[0]; c_idx[out_base + k] = win_i; }
        for (uint j = 0; j < n; ++j) {
            if (li[j] == win_i) lv[j] = -3.4e38f;
        }
    }
}

kernel void topk16_stage2(
    device const float* c_val   [[buffer(0)]], // [M, 4096]
    device const uint*  c_idx   [[buffer(1)]], // [M, 4096]
    device float*       out_val [[buffer(2)]], // [M, 16]
    device uint*        out_idx [[buffer(3)]], // [M, 16]
    uint m                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* rv = c_val + uint64_t(m) * 4096;
    device const uint*  ri = c_idx + uint64_t(m) * 4096;
    float lv[16];
    uint  li[16];
    for (uint j = 0; j < 16; ++j) {
        uint p = j * 256 + tid;
        lv[j] = rv[p];
        li[j] = ri[p];
    }

    threadgroup float sv[8];
    threadgroup uint  si[8];
    for (uint k = 0; k < 16; ++k) {
        float mx = -3.4e38f;
        uint  mi = 0xFFFFFFFFu;
        for (uint j = 0; j < 16; ++j) {
            if (lv[j] > mx || (lv[j] == mx && li[j] < mi)) { mx = lv[j]; mi = li[j]; }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(mx, off);
            uint  oi = simd_shuffle_xor(mi, off);
            if (ov > mx || (ov == mx && oi < mi)) { mx = ov; mi = oi; }
        }
        if (lid == 0) { sv[sg_id] = mx; si[sg_id] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float v = (lid < 8) ? sv[lid] : -3.4e38f;
            uint  i = (lid < 8) ? si[lid] : 0xFFFFFFFFu;
            for (uint off = 4; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(v, off);
                uint  oi = simd_shuffle_xor(i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lid == 0) { sv[0] = v; si[0] = i; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint win_i = si[0];
        if (tid == 0) { out_val[m * 16 + k] = sv[0]; out_idx[m * 16 + k] = win_i; }
        for (uint j = 0; j < 16; ++j) {
            if (li[j] == win_i) lv[j] = -3.4e38f;
        }
    }
}
