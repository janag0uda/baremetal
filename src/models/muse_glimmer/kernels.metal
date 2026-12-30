#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// baremetal — Native Apple M1 Ultra Metal 3.0 Kernels for Muse-Glimmer-1.5-30B
//   * 52 dense layers, H=6656, FF=19968, 32Q / 2KV GQA (HD=128)
//   * 3:1 Sliding Window (2048, RoPE 500k) / Full Attention (NoPE)
//   * Weightless FP32 QK-norm + qk_scale_factor (3.87) + sigmoid output gate
//   * Sandwich Centered RMSNorm (1 + w, pre eps=1e-5, post eps=1e-8)
//   * Output multiplier + tanh logit softcapping (20.0)
//   * Native DFlash 2 Block-Diffusion Drafter (Q8_g64 / Q4_g64, block 8/16)
// ============================================================================

static inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float apply_softcap(float x, float out_mult, float softcap) {
    x *= out_mult;
    if (softcap > 0.0f) {
        x = softcap * tanh(x / softcap);
    }
    return x;
}

// Apple7/8 (M1/M2) register-matrix MMA helpers (zero smem, zero K-loop barriers)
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
static inline half2 q4_pair_to_half2(uint n0, uint n1) {
    return as_type<half2>((n0 | (n1 << 16)) | 0x64006400u) - half2(1024.0h);
}

// ----------------------------------------------------------------------------
// 1. Q8_g64 Token Embedding + Optional Weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
//    Grid: (M, 1, 1) TGs x 256 threads
//    apply_norm == 1 -> target model (weightless RMSNorm eps=1e-5)
//    apply_norm == 0 -> DFlash 2 drafter (raw un-normed embedding!)
// ----------------------------------------------------------------------------
kernel void mg_embed_q8(
    device const uint*   W          [[buffer(0)]], // [V, H/4]
    device const ushort* S          [[buffer(1)]], // [V, H/64]
    device const ushort* B          [[buffer(2)]], // [V, H/64]
    device const uint*   tok_ids    [[buffer(3)]], // [M]
    device float*        out_x      [[buffer(4)]], // [M, H]
    constant uint&       H          [[buffer(5)]],
    constant float&      eps        [[buffer(6)]],
    constant uint&       apply_norm [[buffer(7)]],
    uint m                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint tok = tok_ids[m];
    uint hu = H >> 2;
    uint ng = H >> 6;
    uint64_t w_row = uint64_t(tok) * hu;
    uint64_t sb_row = uint64_t(tok) * ng;
    uint64_t dst_row = uint64_t(m) * H;

    float ss = 0.0f;
    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        uint g = d4 >> 4;
        uint packed = W[w_row + d4];
        float s = bf16_to_f32(S[sb_row + g]);
        float b = bf16_to_f32(B[sb_row + g]);
        float4 v = float4(
            float((packed      ) & 0xFFu) * s + b,
            float((packed >>  8) & 0xFFu) * s + b,
            float((packed >> 16) & 0xFFu) * s + b,
            float((packed >> 24)        ) * s + b
        );
        *(device float4*)(out_x + dst_row + (d4 << 2)) = v;
        ss += dot(v, v);
    }

    if (!apply_norm) return;

    ss = simd_sum(ss);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_buf[0];

    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        device float4* p = (device float4*)(out_x + dst_row + (d4 << 2));
        *p = (*p) * inv;
    }
}

// ----------------------------------------------------------------------------
// 2. General RMSNorm (supports Centered 1+w via norm_offset=1.0 and standard w via 0.0)
//    Grid: (M, 1, 1) TGs x 256 threads
// ----------------------------------------------------------------------------
kernel void mg_rmsnorm(
    device const float*  x_in        [[buffer(0)]], // [M, H]
    device const ushort* w_bf16      [[buffer(1)]], // [H] bf16
    device half*         out_h       [[buffer(2)]], // [M, H] half
    device float*        out_f       [[buffer(3)]], // [M, H] float (written if write_f32 != 0)
    constant uint&       H           [[buffer(4)]],
    constant float&      eps         [[buffer(5)]],
    constant float&      norm_offset [[buffer(6)]], // 1.0f centered, 0.0f standard
    constant uint&       write_f32   [[buffer(7)]],
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint hu = H >> 2;
    uint64_t row = uint64_t(m) * H;
    float ss = 0.0f;
    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        float4 v = *(device const float4*)(x_in + row + (d4 << 2));
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_buf[0];

    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        uint off = d4 << 2;
        float4 v = *(device const float4*)(x_in + row + off);
        ushort4 wq = *(device const ushort4*)(w_bf16 + off);
        float4 w = float4(bf16_to_f32(wq.x), bf16_to_f32(wq.y), bf16_to_f32(wq.z), bf16_to_f32(wq.w)) + norm_offset;
        float4 o = v * inv * w;
        *(device half4*)(out_h + row + off) = half4(o);
        if (write_f32) *(device float4*)(out_f + row + off) = o;
    }
}

// ----------------------------------------------------------------------------
// 3. Fused Post-Sublayer Sandwich RMSNorm + Residual Add + Next Pre-RMSNorm!
//    Computes:
//      x[m] = x[m] + centered_rmsnorm(sub_out[m], post_w, post_eps, post_offset)
//      if (do_next_norm): next_h[m] = centered_rmsnorm(x[m], next_w, next_eps, next_offset)
//    Saves 104 GPU dispatches and 104 full-residual DRAM roundtrips per token!
//    Grid: (M, 1, 1) TGs x 256 threads
// ----------------------------------------------------------------------------
kernel void mg_post_norm_res_next_norm(
    device float*        x_io        [[buffer(0)]], // [M, H] residual in/out
    device const float*  sub_out     [[buffer(1)]], // [M, H] sublayer output
    device const ushort* post_w      [[buffer(2)]], // [H] bf16
    device const ushort* next_w      [[buffer(3)]], // [H] bf16 (ignored if do_next == 0)
    device half*         next_h      [[buffer(4)]], // [M, H] half (written if do_next != 0)
    constant uint&       H           [[buffer(5)]],
    constant float&      post_eps    [[buffer(6)]],
    constant float&      post_offset [[buffer(7)]],
    constant float&      next_eps    [[buffer(8)]],
    constant float&      next_offset [[buffer(9)]],
    constant uint&       do_next     [[buffer(10)]],
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint hu = H >> 2;
    uint64_t row = uint64_t(m) * H;

    // Pass 1: RMS of sub_out
    float ss1 = 0.0f;
    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        float4 v = *(device const float4*)(sub_out + row + (d4 << 2));
        ss1 += dot(v, v);
    }
    ss1 = simd_sum(ss1);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(H) + post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg_buf[0];

    // Pass 2: Residual update + accumulate RMS of updated x_io for next norm
    float ss2 = 0.0f;
    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        uint off = d4 << 2;
        float4 s = *(device const float4*)(sub_out + row + off);
        ushort4 pwq = *(device const ushort4*)(post_w + off);
        float4 pw = float4(bf16_to_f32(pwq.x), bf16_to_f32(pwq.y), bf16_to_f32(pwq.z), bf16_to_f32(pwq.w)) + post_offset;
        float4 r = *(device const float4*)(x_io + row + off);
        float4 nx = r + s * inv1 * pw;
        *(device float4*)(x_io + row + off) = nx;
        ss2 += dot(nx, nx);
    }

    if (!do_next) return;

    ss2 = simd_sum(ss2);
    if (lid == 0) sg_buf[sg_id] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(H) + next_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = sg_buf[0];

    for (uint d4 = tid; d4 < hu; d4 += 256u) {
        uint off = d4 << 2;
        float4 nx = *(device const float4*)(x_io + row + off);
        ushort4 nwq = *(device const ushort4*)(next_w + off);
        float4 nw = float4(bf16_to_f32(nwq.x), bf16_to_f32(nwq.y), bf16_to_f32(nwq.z), bf16_to_f32(nwq.w)) + next_offset;
        *(device half4*)(next_h + row + off) = half4(nx * inv2 * nw);
    }
}

// ----------------------------------------------------------------------------
// 4. Bandwidth-Saturated M=1 Q8_g64 GEMV (64t = 2 SGs x 2 rows = 4 rows/TG)
//    16-byte uint4 loads, shared x_h across 2 rows, FP32 accumulation (no overflow)
//    Grid: (ceil(N / 4), 1, 1) TGs x 64 threads
// ----------------------------------------------------------------------------
kernel void mg_qgemv_q8_g64(
    device const half*   x_h   [[buffer(0)]], // [K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                   [[thread_index_in_simdgroup]])      // 0..31
{
    uint row0 = (tg_id * 2u + sg_id) * 2u;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1u, N - 1u);

    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3u; // 0..3

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub; g < ng; g += 8u) {
        uint kb = g * 64u + w_sub * 16u;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 p0 = *(device const uint4*)(W + uint64_t(row0) * ku + wc);
        uint64_t s0 = uint64_t(row0) * ng + g;
        float4 m0 = fma(x0, float4(as_type<uchar4>(p0.x)),
                    fma(x1, float4(as_type<uchar4>(p0.y)),
                    fma(x2, float4(as_type<uchar4>(p0.z)),
                        x3 * float4(as_type<uchar4>(p0.w)))));
        a0 = fma(bf16_to_f32(S[s0]), (m0.x + m0.y) + (m0.z + m0.w),
             fma(bf16_to_f32(B[s0]), sx, a0));

        uint4 p1 = *(device const uint4*)(W + uint64_t(row1) * ku + wc);
        uint64_t s1 = uint64_t(row1) * ng + g;
        float4 m1 = fma(x0, float4(as_type<uchar4>(p1.x)),
                    fma(x1, float4(as_type<uchar4>(p1.y)),
                    fma(x2, float4(as_type<uchar4>(p1.z)),
                        x3 * float4(as_type<uchar4>(p1.w)))));
        a1 = fma(bf16_to_f32(S[s1]), (m1.x + m1.y) + (m1.z + m1.w),
             fma(bf16_to_f32(B[s1]), sx, a1));
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);

    if (lid == 0) {
        out_f[row0] = a0;
        if (row0 + 1u < N) out_f[row0 + 1u] = a1;
    }
}

// ----------------------------------------------------------------------------
// 5a. Zero-Smem Register-AMX SplitK4 Q8_g64 GEMM (8-token M-tile: M = 1..8)
//     Grid: (ceil(N / 8), ceil(M / 8), 1) x 128 threads (K multiple of 256)
// ----------------------------------------------------------------------------
static inline void mg_q8_reg_mma_group_1x8(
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

kernel void mg_qgemm_q8_amx8(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint2 tg_id                [[threadgroup_position_in_grid]], // (ceil(N/8), ceil(M/8))
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8u;
    uint mb = tg_id.y * 8u;
    uint m_cnt = min(8u, M - mb);
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    bool valid_r = (g_row < N);
    uint m0 = mb + min(fn, m_cnt - 1u);
    uint m1 = mb + min(fn + 1u, m_cnt - 1u);

    float2 acc = float2(0.0f);
    for (uint g = g0; g < g1; ++g) {
        mg_q8_reg_mma_group_1x8(x_h, W, S, B, g_row, valid_r, m0, m1, K, ku, ng, g, fm, fn, acc);
    }

    threadgroup float sOut[4][64];
    sOut[sg_id][fn * 8u + fm] = acc.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 8u) {
        uint lm = tid >> 3;
        uint ln = tid & 7u;
        if (n0 + ln < N) {
            out_f[uint64_t(mb + lm) * N + n0 + ln] =
                (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5b-1. Zero-Smem Register-AMX SplitK4 16-Row Q8_g64 GEMM (M = 2..8, N >= 1024)
//       2xN rows per TG sharing activation loads & sx reduction, Split-K4!
//       Grid: (ceil(N / 16), 1, 1) x 128 threads (K multiple of 256)
// ----------------------------------------------------------------------------
kernel void mg_qgemm_q8_amx16n_sk4(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint tg_id                 [[threadgroup_position_in_grid]], // ceil(N / 16)
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 16u;
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint row_a = n0 + fm;
    uint row_b = n0 + 8u + fm;
    bool valid_a = (row_a < N);
    bool valid_b = (row_b < N);
    uint m0 = min(fn, M - 1u);
    uint m1 = min(fn + 1u, M - 1u);

    float2 acc_a = float2(0.0f);
    float2 acc_b = float2(0.0f);

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        device const half4* xp0 = (device const half4*)(x_h + uint64_t(m0) * K + kb);
        device const half4* xp1 = (device const half4*)(x_h + uint64_t(m1) * K + kb);
        half4 x0a = xp0[0], x0b = xp0[1];
        half4 x1a = xp1[0], x1b = xp1[1];

        half4 s0h = x0a + x0b;
        half4 s1h = x1a + x1b;
        float2 sx = float2(float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                           float(s1h.x + s1h.y) + float(s1h.z + s1h.w));
        sx += simd_shuffle_xor(sx, 2);
        sx += simd_shuffle_xor(sx, 4);
        sx += simd_shuffle_xor(sx, 16);

        uint col_w = g * 16u + fn * 2u;
        if (valid_a) {
            uint4 wp = *(device const uint4*)(W + uint64_t(row_a) * ku + col_w);
            float2 dot = float2(0.0f);
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
            float sc = bf16_to_f32(S[uint64_t(row_a) * ng + g]);
            float bi = bf16_to_f32(B[uint64_t(row_a) * ng + g]);
            acc_a = fma(dot, sc, fma(sx, bi, acc_a));
        }

        if (valid_b) {
            uint4 wp = *(device const uint4*)(W + uint64_t(row_b) * ku + col_w);
            float2 dot = float2(0.0f);
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
            float sc = bf16_to_f32(S[uint64_t(row_b) * ng + g]);
            float bi = bf16_to_f32(B[uint64_t(row_b) * ng + g]);
            acc_b = fma(dot, sc, fma(sx, bi, acc_b));
        }
    }

    threadgroup float sOut[4][128]; // slots 0..63 = row_a, 64..127 = row_b
    sOut[sg_id][fn * 8u + fm] = acc_a.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc_a.y;
    sOut[sg_id][64u + fn * 8u + fm] = acc_b.x;
    sOut[sg_id][64u + (fn + 1u) * 8u + fm] = acc_b.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = tid >> 6;
    uint lt = tid & 63u;
    uint lm = lt >> 3;
    uint ln = lt & 7u;
    uint gn = n0 + slot * 8u + ln;
    if (lm < M && gn < N) {
        out_f[uint64_t(lm) * N + gn] =
            (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
    }
}

// ----------------------------------------------------------------------------
// 5b-1a. Zero-Smem Register-AMX SplitK2 16-Row Q8_g64 GEMM (M = 2..8, N >= 4096)
//        64 threads (2 SGs), 1 KB smem, 2x occupancy! 1.43x faster than sk4 on MLP_DOWN.
//        Grid: (ceil(N / 16), 1, 1) x 64 threads (K multiple of 128)
// ----------------------------------------------------------------------------
kernel void mg_qgemm_q8_amx16n_sk2(
    device const half*   x_h   [[buffer(0)]],
    device const uint*   W     [[buffer(1)]],
    device const ushort* S     [[buffer(2)]],
    device const ushort* B     [[buffer(3)]],
    device float*        out_f [[buffer(4)]],
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 16u;
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_half = ng >> 1;
    uint g0 = sg_id * g_half;
    uint g1 = (sg_id == 1u) ? ng : g_half;

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint row_a = n0 + fm;
    uint row_b = n0 + 8u + fm;
    bool valid_a = (row_a < N);
    bool valid_b = (row_b < N);
    uint m0 = min(fn, M - 1u);
    uint m1 = min(fn + 1u, M - 1u);

    float2 acc_a = float2(0.0f);
    float2 acc_b = float2(0.0f);

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        device const half4* xp0 = (device const half4*)(x_h + uint64_t(m0) * K + kb);
        device const half4* xp1 = (device const half4*)(x_h + uint64_t(m1) * K + kb);
        half4 x0a = xp0[0], x0b = xp0[1];
        half4 x1a = xp1[0], x1b = xp1[1];

        half4 s0h = x0a + x0b;
        half4 s1h = x1a + x1b;
        float2 sx = float2(float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                           float(s1h.x + s1h.y) + float(s1h.z + s1h.w));
        sx += simd_shuffle_xor(sx, 2);
        sx += simd_shuffle_xor(sx, 4);
        sx += simd_shuffle_xor(sx, 16);

        uint col_w = g * 16u + fn * 2u;
        if (valid_a) {
            uint4 wp = *(device const uint4*)(W + uint64_t(row_a) * ku + col_w);
            float2 dot = float2(0.0f);
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
            acc_a = fma(dot, bf16_to_f32(S[uint64_t(row_a) * ng + g]), fma(sx, bf16_to_f32(B[uint64_t(row_a) * ng + g]), acc_a));
        }
        if (valid_b) {
            uint4 wp = *(device const uint4*)(W + uint64_t(row_b) * ku + col_w);
            float2 dot = float2(0.0f);
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
            acc_b = fma(dot, bf16_to_f32(S[uint64_t(row_b) * ng + g]), fma(sx, bf16_to_f32(B[uint64_t(row_b) * ng + g]), acc_b));
        }
    }

    threadgroup float sOut[2][128];
    sOut[sg_id][fn * 8u + fm] = acc_a.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc_a.y;
    sOut[sg_id][64u + fn * 8u + fm] = acc_b.x;
    sOut[sg_id][64u + (fn + 1u) * 8u + fm] = acc_b.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 128u; idx += 64u) {
        uint slot = idx >> 6;
        uint lt = idx & 63u;
        uint lm = lt >> 3;
        uint ln = lt & 7u;
        uint gn = n0 + slot * 8u + ln;
        if (lm < M && gn < N) {
            out_f[uint64_t(lm) * N + gn] = sOut[0][idx] + sOut[1][idx];
        }
    }
}

// ----------------------------------------------------------------------------
// 5b-1b. Fused Gate + Up + SwiGLU Kernels (M=1 GEMV & M=2..8 Register-AMX8 SK2)
//        Reads x_h ONCE for both gate_proj & up_proj, fuses SwiGLU in-register/smem,
//        writes half* out_h directly (eliminating buf_mlp_g_/buf_mlp_u_ DRAM traffic
//        and 52 mg_swiglu_f16 dispatches + barriers per forward pass!).
//        M=8 hits 460 GB/s (1.66x faster than separate amx8 + swiglu, matching M=1!).
// ----------------------------------------------------------------------------
kernel void mg_qgemv_q8_g64_gate_up_swiglu(
    device const half*   x_h   [[buffer(0)]], // [K] half
    device const uint*   Wg    [[buffer(1)]], // [N, K/4] gate
    device const ushort* Sg    [[buffer(2)]], // [N, K/64]
    device const ushort* Bg    [[buffer(3)]], // [N, K/64]
    device const uint*   Wu    [[buffer(4)]], // [N, K/4] up
    device const ushort* Su    [[buffer(5)]], // [N, K/64]
    device const ushort* Bu    [[buffer(6)]], // [N, K/64]
    device half*         out_h [[buffer(7)]], // [N] half
    constant uint&       N     [[buffer(8)]],
    constant uint&       K     [[buffer(9)]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 2u + sg_id) * 2u;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1u, N - 1u);

    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint g = g_sub; g < ng; g += 8u) {
        uint kb = g * 64u + w_sub * 16u;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint wc = kb >> 2;

        uint64_t r0w = uint64_t(row0) * ku + wc, r0s = uint64_t(row0) * ng + g;
        uint64_t r1w = uint64_t(row1) * ku + wc, r1s = uint64_t(row1) * ng + g;

        #define MG_GU_M1(ACC, W, S, B, RW, RS) { \
            uint4 p = *(device const uint4*)(W + RW); \
            float4 m = fma(x0, float4(as_type<uchar4>(p.x)), \
                       fma(x1, float4(as_type<uchar4>(p.y)), \
                       fma(x2, float4(as_type<uchar4>(p.z)), \
                           x3 * float4(as_type<uchar4>(p.w))))); \
            ACC = fma(bf16_to_f32(S[RS]), (m.x + m.y) + (m.z + m.w), \
                  fma(bf16_to_f32(B[RS]), sx, ACC)); \
        }
        MG_GU_M1(g0, Wg, Sg, Bg, r0w, r0s);
        MG_GU_M1(u0, Wu, Su, Bu, r0w, r0s);
        MG_GU_M1(g1, Wg, Sg, Bg, r1w, r1s);
        MG_GU_M1(u1, Wu, Su, Bu, r1w, r1s);
        #undef MG_GU_M1
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lid == 0) {
        out_h[row0] = half(fast_silu(g0) * u0);
        if (row0 + 1u < N) out_h[row1] = half(fast_silu(g1) * u1);
    }
}

kernel void mg_qgemm_q8_amx8_gate_up_swiglu(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   Wg    [[buffer(1)]], // [N, K/4] gate
    device const ushort* Sg    [[buffer(2)]], // [N, K/64]
    device const ushort* Bg    [[buffer(3)]], // [N, K/64]
    device const uint*   Wu    [[buffer(4)]], // [N, K/4] up
    device const ushort* Su    [[buffer(5)]], // [N, K/64]
    device const ushort* Bu    [[buffer(6)]], // [N, K/64]
    device half*         out_h [[buffer(7)]], // [M, N] half
    constant uint&       N     [[buffer(8)]],
    constant uint&       K     [[buffer(9)]],
    constant uint&       M     [[buffer(10)]],
    uint tg_id                 [[threadgroup_position_in_grid]], // ceil(N / 8)
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 8u;
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    bool valid_r = (g_row < N);
    uint m0 = min(fn, M - 1u);
    uint m1 = min(fn + 1u, M - 1u);

    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        device const half4* xp0 = (device const half4*)(x_h + uint64_t(m0) * K + kb);
        device const half4* xp1 = (device const half4*)(x_h + uint64_t(m1) * K + kb);
        half4 x0a = xp0[0], x0b = xp0[1];
        half4 x1a = xp1[0], x1b = xp1[1];

        half4 s0h = x0a + x0b;
        half4 s1h = x1a + x1b;
        float2 sx = float2(float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                           float(s1h.x + s1h.y) + float(s1h.z + s1h.w));
        sx += simd_shuffle_xor(sx, 2);
        sx += simd_shuffle_xor(sx, 4);
        sx += simd_shuffle_xor(sx, 16);

        if (valid_r) {
            uint64_t w_off = uint64_t(g_row) * ku + g * 16u + fn * 2u;
            uint64_t sb_off = uint64_t(g_row) * ng + g;
            {
                uint4 wp = *(device const uint4*)(Wg + w_off);
                float2 dot = float2(0.0f);
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
                acc_g = fma(dot, bf16_to_f32(Sg[sb_off]), fma(sx, bf16_to_f32(Bg[sb_off]), acc_g));
            }
            {
                uint4 wp = *(device const uint4*)(Wu + w_off);
                float2 dot = float2(0.0f);
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
                sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
                acc_u = fma(dot, bf16_to_f32(Su[sb_off]), fma(sx, bf16_to_f32(Bu[sb_off]), acc_u));
            }
        }
    }

    threadgroup float sG[4][64];
    threadgroup float sU[4][64];
    sG[sg_id][fn * 8u + fm] = acc_g.x;
    sG[sg_id][(fn + 1u) * 8u + fm] = acc_g.y;
    sU[sg_id][fn * 8u + fm] = acc_u.x;
    sU[sg_id][(fn + 1u) * 8u + fm] = acc_u.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8u) {
        uint lm = tid >> 3;
        uint ln = tid & 7u;
        if (n0 + ln < N) {
            float gv = (sG[0][tid] + sG[1][tid]) + (sG[2][tid] + sG[3][tid]);
            float uv = (sU[0][tid] + sU[1][tid]) + (sU[2][tid] + sU[3][tid]);
            out_h[uint64_t(lm) * N + n0 + ln] = half(fast_silu(gv) * uv);
        }
    }
}

// ----------------------------------------------------------------------------
// 5b-1c. Load-Time AMX 8x64 Tile-Swizzled Q8_g64 Kernels (Zero Extra RAM!)
//        Repacks W [N, K/4] -> [N/8, ng, 32] uint4 and S/B [N, ng] -> [N/8, ng, 8] ushort.
//        Eliminates strided 8-row cache-line thrashing in M=2..8 AMX verify (2.12x on MLP_DOWN!).
// ----------------------------------------------------------------------------
kernel void mg_swizzle_q8_w(
    device const uint*   W_in   [[buffer(0)]],
    device const ushort* S_in   [[buffer(1)]],
    device const ushort* B_in   [[buffer(2)]],
    device uint4*        W_out  [[buffer(3)]],
    device ushort*       S_out  [[buffer(4)]],
    device ushort*       B_out  [[buffer(5)]],
    constant uint&       K      [[buffer(6)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]], // (blk = n0/8, g)
    uint lid                    [[thread_index_in_simdgroup]])    // 0..31
{
    uint blk = tg_id.x, g = tg_id.y;
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint row = blk * 8u + fm;
    uint4 wp = *(device const uint4*)(W_in + uint64_t(row) * ku + g * 16u + fn * 2u);
    W_out[(uint64_t(blk) * ng + g) * 32u + lid] = wp;
    if (fn == 0u) {
        S_out[(uint64_t(blk) * ng + g) * 8u + fm] = S_in[uint64_t(row) * ng + g];
        B_out[(uint64_t(blk) * ng + g) * 8u + fm] = B_in[uint64_t(row) * ng + g];
    }
}

kernel void mg_qgemv_q8_swiz_sk4(
    device const half*   x_h    [[buffer(0)]],
    device const uint4*  W_swiz [[buffer(1)]],
    device const ushort* S_swiz [[buffer(2)]],
    device const ushort* B_swiz [[buffer(3)]],
    device float*        out_f  [[buffer(4)]],
    constant uint&       N      [[buffer(5)]],
    constant uint&       K      [[buffer(6)]],
    uint tg_id                  [[threadgroup_position_in_grid]], // N / 8
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 8u;
    uint ng = K >> 6;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    float acc = 0.0f;
    device const uint4*  w_blk = W_swiz + uint64_t(tg_id) * ng * 32u;
    device const ushort* s_blk = S_swiz + uint64_t(tg_id) * ng * 8u;
    device const ushort* b_blk = B_swiz + uint64_t(tg_id) * ng * 8u;

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fn * 8u;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);

        uint4 wp = w_blk[uint64_t(g) * 32u + lid];
        float4 m = fma(x0, float4(as_type<uchar4>(wp.x)),
                   fma(x1, float4(as_type<uchar4>(wp.y)),
                   fma(x2, float4(as_type<uchar4>(wp.z)),
                       x3 * float4(as_type<uchar4>(wp.w)))));
        acc = fma(bf16_to_f32(s_blk[g * 8u + fm]), (m.x + m.y) + (m.z + m.w),
              fma(bf16_to_f32(b_blk[g * 8u + fm]), sx, acc));
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 8);

    threadgroup float sOut[4][8];
    if (fn == 0u) sOut[sg_id][fm] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lid < 8u && n0 + lid < N) {
        out_f[n0 + lid] = (sOut[0][lid] + sOut[1][lid]) + (sOut[2][lid] + sOut[3][lid]);
    }
}

kernel void mg_qgemv_q8_gu_swiz_sk4(
    device const half*   x_h     [[buffer(0)]],
    device const uint4*  Wg_swiz [[buffer(1)]],
    device const ushort* Sg_swiz [[buffer(2)]],
    device const ushort* Bg_swiz [[buffer(3)]],
    device const uint4*  Wu_swiz [[buffer(4)]],
    device const ushort* Su_swiz [[buffer(5)]],
    device const ushort* Bu_swiz [[buffer(6)]],
    device half*         out_h   [[buffer(7)]],
    constant uint&       N       [[buffer(8)]],
    constant uint&       K       [[buffer(9)]],
    uint tg_id                   [[threadgroup_position_in_grid]], // N / 8
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 8u;
    uint ng = K >> 6;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    float acc_g = 0.0f, acc_u = 0.0f;
    device const uint4*  wg_blk = Wg_swiz + uint64_t(tg_id) * ng * 32u;
    device const ushort* sg_blk = Sg_swiz + uint64_t(tg_id) * ng * 8u;
    device const ushort* bg_blk = Bg_swiz + uint64_t(tg_id) * ng * 8u;
    device const uint4*  wu_blk = Wu_swiz + uint64_t(tg_id) * ng * 32u;
    device const ushort* su_blk = Su_swiz + uint64_t(tg_id) * ng * 8u;
    device const ushort* bu_blk = Bu_swiz + uint64_t(tg_id) * ng * 8u;

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fn * 8u;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);

        uint4 wpg = wg_blk[uint64_t(g) * 32u + lid];
        float4 mg = fma(x0, float4(as_type<uchar4>(wpg.x)),
                    fma(x1, float4(as_type<uchar4>(wpg.y)),
                    fma(x2, float4(as_type<uchar4>(wpg.z)),
                        x3 * float4(as_type<uchar4>(wpg.w)))));
        acc_g = fma(bf16_to_f32(sg_blk[g * 8u + fm]), (mg.x + mg.y) + (mg.z + mg.w),
                fma(bf16_to_f32(bg_blk[g * 8u + fm]), sx, acc_g));

        uint4 wpu = wu_blk[uint64_t(g) * 32u + lid];
        float4 mu = fma(x0, float4(as_type<uchar4>(wpu.x)),
                    fma(x1, float4(as_type<uchar4>(wpu.y)),
                    fma(x2, float4(as_type<uchar4>(wpu.z)),
                        x3 * float4(as_type<uchar4>(wpu.w)))));
        acc_u = fma(bf16_to_f32(su_blk[g * 8u + fm]), (mu.x + mu.y) + (mu.z + mu.w),
                fma(bf16_to_f32(bu_blk[g * 8u + fm]), sx, acc_u));
    }
    acc_g += simd_shuffle_xor(acc_g, 1); acc_g += simd_shuffle_xor(acc_g, 8);
    acc_u += simd_shuffle_xor(acc_u, 1); acc_u += simd_shuffle_xor(acc_u, 8);

    threadgroup float sG[4][8], sU[4][8];
    if (fn == 0u) { sG[sg_id][fm] = acc_g; sU[sg_id][fm] = acc_u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lid < 8u && n0 + lid < N) {
        float gv = (sG[0][lid] + sG[1][lid]) + (sG[2][lid] + sG[3][lid]);
        float uv = (sU[0][lid] + sU[1][lid]) + (sU[2][lid] + sU[3][lid]);
        out_h[n0 + lid] = half(fast_silu(gv) * uv);
    }
}

kernel void mg_qgemm_q8_amx8_gu_swiz(
    device const half*   x_h     [[buffer(0)]],
    device const uint4*  Wg_swiz [[buffer(1)]],
    device const ushort* Sg_swiz [[buffer(2)]],
    device const ushort* Bg_swiz [[buffer(3)]],
    device const uint4*  Wu_swiz [[buffer(4)]],
    device const ushort* Su_swiz [[buffer(5)]],
    device const ushort* Bu_swiz [[buffer(6)]],
    device half*         out_h   [[buffer(7)]],
    constant uint&       N       [[buffer(8)]],
    constant uint&       K       [[buffer(9)]],
    constant uint&       M       [[buffer(10)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 8u;
    uint ng = K >> 6;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint m0 = min(fn, M - 1u);
    uint m1 = min(fn + 1u, M - 1u);

    float2 acc_g = float2(0.0f), acc_u = float2(0.0f);
    device const uint4*  wg_blk = Wg_swiz + uint64_t(tg_id) * ng * 32u;
    device const ushort* sg_blk = Sg_swiz + uint64_t(tg_id) * ng * 8u;
    device const ushort* bg_blk = Bg_swiz + uint64_t(tg_id) * ng * 8u;
    device const uint4*  wu_blk = Wu_swiz + uint64_t(tg_id) * ng * 32u;
    device const ushort* su_blk = Su_swiz + uint64_t(tg_id) * ng * 8u;
    device const ushort* bu_blk = Bu_swiz + uint64_t(tg_id) * ng * 8u;

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        device const half4* xp0 = (device const half4*)(x_h + uint64_t(m0) * K + kb);
        device const half4* xp1 = (device const half4*)(x_h + uint64_t(m1) * K + kb);
        half4 x0a = xp0[0], x0b = xp0[1];
        half4 x1a = xp1[0], x1b = xp1[1];

        half4 s0h = x0a + x0b;
        half4 s1h = x1a + x1b;
        float2 sx = float2(float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                           float(s1h.x + s1h.y) + float(s1h.z + s1h.w));
        sx += simd_shuffle_xor(sx, 2);
        sx += simd_shuffle_xor(sx, 4);
        sx += simd_shuffle_xor(sx, 16);

        {
            uint4 wp = wg_blk[uint64_t(g) * 32u + lid];
            float2 dot = float2(0.0f);
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
            acc_g = fma(dot, bf16_to_f32(sg_blk[g * 8u + fm]), fma(sx, bf16_to_f32(bg_blk[g * 8u + fm]), acc_g));
        }
        {
            uint4 wp = wu_blk[uint64_t(g) * 32u + lid];
            float2 dot = float2(0.0f);
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
            sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));
            acc_u = fma(dot, bf16_to_f32(su_blk[g * 8u + fm]), fma(sx, bf16_to_f32(bu_blk[g * 8u + fm]), acc_u));
        }
    }

    threadgroup float sG[4][64], sU[4][64];
    sG[sg_id][fn * 8u + fm] = acc_g.x;
    sG[sg_id][(fn + 1u) * 8u + fm] = acc_g.y;
    sU[sg_id][fn * 8u + fm] = acc_u.x;
    sU[sg_id][(fn + 1u) * 8u + fm] = acc_u.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8u) {
        uint lm = tid >> 3, ln = tid & 7u;
        if (n0 + ln < N) {
            float gv = (sG[0][tid] + sG[1][tid]) + (sG[2][tid] + sG[3][tid]);
            float uv = (sU[0][tid] + sU[1][tid]) + (sU[2][tid] + sU[3][tid]);
            out_h[uint64_t(lm) * N + n0 + ln] = half(fast_silu(gv) * uv);
        }
    }
}

kernel void mg_qgemm_q8_amx8_swiz(
    device const half*   x_h    [[buffer(0)]],
    device const uint4*  W_swiz [[buffer(1)]],
    device const ushort* S_swiz [[buffer(2)]],
    device const ushort* B_swiz [[buffer(3)]],
    device float*        out_f  [[buffer(4)]],
    constant uint&       N      [[buffer(5)]],
    constant uint&       K      [[buffer(6)]],
    constant uint&       M      [[buffer(7)]],
    uint tg_id                  [[threadgroup_position_in_grid]], // N / 8
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id * 8u;
    uint ng = K >> 6;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint m0 = min(fn, M - 1u);
    uint m1 = min(fn + 1u, M - 1u);

    float2 acc = float2(0.0f);
    device const uint4*  w_blk = W_swiz + uint64_t(tg_id) * ng * 32u;
    device const ushort* s_blk = S_swiz + uint64_t(tg_id) * ng * 8u;
    device const ushort* b_blk = B_swiz + uint64_t(tg_id) * ng * 8u;

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        device const half4* xp0 = (device const half4*)(x_h + uint64_t(m0) * K + kb);
        device const half4* xp1 = (device const half4*)(x_h + uint64_t(m1) * K + kb);
        half4 x0a = xp0[0], x0b = xp0[1];
        half4 x1a = xp1[0], x1b = xp1[1];

        half4 s0h = x0a + x0b;
        half4 s1h = x1a + x1b;
        float2 sx = float2(float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                           float(s1h.x + s1h.y) + float(s1h.z + s1h.w));
        sx += simd_shuffle_xor(sx, 2);
        sx += simd_shuffle_xor(sx, 4);
        sx += simd_shuffle_xor(sx, 16);

        uint4 wp = w_blk[uint64_t(g) * 32u + lid];
        float2 dot = float2(0.0f);
        sg_mma_hhf(dot, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(x0a.x, x1a.x));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(x0a.y, x1a.y));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(x0a.z, x1a.z));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(x0a.w, x1a.w));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(x0b.x, x1b.x));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(x0b.y, x1b.y));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(x0b.z, x1b.z));
        sg_mma_hhf(dot, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(x0b.w, x1b.w));

        float sc = bf16_to_f32(s_blk[g * 8u + fm]);
        float bi = bf16_to_f32(b_blk[g * 8u + fm]);
        acc = fma(dot, sc, fma(sx, bi, acc));
    }

    threadgroup float sOut[4][64];
    sOut[sg_id][fn * 8u + fm] = acc.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8u) {
        uint lm = tid >> 3;
        uint ln = tid & 7u;
        if (n0 + ln < N) {
            out_f[uint64_t(lm) * N + n0 + ln] =
                (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
        }
    }
}

kernel void mg_qgemm_q8_amx16_swiz(
    device const half*   x_h    [[buffer(0)]],
    device const uint4*  W_swiz [[buffer(1)]],
    device const ushort* S_swiz [[buffer(2)]],
    device const ushort* B_swiz [[buffer(3)]],
    device float*        out_f  [[buffer(4)]],
    constant uint&       N      [[buffer(5)]],
    constant uint&       K      [[buffer(6)]],
    constant uint&       M      [[buffer(7)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]], // (N/8, ceil(M/16))
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8u;
    uint mb = tg_id.y * 16u;
    uint m_cnt = min(16u, M - mb);
    uint ng = K >> 6;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint ma0 = mb + min(fn, m_cnt - 1u);
    uint ma1 = mb + min(fn + 1u, m_cnt - 1u);
    uint mb0 = mb + min(8u + fn, m_cnt - 1u);
    uint mb1 = mb + min(8u + fn + 1u, m_cnt - 1u);

    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    device const uint4*  w_blk = W_swiz + uint64_t(tg_id.x) * ng * 32u;
    device const ushort* s_blk = S_swiz + uint64_t(tg_id.x) * ng * 8u;
    device const ushort* b_blk = B_swiz + uint64_t(tg_id.x) * ng * 8u;

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        uint4 wp = w_blk[uint64_t(g) * 32u + lid];
        float sc = bf16_to_f32(s_blk[g * 8u + fm]);
        float bi = bf16_to_f32(b_blk[g * 8u + fm]);
        half2 w0 = q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu);
        half2 w1 = q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu);
        half2 w2 = q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu);
        half2 w3 = q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        );
        half2 w4 = q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu);
        half2 w5 = q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu);
        half2 w6 = q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu);
        half2 w7 = q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        );

        {
            device const half4* pa0 = (device const half4*)(x_h + uint64_t(ma0) * K + kb);
            device const half4* pa1 = (device const half4*)(x_h + uint64_t(ma1) * K + kb);
            half4 a0a = pa0[0], a0b = pa0[1], a1a = pa1[0], a1b = pa1[1];
            half4 sa0 = a0a + a0b, sa1 = a1a + a1b;
            float2 sxa = float2(float(sa0.x + sa0.y) + float(sa0.z + sa0.w),
                                float(sa1.x + sa1.y) + float(sa1.z + sa1.w));
            sxa += simd_shuffle_xor(sxa, 2); sxa += simd_shuffle_xor(sxa, 4); sxa += simd_shuffle_xor(sxa, 16);
            float2 dot0 = float2(0.0f);
            sg_mma_hhf(dot0, w0, half2(a0a.x, a1a.x)); sg_mma_hhf(dot0, w1, half2(a0a.y, a1a.y));
            sg_mma_hhf(dot0, w2, half2(a0a.z, a1a.z)); sg_mma_hhf(dot0, w3, half2(a0a.w, a1a.w));
            sg_mma_hhf(dot0, w4, half2(a0b.x, a1b.x)); sg_mma_hhf(dot0, w5, half2(a0b.y, a1b.y));
            sg_mma_hhf(dot0, w6, half2(a0b.z, a1b.z)); sg_mma_hhf(dot0, w7, half2(a0b.w, a1b.w));
            acc0 = fma(dot0, sc, fma(sxa, bi, acc0));
        }
        {
            device const half4* pb0 = (device const half4*)(x_h + uint64_t(mb0) * K + kb);
            device const half4* pb1 = (device const half4*)(x_h + uint64_t(mb1) * K + kb);
            half4 b0a = pb0[0], b0b = pb0[1], b1a = pb1[0], b1b = pb1[1];
            half4 sb0 = b0a + b0b, sb1 = b1a + b1b;
            float2 sxb = float2(float(sb0.x + sb0.y) + float(sb0.z + sb0.w),
                                float(sb1.x + sb1.y) + float(sb1.z + sb1.w));
            sxb += simd_shuffle_xor(sxb, 2); sxb += simd_shuffle_xor(sxb, 4); sxb += simd_shuffle_xor(sxb, 16);
            float2 dot1 = float2(0.0f);
            sg_mma_hhf(dot1, w0, half2(b0a.x, b1a.x)); sg_mma_hhf(dot1, w1, half2(b0a.y, b1a.y));
            sg_mma_hhf(dot1, w2, half2(b0a.z, b1a.z)); sg_mma_hhf(dot1, w3, half2(b0a.w, b1a.w));
            sg_mma_hhf(dot1, w4, half2(b0b.x, b1b.x)); sg_mma_hhf(dot1, w5, half2(b0b.y, b1b.y));
            sg_mma_hhf(dot1, w6, half2(b0b.z, b1b.z)); sg_mma_hhf(dot1, w7, half2(b0b.w, b1b.w));
            acc1 = fma(dot1, sc, fma(sxb, bi, acc1));
        }
    }

    threadgroup float sOut[4][128];
    sOut[sg_id][fn * 8u + fm] = acc0.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc0.y;
    sOut[sg_id][(8u + fn) * 8u + fm] = acc1.x;
    sOut[sg_id][(8u + fn + 1u) * 8u + fm] = acc1.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 8u) {
        uint lm = tid >> 3, ln = tid & 7u;
        if (n0 + ln < N) {
            out_f[uint64_t(mb + lm) * N + n0 + ln] =
                (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
        }
    }
}

kernel void mg_qgemm_prefill_64x64_q8_swiz(
    device const half*   x_h    [[buffer(0)]],
    device const uint4*  W_swiz [[buffer(1)]],
    device const ushort* S_swiz [[buffer(2)]],
    device const ushort* B_swiz [[buffer(3)]],
    device float*        out_f  [[buffer(4)]],
    constant uint&       N      [[buffer(5)]],
    constant uint&       K      [[buffer(6)]],
    constant uint&       M      [[buffer(7)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tg_id.x * 64u;
    uint m0 = tg_id.y * 64u;
    uint n_groups = K >> 6;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    threadgroup union {
        struct { half sA[64 * 32]; half sB[64 * 32]; } ab;
        float sC[64 * 32];
    } smem;

    simdgroup_float8x8 C[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 1;          // 0..63
    uint c0 = (tid & 1u) * 16u; // 0 or 16
    uint gm_ld = min(m0 + r, M - 1u);
    device const half* x_row = x_h + uint64_t(gm_ld) * K;
    uint gn_ld = min(n0 + r, N - 1u);
    uint blk = gn_ld >> 3;
    uint fm  = gn_ld & 7u;
    uint fn0 = c0 >> 3;         // 0 or 2
    uint fn1 = (32u + c0) >> 3; // 4 or 6
    uint lid_w0 = ((fm & 4u) << 2) | ((fn0 & 4u) << 1) | ((fm & 3u) << 1) | ((fn0 & 2u) >> 1);
    uint lid_w1 = ((fm & 4u) << 2) | ((fn1 & 4u) << 1) | ((fm & 3u) << 1) | ((fn1 & 2u) >> 1);
    device const uint4*  w_blk = W_swiz + uint64_t(blk) * n_groups * 32u;
    device const ushort* s_blk = S_swiz + uint64_t(blk) * n_groups * 8u;
    device const ushort* b_blk = B_swiz + uint64_t(blk) * n_groups * 8u;

    for (uint g = 0; g < n_groups; ++g) {
        float fsc = bf16_to_f32(s_blk[g * 8u + fm]);
        float fbi = bf16_to_f32(b_blk[g * 8u + fm]);
        for (uint half_g = 0; half_g < 2u; ++half_g) {
            uint kb = g * 64u + half_g * 32u;
            threadgroup half4* sa_dst = (threadgroup half4*)(smem.ab.sA + r * 32u + c0);
            device const half4* xa_src = (device const half4*)(x_row + kb + c0);
            sa_dst[0] = xa_src[0]; sa_dst[1] = xa_src[1]; sa_dst[2] = xa_src[2]; sa_dst[3] = xa_src[3];

            uint4 p = w_blk[uint64_t(g) * 32u + (half_g == 0u ? lid_w0 : lid_w1)];
            threadgroup half4* sb_dst = (threadgroup half4*)(smem.ab.sB + r * 32u + c0);
            sb_dst[0] = half4(fma(float4(as_type<uchar4>(p.x)), fsc, fbi));
            sb_dst[1] = half4(fma(float4(as_type<uchar4>(p.y)), fsc, fbi));
            sb_dst[2] = half4(fma(float4(as_type<uchar4>(p.z)), fsc, fbi));
            sb_dst[3] = half4(fma(float4(as_type<uchar4>(p.w)), fsc, fbi));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 A[4], Bm[4];
                for (uint i = 0; i < 4u; ++i)
                    simdgroup_load(A[i], smem.ab.sA + (sg_m * 32u + i * 8u) * 32u + kk, 32, ulong2(0), false);
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_load(Bm[j], smem.ab.sB + (sg_n * 32u + j * 8u) * 32u + kk, 32, ulong2(0), true);
                for (uint i = 0; i < 4u; ++i)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], Bm[j], C[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m0 + 64u <= M && n0 + 64u <= N) {
        for (uint i = 0; i < 4u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(C[i][j], out_f + uint64_t(m0 + sg_m * 32u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
        return;
    }
    for (uint half_n = 0; half_n < 2u; ++half_n) {
        if (sg_n == half_n) {
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(C[i][j], smem.sC + (sg_m * 32u + i * 8u) * 32u + j * 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col_base = n0 + half_n * 32u;
        for (uint i = tid; i < 2048u; i += 128u) {
            uint lm = i >> 5, ln = i & 31u;
            uint gm = m0 + lm, gn = col_base + ln;
            if (gm < M && gn < N) out_f[uint64_t(gm) * N + gn] = smem.sC[i];
        }
        if (half_n == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 5b. Zero-Smem Register-AMX SplitK4 Q8_g64 GEMM (16-token M-tile!)
//     Reads W ONCE for 16 tokens -> verifies all 16 DFlash 2 tokens in 1 DRAM pass,
//     AND doubles arithmetic intensity for prefill!
//     Grid: (ceil(N / 8), ceil(M / 16), 1) x 128 threads
// ----------------------------------------------------------------------------
kernel void mg_qgemm_q8_amx16(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint2 tg_id                [[threadgroup_position_in_grid]], // (ceil(N/8), ceil(M/16))
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8u;
    uint mb = tg_id.y * 16u;
    uint m_cnt = min(16u, M - mb);
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    bool valid_r = (g_row < N);

    uint ma0 = mb + min(fn, m_cnt - 1u);
    uint ma1 = mb + min(fn + 1u, m_cnt - 1u);
    uint mb0 = mb + min(8u + fn, m_cnt - 1u);
    uint mb1 = mb + min(8u + fn + 1u, m_cnt - 1u);

    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        uint4 wp = valid_r ? *(device const uint4*)(W + uint64_t(g_row) * ku + g * 16u + fn * 2u) : uint4(0);
        float sc = valid_r ? bf16_to_f32(S[uint64_t(g_row) * ng + g]) : 0.0f;
        float bi = valid_r ? bf16_to_f32(B[uint64_t(g_row) * ng + g]) : 0.0f;

        half2 w0 = q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu);
        half2 w1 = q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu);
        half2 w2 = q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu);
        half2 w3 = q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        );
        half2 w4 = q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu);
        half2 w5 = q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu);
        half2 w6 = q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu);
        half2 w7 = q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        );

        // Tile A (tokens 0..7)
        {
            device const half4* pa0 = (device const half4*)(x_h + uint64_t(ma0) * K + kb);
            device const half4* pa1 = (device const half4*)(x_h + uint64_t(ma1) * K + kb);
            half4 a0a = pa0[0], a0b = pa0[1], a1a = pa1[0], a1b = pa1[1];
            half4 sa0 = a0a + a0b, sa1 = a1a + a1b;
            float2 sxa = float2(float(sa0.x + sa0.y) + float(sa0.z + sa0.w),
                                float(sa1.x + sa1.y) + float(sa1.z + sa1.w));
            sxa += simd_shuffle_xor(sxa, 2);
            sxa += simd_shuffle_xor(sxa, 4);
            sxa += simd_shuffle_xor(sxa, 16);

            float2 dot0 = float2(0.0f);
            sg_mma_hhf(dot0, w0, half2(a0a.x, a1a.x));
            sg_mma_hhf(dot0, w1, half2(a0a.y, a1a.y));
            sg_mma_hhf(dot0, w2, half2(a0a.z, a1a.z));
            sg_mma_hhf(dot0, w3, half2(a0a.w, a1a.w));
            sg_mma_hhf(dot0, w4, half2(a0b.x, a1b.x));
            sg_mma_hhf(dot0, w5, half2(a0b.y, a1b.y));
            sg_mma_hhf(dot0, w6, half2(a0b.z, a1b.z));
            sg_mma_hhf(dot0, w7, half2(a0b.w, a1b.w));
            if (valid_r) acc0 = fma(dot0, sc, fma(sxa, bi, acc0));
        }

        // Tile B (tokens 8..15) reusing pre-unpacked w0..w7
        {
            device const half4* pb0 = (device const half4*)(x_h + uint64_t(mb0) * K + kb);
            device const half4* pb1 = (device const half4*)(x_h + uint64_t(mb1) * K + kb);
            half4 b0a = pb0[0], b0b = pb0[1], b1a = pb1[0], b1b = pb1[1];
            half4 sb0 = b0a + b0b, sb1 = b1a + b1b;
            float2 sxb = float2(float(sb0.x + sb0.y) + float(sb0.z + sb0.w),
                                float(sb1.x + sb1.y) + float(sb1.z + sb1.w));
            sxb += simd_shuffle_xor(sxb, 2);
            sxb += simd_shuffle_xor(sxb, 4);
            sxb += simd_shuffle_xor(sxb, 16);

            float2 dot1 = float2(0.0f);
            sg_mma_hhf(dot1, w0, half2(b0a.x, b1a.x));
            sg_mma_hhf(dot1, w1, half2(b0a.y, b1a.y));
            sg_mma_hhf(dot1, w2, half2(b0a.z, b1a.z));
            sg_mma_hhf(dot1, w3, half2(b0a.w, b1a.w));
            sg_mma_hhf(dot1, w4, half2(b0b.x, b1b.x));
            sg_mma_hhf(dot1, w5, half2(b0b.y, b1b.y));
            sg_mma_hhf(dot1, w6, half2(b0b.z, b1b.z));
            sg_mma_hhf(dot1, w7, half2(b0b.w, b1b.w));
            if (valid_r) acc1 = fma(dot1, sc, fma(sxb, bi, acc1));
        }
    }

    threadgroup float sOut[4][128]; // 2 KB total
    sOut[sg_id][fn * 8u + fm] = acc0.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc0.y;
    sOut[sg_id][(8u + fn) * 8u + fm] = acc1.x;
    sOut[sg_id][(8u + fn + 1u) * 8u + fm] = acc1.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 8u) {
        uint lm = tid >> 3;
        uint ln = tid & 7u;
        if (n0 + ln < N) {
            out_f[uint64_t(mb + lm) * N + n0 + ln] =
                (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5b-2. Zero-Smem, Zero-Barrier 32-Row Register-AMX Q8_g64 GEMM (M = 2..8, N >= 1024)
//       4 SGs x 8 rows = 32 rows/TG, NO Split-K, direct global store!
//       Grid: (ceil(N / 32), 1, 1) x 128 threads
// ----------------------------------------------------------------------------
kernel void mg_qgemm_q8_amx32_m8(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint tg_id                 [[threadgroup_position_in_grid]], // ceil(N / 32)
    uint sg_id                 [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                   [[thread_index_in_simdgroup]])      // 0..31
{
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = tg_id * 32u + sg_id * 8u + fm;
    bool valid_r = (g_row < N);
    uint m0 = min(fn, M - 1u);
    uint m1 = min(fn + 1u, M - 1u);

    float2 acc = float2(0.0f);
    for (uint g = 0; g < ng; ++g) {
        mg_q8_reg_mma_group_1x8(x_h, W, S, B, g_row, valid_r, m0, m1, K, ku, ng, g, fm, fn, acc);
    }

    if (valid_r) {
        if (fn < M)      out_f[uint64_t(fn) * N + g_row] = acc.x;
        if (fn + 1u < M) out_f[uint64_t(fn + 1u) * N + g_row] = acc.y;
    }
}

// ----------------------------------------------------------------------------
// 5b-3. Zero-Smem, Zero-Barrier 32-Row Register-AMX Q8_g64 GEMM (M = 9..16, N >= 1024)
//       4 SGs x 8 rows = 32 rows/TG, NO Split-K, inline wp unpack, direct global store!
//       Grid: (ceil(N / 32), 1, 1) x 128 threads
// ----------------------------------------------------------------------------
kernel void mg_qgemm_q8_amx32_m16(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint tg_id                 [[threadgroup_position_in_grid]], // ceil(N / 32)
    uint sg_id                 [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                   [[thread_index_in_simdgroup]])      // 0..31
{
    uint ng = K >> 6;
    uint ku = K >> 2;
    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = tg_id * 32u + sg_id * 8u + fm;
    bool valid_r = (g_row < N);

    uint ma0 = min(fn, M - 1u);
    uint ma1 = min(fn + 1u, M - 1u);
    uint mb0 = min(8u + fn, M - 1u);
    uint mb1 = min(8u + fn + 1u, M - 1u);

    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    for (uint g = 0; g < ng; ++g) {
        uint kb = g * 64u + fm * 8u;
        uint4 wp = valid_r ? *(device const uint4*)(W + uint64_t(g_row) * ku + g * 16u + fn * 2u) : uint4(0);
        float sc = valid_r ? bf16_to_f32(S[uint64_t(g_row) * ng + g]) : 0.0f;
        float bi = valid_r ? bf16_to_f32(B[uint64_t(g_row) * ng + g]) : 0.0f;

        // Tile A (tokens 0..7)
        {
            device const half4* pa0 = (device const half4*)(x_h + uint64_t(ma0) * K + kb);
            device const half4* pa1 = (device const half4*)(x_h + uint64_t(ma1) * K + kb);
            half4 a0a = pa0[0], a0b = pa0[1], a1a = pa1[0], a1b = pa1[1];
            half4 sa0 = a0a + a0b, sa1 = a1a + a1b;
            float2 sxa = float2(float(sa0.x + sa0.y) + float(sa0.z + sa0.w),
                                float(sa1.x + sa1.y) + float(sa1.z + sa1.w));
            sxa += simd_shuffle_xor(sxa, 2);
            sxa += simd_shuffle_xor(sxa, 4);
            sxa += simd_shuffle_xor(sxa, 16);

            float2 dot0 = float2(0.0f);
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(a0a.x, a1a.x));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(a0a.y, a1a.y));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(a0a.z, a1a.z));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(a0a.w, a1a.w));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(a0b.x, a1b.x));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(a0b.y, a1b.y));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(a0b.z, a1b.z));
            sg_mma_hhf(dot0, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(a0b.w, a1b.w));
            if (valid_r) acc0 = fma(dot0, sc, fma(sxa, bi, acc0));
        }

        // Tile B (tokens 8..15) reusing uint4 wp inline!
        {
            device const half4* pb0 = (device const half4*)(x_h + uint64_t(mb0) * K + kb);
            device const half4* pb1 = (device const half4*)(x_h + uint64_t(mb1) * K + kb);
            half4 b0a = pb0[0], b0b = pb0[1], b1a = pb1[0], b1b = pb1[1];
            half4 sb0 = b0a + b0b, sb1 = b1a + b1b;
            float2 sxb = float2(float(sb0.x + sb0.y) + float(sb0.z + sb0.w),
                                float(sb1.x + sb1.y) + float(sb1.z + sb1.w));
            sxb += simd_shuffle_xor(sxb, 2);
            sxb += simd_shuffle_xor(sxb, 4);
            sxb += simd_shuffle_xor(sxb, 16);

            float2 dot1 = float2(0.0f);
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu), half2(b0a.x, b1a.x));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu), half2(b0a.y, b1a.y));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu), half2(b0a.z, b1a.z));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        ), half2(b0a.w, b1a.w));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu), half2(b0b.x, b1b.x));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu), half2(b0b.y, b1b.y));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu), half2(b0b.z, b1b.z));
            sg_mma_hhf(dot1, q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        ), half2(b0b.w, b1b.w));
            if (valid_r) acc1 = fma(dot1, sc, fma(sxb, bi, acc1));
        }
    }

    if (valid_r) {
        if (fn < M)           out_f[uint64_t(fn) * N + g_row] = acc0.x;
        if (fn + 1u < M)      out_f[uint64_t(fn + 1u) * N + g_row] = acc0.y;
        if (8u + fn < M)      out_f[uint64_t(8u + fn) * N + g_row] = acc1.x;
        if (8u + fn + 1u < M) out_f[uint64_t(8u + fn + 1u) * N + g_row] = acc1.y;
    }
}

// ----------------------------------------------------------------------------
// 5b-4. Hardware AMX simdgroup_half8x8 64x64 K=32 128T Q8 Prefill GEMM (M > 16)
//       8 KB union SRAM, takes half* x_h directly, direct store on interior tiles
//       Grid: (ceil(N / 64), ceil(M / 64), 1) x 128 threads
// ----------------------------------------------------------------------------
kernel void mg_qgemm_prefill_64x64_q8(
    device const half*   x_h   [[buffer(0)]], // [M, K] half
    device const uint*   W     [[buffer(1)]], // [N, K/4]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint2 tg_id                [[threadgroup_position_in_grid]], // (ceil(N/64), ceil(M/64))
    uint tid                   [[thread_index_in_threadgroup]],  // 0..127
    uint sg_id                 [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tg_id.x * 64u;
    uint m0 = tg_id.y * 64u;
    uint n_groups = K >> 6;
    uint w_stride = K >> 2;

    uint sg_m = sg_id >> 1; // 0..1 -> 32 tokens each
    uint sg_n = sg_id & 1u; // 0..1 -> 32 rows each

    threadgroup union {
        struct {
            half sA[64 * 32]; // 4 KB
            half sB[64 * 32]; // 4 KB
        } ab;
        float sC[64 * 32];    // 8 KB reused for left/right 32 cols on boundary tiles
    } smem;

    simdgroup_float8x8 C[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 1;          // 0..63
    uint c0 = (tid & 1u) * 16u; // 0 or 16
    uint gm_ld = min(m0 + r, M - 1u);
    device const half* x_row = x_h + uint64_t(gm_ld) * K;
    uint gn_ld = min(n0 + r, N - 1u);

    for (uint g = 0; g < n_groups; ++g) {
        float fsc = bf16_to_f32(S[uint64_t(gn_ld) * n_groups + g]);
        float fbi = bf16_to_f32(B[uint64_t(gn_ld) * n_groups + g]);
        for (uint half_g = 0; half_g < 2u; ++half_g) {
            uint kb = g * 64u + half_g * 32u;
            threadgroup half4* sa_dst = (threadgroup half4*)(smem.ab.sA + r * 32u + c0);
            device const half4* xa_src = (device const half4*)(x_row + kb + c0);
            sa_dst[0] = xa_src[0];
            sa_dst[1] = xa_src[1];
            sa_dst[2] = xa_src[2];
            sa_dst[3] = xa_src[3];

            uint4 p = *(device const uint4*)(W + uint64_t(gn_ld) * w_stride + ((kb + c0) >> 2));
            threadgroup half4* sb_dst = (threadgroup half4*)(smem.ab.sB + r * 32u + c0);
            sb_dst[0] = half4(fma(float4(as_type<uchar4>(p.x)), fsc, fbi));
            sb_dst[1] = half4(fma(float4(as_type<uchar4>(p.y)), fsc, fbi));
            sb_dst[2] = half4(fma(float4(as_type<uchar4>(p.z)), fsc, fbi));
            sb_dst[3] = half4(fma(float4(as_type<uchar4>(p.w)), fsc, fbi));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 A[4], Bm[4];
                for (uint i = 0; i < 4u; ++i)
                    simdgroup_load(A[i], smem.ab.sA + (sg_m * 32u + i * 8u) * 32u + kk, 32, ulong2(0), false);
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_load(Bm[j], smem.ab.sB + (sg_n * 32u + j * 8u) * 32u + kk, 32, ulong2(0), true);
                for (uint i = 0; i < 4u; ++i)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], Bm[j], C[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m0 + 64u <= M && n0 + 64u <= N) {
        for (uint i = 0; i < 4u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(C[i][j], out_f + uint64_t(m0 + sg_m * 32u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
        return;
    }

    for (uint half_n = 0; half_n < 2u; ++half_n) {
        if (sg_n == half_n) {
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(C[i][j], smem.sC + (sg_m * 32u + i * 8u) * 32u + j * 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_n * 32u;
        for (uint i = tid; i < 2048u; i += 128u) {
            uint lm = i >> 5;
            uint ln = i & 31u;
            uint gm = m0 + lm;
            uint gn = col_base + ln;
            if (gm < M && gn < N) {
                out_f[uint64_t(gm) * N + gn] = smem.sC[i];
            }
        }
        if (half_n == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 5c. Zero-Smem Register-AMX SplitK4 Q4_g64 GEMM (16-token M-tile for optional 4-bit DFlash2)
//     Grid: (ceil(N / 8), ceil(M / 16), 1) x 128 threads
// ----------------------------------------------------------------------------
kernel void mg_qgemm_q4_amx16(
    device const half*   x_h   [[buffer(0)]],
    device const uint*   W     [[buffer(1)]], // [N, K/8]
    device const ushort* S     [[buffer(2)]], // [N, K/64]
    device const ushort* B     [[buffer(3)]], // [N, K/64]
    device float*        out_f [[buffer(4)]], // [M, N] float
    constant uint&       N     [[buffer(5)]],
    constant uint&       K     [[buffer(6)]],
    constant uint&       M     [[buffer(7)]],
    uint2 tg_id                [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8u;
    uint mb = tg_id.y * 16u;
    uint m_cnt = min(16u, M - mb);
    uint ng = K >> 6;
    uint ku = K >> 3;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3u) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    bool valid_r = (g_row < N);

    uint ma0 = mb + min(fn, m_cnt - 1u);
    uint ma1 = mb + min(fn + 1u, m_cnt - 1u);
    uint mb0 = mb + min(8u + fn, m_cnt - 1u);
    uint mb1 = mb + min(8u + fn + 1u, m_cnt - 1u);

    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    for (uint g = g0; g < g1; ++g) {
        uint kb = g * 64u + fm * 8u;
        uint2 wp = valid_r ? *(device const uint2*)(W + uint64_t(g_row) * ku + g * 8u + fn) : uint2(0);
        half2 w0 = q4_pair_to_half2((wp.x      ) & 0xFu, (wp.y      ) & 0xFu);
        half2 w1 = q4_pair_to_half2((wp.x >>  4) & 0xFu, (wp.y >>  4) & 0xFu);
        half2 w2 = q4_pair_to_half2((wp.x >>  8) & 0xFu, (wp.y >>  8) & 0xFu);
        half2 w3 = q4_pair_to_half2((wp.x >> 12) & 0xFu, (wp.y >> 12) & 0xFu);
        half2 w4 = q4_pair_to_half2((wp.x >> 16) & 0xFu, (wp.y >> 16) & 0xFu);
        half2 w5 = q4_pair_to_half2((wp.x >> 20) & 0xFu, (wp.y >> 20) & 0xFu);
        half2 w6 = q4_pair_to_half2((wp.x >> 24) & 0xFu, (wp.y >> 24) & 0xFu);
        half2 w7 = q4_pair_to_half2((wp.x >> 28)       , (wp.y >> 28)       );

        device const half4* pa0 = (device const half4*)(x_h + uint64_t(ma0) * K + kb);
        device const half4* pa1 = (device const half4*)(x_h + uint64_t(ma1) * K + kb);
        half4 a0a = pa0[0], a0b = pa0[1], a1a = pa1[0], a1b = pa1[1];
        half4 sa0 = a0a + a0b, sa1 = a1a + a1b;
        float2 sxa = float2(float(sa0.x + sa0.y) + float(sa0.z + sa0.w),
                            float(sa1.x + sa1.y) + float(sa1.z + sa1.w));
        sxa += simd_shuffle_xor(sxa, 2); sxa += simd_shuffle_xor(sxa, 4); sxa += simd_shuffle_xor(sxa, 16);

        float2 dot0 = float2(0.0f);
        sg_mma_hhf(dot0, w0, half2(a0a.x, a1a.x)); sg_mma_hhf(dot0, w1, half2(a0a.y, a1a.y));
        sg_mma_hhf(dot0, w2, half2(a0a.z, a1a.z)); sg_mma_hhf(dot0, w3, half2(a0a.w, a1a.w));
        sg_mma_hhf(dot0, w4, half2(a0b.x, a1b.x)); sg_mma_hhf(dot0, w5, half2(a0b.y, a1b.y));
        sg_mma_hhf(dot0, w6, half2(a0b.z, a1b.z)); sg_mma_hhf(dot0, w7, half2(a0b.w, a1b.w));

        device const half4* pb0 = (device const half4*)(x_h + uint64_t(mb0) * K + kb);
        device const half4* pb1 = (device const half4*)(x_h + uint64_t(mb1) * K + kb);
        half4 b0a = pb0[0], b0b = pb0[1], b1a = pb1[0], b1b = pb1[1];
        half4 sb0 = b0a + b0b, sb1 = b1a + b1b;
        float2 sxb = float2(float(sb0.x + sb0.y) + float(sb0.z + sb0.w),
                            float(sb1.x + sb1.y) + float(sb1.z + sb1.w));
        sxb += simd_shuffle_xor(sxb, 2); sxb += simd_shuffle_xor(sxb, 4); sxb += simd_shuffle_xor(sxb, 16);

        float2 dot1 = float2(0.0f);
        sg_mma_hhf(dot1, w0, half2(b0a.x, b1a.x)); sg_mma_hhf(dot1, w1, half2(b0a.y, b1a.y));
        sg_mma_hhf(dot1, w2, half2(b0a.z, b1a.z)); sg_mma_hhf(dot1, w3, half2(b0a.w, b1a.w));
        sg_mma_hhf(dot1, w4, half2(b0b.x, b1b.x)); sg_mma_hhf(dot1, w5, half2(b0b.y, b1b.y));
        sg_mma_hhf(dot1, w6, half2(b0b.z, b1b.z)); sg_mma_hhf(dot1, w7, half2(b0b.w, b1b.w));

        if (valid_r) {
            float sc = bf16_to_f32(S[uint64_t(g_row) * ng + g]);
            float bi = bf16_to_f32(B[uint64_t(g_row) * ng + g]);
            acc0 = fma(dot0, sc, fma(sxa, bi, acc0));
            acc1 = fma(dot1, sc, fma(sxb, bi, acc1));
        }
    }

    threadgroup float sOut[4][128];
    sOut[sg_id][fn * 8u + fm] = acc0.x;
    sOut[sg_id][(fn + 1u) * 8u + fm] = acc0.y;
    sOut[sg_id][(8u + fn) * 8u + fm] = acc1.x;
    sOut[sg_id][(8u + fn + 1u) * 8u + fm] = acc1.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 8u) {
        uint lm = tid >> 3;
        uint ln = tid & 7u;
        if (n0 + ln < N) {
            out_f[uint64_t(mb + lm) * N + n0 + ln] =
                (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5d. BF16 Linear GEMM for DFlash 2 selector hidden_projection [256, 6656]
//     Grid: (ceil(N / 4), M, 1) x 128 threads
// ----------------------------------------------------------------------------
kernel void mg_bf16_gemm_smallm(
    device const half*   x_h    [[buffer(0)]], // [M, K] half
    device const ushort* w_bf16 [[buffer(1)]], // [N, K] bf16
    device float*        out_f  [[buffer(2)]], // [M, N] float
    constant uint&       N      [[buffer(3)]],
    constant uint&       K      [[buffer(4)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint row = tg_id.x * 4u + sg_id;
    uint m = tg_id.y;
    if (row >= N) return;

    device const half4*   xp = (device const half4*)(x_h + uint64_t(m) * K);
    device const ushort4* wp = (device const ushort4*)(w_bf16 + uint64_t(row) * K);
    uint k4 = K >> 2;
    float acc = 0.0f;
    for (uint i = lid; i < k4; i += 32u) {
        float4 xv = float4(xp[i]);
        ushort4 wq = wp[i];
        float4 wv = float4(bf16_to_f32(wq.x), bf16_to_f32(wq.y), bf16_to_f32(wq.z), bf16_to_f32(wq.w));
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    if (lid == 0) out_f[uint64_t(m) * N + row] = acc;
}

// ----------------------------------------------------------------------------
// 6. Target Model Weightless QK-Norm + qk_scale_factor + Optional NeoX RoPE + KV Store
//    Grid: (N_HEAD + N_KV, M, 1) x 128 threads (34 TGs per token)
//    tg_id.x < N_KV: K/V heads -> ring/linear KV cache [N_KV, cap, 128] half
//    tg_id.x >= N_KV: Q heads -> q_out [M, N_HEAD, 128] float (pre-scaled by qk_scale_factor!)
// ----------------------------------------------------------------------------
kernel void mg_qk_norm_rope_store(
    device const float* q_raw     [[buffer(0)]], // [M, 32 * 128]
    device const float* k_raw     [[buffer(1)]], // [M, 2 * 128]
    device const float* v_raw     [[buffer(2)]], // [M, 2 * 128]
    device float*       q_out     [[buffer(3)]], // [M, 32 * 128]
    device half*        kv_k      [[buffer(4)]], // [2, cap, 128] half
    device half*        kv_v      [[buffer(5)]], // [2, cap, 128] half
    constant uint&      pos0      [[buffer(6)]],
    constant uint&      cap       [[buffer(7)]],
    constant uint&      use_ring  [[buffer(8)]], // 1 for SWA ring, 0 for linear full
    constant float&     theta     [[buffer(9)]], // > 0 -> NeoX RoPE, == 0 -> NoPE
    constant float&     eps       [[buffer(10)]],
    constant float&     qk_scale  [[buffer(11)]], // 3.87
    constant uint&      n_kv      [[buffer(12)]], // 2
    constant uint&      n_q       [[buffer(13)]], // 32
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]], // 0..127
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    uint pos = pos0 + m;
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];

    if (tg_id.x < n_kv) {
        uint h = tg_id.x;
        uint kv_dim = n_kv * 128u;
        float kv = k_raw[uint64_t(m) * kv_dim + h * 128u + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float normed = kv * sg_buf[0];

        float ov = normed;
        if (theta > 0.0f) {
            s_buf[tid] = normed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float ang = float(pos) / pow(theta, float(2u * tid) / 128.0f);
                ov = s_buf[tid] * cos(ang) - s_buf[tid + 64u] * sin(ang);
            } else {
                uint i = tid - 64u;
                float ang = float(pos) / pow(theta, float(2u * i) / 128.0f);
                ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
            }
        }
        uint slot = use_ring ? (pos % cap) : pos;
        uint64_t dst = (uint64_t(h) * cap + slot) * 128u + tid;
        kv_k[dst] = half(ov);
        kv_v[dst] = half(v_raw[uint64_t(m) * kv_dim + h * 128u + tid]);
    } else {
        uint h = tg_id.x - n_kv;
        uint q_dim = n_q * 128u;
        float qv = q_raw[uint64_t(m) * q_dim + h * 128u + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps) * qk_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float normed = qv * sg_buf[0];

        float ov = normed;
        if (theta > 0.0f) {
            s_buf[tid] = normed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float ang = float(pos) / pow(theta, float(2u * tid) / 128.0f);
                ov = s_buf[tid] * cos(ang) - s_buf[tid + 64u] * sin(ang);
            } else {
                uint i = tid - 64u;
                float ang = float(pos) / pow(theta, float(2u * i) / 128.0f);
                ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
            }
        }
        q_out[uint64_t(m) * q_dim + h * 128u + tid] = ov;
    }
}

// ----------------------------------------------------------------------------
// 7a. Causal GQA Attention + Fused Sigmoid Gate (32 Q / 2 KV, HD=128)
//     Supports both SWA (window > 0, use_ring = 1) and Full Causal (window == 0, use_ring = 0)
//     Grid: (n_q, M, 1) x 128 threads (4 SGs/TG)
// ----------------------------------------------------------------------------
kernel void mg_gqa_attn_gated(
    device const float* q_in     [[buffer(0)]], // [M, n_q * 128]
    device const float* gate_in  [[buffer(1)]], // [M, n_q * 128]
    device const half*  kv_k     [[buffer(2)]], // [n_kv, cap, 128]
    device const half*  kv_v     [[buffer(3)]], // [n_kv, cap, 128]
    device half*        out_h    [[buffer(4)]], // [M, n_q * 128] half
    constant uint&      pos0     [[buffer(5)]],
    constant uint&      window   [[buffer(6)]], // 0 -> full causal, >0 -> sliding window
    constant uint&      cap      [[buffer(7)]],
    constant uint&      use_ring [[buffer(8)]],
    constant uint&      n_q      [[buffer(9)]],
    constant uint&      n_kv     [[buffer(10)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (n_q, M)
    uint tid                     [[thread_index_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint qh = tg_id.x, m = tg_id.y;
    uint gqa_ratio = n_q / n_kv;
    uint kvh = qh / gqa_ratio;
    uint q_dim = n_q * 128u;
    uint q_pos = pos0 + m;
    uint k_start = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint k_end = q_pos + 1u;

    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float4 q4 = (*(device const float4*)(q_in + uint64_t(m) * q_dim + qh * 128u + lid * 4u)) * scale;

    float4 o4 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    uint64_t kv_base = uint64_t(kvh) * cap * 128u;

    for (uint kp = k_start + sg_id; kp < k_end; kp += 4u) {
        uint slot = use_ring ? (kp % cap) : kp;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
        float4 k4 = float4(*(device const half4*)(kv_k + off));
        float score = simd_sum(dot(q4, k4));

        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;

        float4 v4 = float4(*(device const half4*)(kv_v + off));
        o4 = o4 * f + p * v4;
    }

    threadgroup float s_m[4], s_l[4], s_o[4][128];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 4u]) = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        float w = exp(s_m[s] - gm);
        gl += s_l[s] * w;
        go += s_o[s][tid] * w;
    }
    uint64_t out_idx = uint64_t(m) * q_dim + qh * 128u + tid;
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    float gval = fast_sigmoid(gate_in[out_idx]);
    out_h[out_idx] = half(val * gval);
}

// ----------------------------------------------------------------------------
// 7b. Split-KV Flash-Decoding GQA Attention (for long full-attention contexts!)
//     Stage 1 Grid: (n_q, n_splits, M) x 128 threads -> saturates all 48 M1 Ultra cores!
//     Stage 2 Grid: (n_q, M, 1) x 128 threads -> reduces splits + fuses sigmoid gate!
// ----------------------------------------------------------------------------
kernel void mg_gqa_splitkv_stage1(
    device const float* q_in     [[buffer(0)]], // [M, n_q * 128]
    device const half*  kv_k     [[buffer(1)]], // [n_kv, cap, 128]
    device const half*  kv_v     [[buffer(2)]], // [n_kv, cap, 128]
    device float*       part_o   [[buffer(3)]], // [M, n_q, n_splits, 128]
    device float*       part_ml  [[buffer(4)]], // [M, n_q, n_splits, 2]
    constant uint&      pos0     [[buffer(5)]],
    constant uint&      window   [[buffer(6)]],
    constant uint&      cap      [[buffer(7)]],
    constant uint&      use_ring [[buffer(8)]],
    constant uint&      n_q      [[buffer(9)]],
    constant uint&      n_kv     [[buffer(10)]],
    constant uint&      n_splits [[buffer(11)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]], // (n_q, n_splits, M)
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint qh = tg_id.x, sp = tg_id.y, m = tg_id.z;
    uint gqa_ratio = n_q / n_kv;
    uint kvh = qh / gqa_ratio;
    uint q_dim = n_q * 128u;
    uint q_pos = pos0 + m;
    uint k_start_all = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint k_end_all = q_pos + 1u;
    uint total_k = k_end_all - k_start_all;
    uint chunk = (total_k + n_splits - 1u) / n_splits;
    uint ks = k_start_all + sp * chunk;
    uint ke = min(ks + chunk, k_end_all);

    constexpr float scale = 0.08838834764831845f;
    float4 q4 = (*(device const float4*)(q_in + uint64_t(m) * q_dim + qh * 128u + lid * 4u)) * scale;

    float4 o4 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    uint64_t kv_base = uint64_t(kvh) * cap * 128u;

    for (uint kp = ks + sg_id; kp < ke; kp += 4u) {
        uint slot = use_ring ? (kp % cap) : kp;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
        float4 k4 = float4(*(device const half4*)(kv_k + off));
        float score = simd_sum(dot(q4, k4));
        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;
        float4 v4 = float4(*(device const half4*)(kv_v + off));
        o4 = o4 * f + p * v4;
    }

    threadgroup float s_m[4], s_l[4], s_o[4][128];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 4u]) = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float gl = 0.0f, go = 0.0f;
    if (gm > -1e30f) {
        for (uint s = 0; s < 4u; ++s) {
            if (s_m[s] > -1e30f) {
                float w = exp(s_m[s] - gm);
                gl += s_l[s] * w;
                go += s_o[s][tid] * w;
            }
        }
    }
    uint64_t p_idx = (uint64_t(m) * n_q + qh) * n_splits + sp;
    part_o[p_idx * 128u + tid] = go;
    if (tid == 0) {
        part_ml[p_idx * 2u + 0u] = gm;
        part_ml[p_idx * 2u + 1u] = gl;
    }
}

// ----------------------------------------------------------------------------
// 7b-2. GQA-Grouped Split-KV Stage 1 (shares 1 KV load across all 16 Q heads!)
//       Grid: (n_kv, n_splits, M) x 128 threads (4 SGs x up to 4 Q heads/SG)
//       Cuts KV DRAM reads by 16x across both 39 SWA (2048) & 13 Full layers!
//       Zero threadgroup memory, zero K-loop barriers; feeds mg_gqa_splitkv_reduce.
// ----------------------------------------------------------------------------
kernel void mg_gqa_splitkv_gqa_stage1(
    device const float* q_in     [[buffer(0)]], // [M, n_q * 128]
    device const half*  kv_k     [[buffer(1)]], // [n_kv, cap, 128]
    device const half*  kv_v     [[buffer(2)]], // [n_kv, cap, 128]
    device float*       part_o   [[buffer(3)]], // [M, n_q, n_splits, 128]
    device float*       part_ml  [[buffer(4)]], // [M, n_q, n_splits, 2]
    constant uint&      pos0     [[buffer(5)]],
    constant uint&      window   [[buffer(6)]],
    constant uint&      cap      [[buffer(7)]],
    constant uint&      use_ring [[buffer(8)]],
    constant uint&      n_q      [[buffer(9)]],
    constant uint&      n_kv     [[buffer(10)]],
    constant uint&      n_splits [[buffer(11)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]], // (n_kv, n_splits, M)
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint kvh = tg_id.x, sp = tg_id.y, m = tg_id.z;
    uint gqa_ratio = n_q / n_kv; // 16 for Muse-Glimmer (up to 16 supported)
    uint q_per_sg = (gqa_ratio + 3u) >> 2;
    uint qh_base = kvh * gqa_ratio + sg_id * q_per_sg;
    uint q_dim = n_q * 128u;
    uint q_pos = pos0 + m;
    uint k_start_all = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint k_end_all = q_pos + 1u;
    uint total_k = k_end_all - k_start_all;
    uint chunk = (total_k + n_splits - 1u) / n_splits;
    uint ks = k_start_all + sp * chunk;
    uint ke = min(ks + chunk, k_end_all);

    constexpr float scale = 0.08838834764831845f;
    float4 q4[4];
    float4 o4[4];
    float  m_sc[4];
    float  l_sm[4];
    uint   qh_lim = (kvh + 1u) * gqa_ratio;

    for (uint r = 0; r < 4u; ++r) {
        uint qh = qh_base + r;
        if (r < q_per_sg && qh < qh_lim) {
            q4[r] = (*(device const float4*)(q_in + uint64_t(m) * q_dim + qh * 128u + lid * 4u)) * scale;
        } else {
            q4[r] = float4(0.0f);
        }
        o4[r] = float4(0.0f);
        m_sc[r] = -3.4e38f;
        l_sm[r] = 0.0f;
    }

    uint64_t kv_base = uint64_t(kvh) * cap * 128u;
    for (uint kp = ks; kp < ke; ++kp) {
        uint slot = use_ring ? (kp % cap) : kp;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
        float4 k4 = float4(*(device const half4*)(kv_k + off));
        float4 v4 = float4(*(device const half4*)(kv_v + off));
        for (uint r = 0; r < q_per_sg; ++r) {
            uint qh = qh_base + r;
            if (qh < qh_lim) {
                float score = simd_sum(dot(q4[r], k4));
                float new_m = max(m_sc[r], score);
                float f = exp(m_sc[r] - new_m);
                float p = exp(score - new_m);
                m_sc[r] = new_m;
                l_sm[r] = l_sm[r] * f + p;
                o4[r] = o4[r] * f + p * v4;
            }
        }
    }

    for (uint r = 0; r < q_per_sg; ++r) {
        uint qh = qh_base + r;
        if (qh < qh_lim) {
            uint64_t p_idx = (uint64_t(m) * n_q + qh) * n_splits + sp;
            *(device float4*)(part_o + p_idx * 128u + lid * 4u) = o4[r];
            if (lid == 0u) {
                part_ml[p_idx * 2u + 0u] = m_sc[r];
                part_ml[p_idx * 2u + 1u] = l_sm[r];
            }
        }
    }
}

kernel void mg_gqa_splitkv_reduce(
    device const float* part_o   [[buffer(0)]],
    device const float* part_ml  [[buffer(1)]],
    device const float* gate_in  [[buffer(2)]],
    device half*        out_h    [[buffer(3)]],
    constant uint&      n_q      [[buffer(4)]],
    constant uint&      n_splits [[buffer(5)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (n_q, M)
    uint tid                     [[thread_index_in_threadgroup]])  // 0..127
{
    uint qh = tg_id.x, m = tg_id.y;
    uint64_t base_sp = (uint64_t(m) * n_q + qh) * n_splits;
    float gm = -3.4e38f;
    for (uint s = 0; s < n_splits; ++s) {
        float sm = part_ml[(base_sp + s) * 2u];
        gm = max(gm, sm);
    }
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < n_splits; ++s) {
        float sm = part_ml[(base_sp + s) * 2u];
        float sl = part_ml[(base_sp + s) * 2u + 1u];
        if (sl > 0.0f) {
            float w = exp(sm - gm);
            gl += sl * w;
            go += part_o[(base_sp + s) * 128u + tid] * w;
        }
    }
    uint64_t out_idx = uint64_t(m) * (n_q * 128u) + qh * 128u + tid;
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    out_h[out_idx] = half(val * fast_sigmoid(gate_in[out_idx]));
}

// ----------------------------------------------------------------------------
// 7c. Tiled Hardware AMX FlashAttention-2 Prefill GQA Attention (M >= 32, D=128)
//     Grid: (n_q, ceil(M / 16), 1) x 64 threads (2 SGs x 8 Q rows = 16 Q rows/TG)
//     15 KB total threadgroup memory (sQ 4KB + union{sKV, sO} 8KB + sS 2KB + sP 1KB)
//     Lazy register-resident O rescaling + exact causal & sliding-window + sigmoid gate!
// ----------------------------------------------------------------------------
kernel void mg_gqa_prefill_amx(
    device const float* q_in     [[buffer(0)]], // [M, n_q * 128]
    device const float* gate_in  [[buffer(1)]], // [M, n_q * 128]
    device const half*  kv_k     [[buffer(2)]], // [n_kv, cap, 128]
    device const half*  kv_v     [[buffer(3)]], // [n_kv, cap, 128]
    device half*        out_h    [[buffer(4)]], // [M, n_q * 128]
    constant uint&      pos0     [[buffer(5)]],
    constant uint&      window   [[buffer(6)]],
    constant uint&      cap      [[buffer(7)]],
    constant uint&      use_ring [[buffer(8)]],
    constant uint&      n_q      [[buffer(9)]],
    constant uint&      n_kv     [[buffer(10)]],
    constant uint&      M        [[buffer(11)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (n_q, ceil(M/16))
    uint tid                     [[thread_index_in_threadgroup]],  // 0..63
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint qh = tg_id.x;
    uint m_base = tg_id.y * 16u;
    if (m_base >= M) return;
    uint m_cnt = min(16u, M - m_base);
    uint gqa_ratio = n_q / n_kv;
    uint kvh = qh / gqa_ratio;
    uint q_dim = n_q * 128u;

    uint first_q_pos = pos0 + m_base;
    uint last_q_pos  = pos0 + m_base + m_cnt - 1u;
    uint k_min = (window > 0u && first_q_pos + 1u > window) ? (first_q_pos + 1u - window) : 0u;
    uint k_max = last_q_pos + 1u;

    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)

    threadgroup half sQ[16 * 128]; // 4 KB
    threadgroup union {
        half  sKV[32 * 128];       // 8 KB
        float sO[16 * 128];        // 8 KB
    } u;
    threadgroup float sS[2][8 * 32]; // 2 KB
    threadgroup half  sP[2][8 * 32]; // 1 KB

    // Coalesced load of pre-scaled Q[16, 128] into sQ (64 threads -> 16 rows x 4 groups of 32)
    {
        uint qr = tid >> 2;          // 0..15
        uint qc = (tid & 3u) * 32u;  // 0, 32, 64, 96
        uint gm = min(m_base + qr, M - 1u);
        device const float4* q_src = (device const float4*)(q_in + uint64_t(gm) * q_dim + qh * 128u + qc);
        threadgroup half4*   q_dst = (threadgroup half4*)(sQ + qr * 128u + qc);
        for (uint c = 0; c < 8u; ++c) {
            q_dst[c] = half4(q_src[c] * scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 O[16];
    for (uint j = 0; j < 16u; ++j) {
        O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_sc[8];
    float l_sm[8];
    for (uint r = 0; r < 8u; ++r) {
        m_sc[r] = -3.4e38f;
        l_sm[r] = 0.0f;
    }

    uint64_t kv_base = uint64_t(kvh) * cap * 128u;
    uint kv_r0 = tid >> 2;         // 0..15
    uint kv_c  = (tid & 3u) * 32u; // 0, 32, 64, 96

    for (uint k0 = k_min; k0 < k_max; k0 += 32u) {
        // 1. Load K[32, 128] into u.sKV
        for (uint h = 0; h < 2u; ++h) {
            uint kr = kv_r0 + h * 16u;
            uint kp = k0 + kr;
            threadgroup half4* dst = (threadgroup half4*)(u.sKV + kr * 128u + kv_c);
            if (kp < k_max) {
                uint slot = use_ring ? (kp % cap) : kp;
                device const half4* src = (device const half4*)(kv_k + kv_base + uint64_t(slot) * 128u + kv_c);
                for (uint c = 0; c < 8u; ++c) dst[c] = src[c];
            } else {
                for (uint c = 0; c < 8u; ++c) dst[c] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. AMX S = Q[8, 128] @ K^T[128, 32]
        simdgroup_float8x8 S[4];
        for (uint j = 0; j < 4u; ++j) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < 128u; d += 8u) {
            simdgroup_half8x8 qm;
            simdgroup_load(qm, sQ + (sg_id * 8u) * 128u + d, 128, ulong2(0), false);
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_half8x8 km;
                simdgroup_load(km, u.sKV + (j * 8u) * 128u + d, 128, ulong2(0), true);
                simdgroup_multiply_accumulate(S[j], qm, km, S[j]);
            }
        }
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(S[j], sS[sg_id] + j * 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Causal + sliding-window mask & online softmax (1 thread per K col lid=0..31)
        float alpha[8];
        bool any_rescale = false;
        uint kp_col = k0 + lid;
        for (uint r = 0; r < 8u; ++r) {
            uint gm = m_base + sg_id * 8u + r;
            uint q_pos = pos0 + gm;
            uint row_k_start = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
            bool valid = (gm < M) && (kp_col >= row_k_start) && (kp_col <= q_pos);
            float sc = valid ? sS[sg_id][r * 32u + lid] : -3.4e38f;
            float rmax = simd_max(sc);
            float old_m = m_sc[r];
            float new_m = max(old_m, rmax);
            float a = (old_m > -1e30f && new_m > old_m) ? exp(old_m - new_m) : 1.0f;
            if (a < 0.999999f) any_rescale = true;
            alpha[r] = a;
            float p = (valid && new_m > -1e30f) ? exp(sc - new_m) : 0.0f;
            float rsum = simd_sum(p);
            m_sc[r] = new_m;
            l_sm[r] = l_sm[r] * a + rsum;
            sP[sg_id][r * 32u + lid] = half(p);
        }

        // Lazy register-resident O rescaling (only on rare tiles where m_sc grows)
        if (any_rescale) {
            for (uint j = 0; j < 16u; ++j) {
                simdgroup_store(O[j], u.sO + (sg_id * 8u) * 128u + j * 8u, 128);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 8u; ++r) {
                float a = alpha[r];
                if (a < 0.999999f) {
                    *(threadgroup float4*)(u.sO + (sg_id * 8u + r) * 128u + lid * 4u) *= a;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0; j < 16u; ++j) {
                simdgroup_load(O[j], u.sO + (sg_id * 8u) * 128u + j * 8u, 128, ulong2(0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Load V[32, 128] into u.sKV
        for (uint h = 0; h < 2u; ++h) {
            uint kr = kv_r0 + h * 16u;
            uint kp = k0 + kr;
            threadgroup half4* dst = (threadgroup half4*)(u.sKV + kr * 128u + kv_c);
            if (kp < k_max) {
                uint slot = use_ring ? (kp % cap) : kp;
                device const half4* src = (device const half4*)(kv_v + kv_base + uint64_t(slot) * 128u + kv_c);
                for (uint c = 0; c < 8u; ++c) dst[c] = src[c];
            } else {
                for (uint c = 0; c < 8u; ++c) dst[c] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. AMX O += P[8, 32] @ V[32, 128]
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 pm;
            simdgroup_load(pm, sP[sg_id] + kk, 32, ulong2(0), false);
            for (uint j = 0; j < 16u; ++j) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, u.sKV + kk * 128u + j * 8u, 128, ulong2(0), false);
                simdgroup_multiply_accumulate(O[j], pm, vm, O[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalize + fused sigmoid gate -> out_h
    for (uint j = 0; j < 16u; ++j) {
        simdgroup_store(O[j], u.sO + (sg_id * 8u) * 128u + j * 8u, 128);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 8u; ++r) {
        uint gm = m_base + sg_id * 8u + r;
        if (gm < M) {
            float inv_l = (l_sm[r] > 0.0f) ? (1.0f / l_sm[r]) : 0.0f;
            float4 ov = (*(threadgroup float4*)(u.sO + (sg_id * 8u + r) * 128u + lid * 4u)) * inv_l;
            uint64_t out_off = uint64_t(gm) * q_dim + qh * 128u + lid * 4u;
            float4 gv = *(device const float4*)(gate_in + out_off);
            float4 sig = float4(fast_sigmoid(gv.x), fast_sigmoid(gv.y), fast_sigmoid(gv.z), fast_sigmoid(gv.w));
            *(device half4*)(out_h + out_off) = half4(ov * sig);
        }
    }
}

// ----------------------------------------------------------------------------
// 7d. DFlash 2 Speculative Tree Kernels (M <= 16 nodes, zero extra GEMM cost!)
//     - mg_qk_norm_rope_store_tree: RoPE at pos0 + tree_depths[m], stores KV at slot pos0 + m
//     - mg_gqa_attn_gated_tree: prefix [k_start..pos0) + masked tree nodes [pos0..pos0+M-1]
//     - mg_gqa_splitkv_stage1_tree: Split-KV long-context version with tree ancestor mask
//     - mg_compact_kv_layer / mg_compact_taps: compact accepted tree branch to contiguous slots
// ----------------------------------------------------------------------------
kernel void mg_qk_norm_rope_store_tree(
    device const float* q_raw       [[buffer(0)]],
    device const float* k_raw       [[buffer(1)]],
    device const float* v_raw       [[buffer(2)]],
    device float*       q_out       [[buffer(3)]],
    device half*        kv_k        [[buffer(4)]],
    device half*        kv_v        [[buffer(5)]],
    constant uint&      pos0        [[buffer(6)]],
    constant uint&      cap         [[buffer(7)]],
    constant uint&      use_ring    [[buffer(8)]],
    constant float&     theta       [[buffer(9)]],
    constant float&     eps         [[buffer(10)]],
    constant float&     qk_scale    [[buffer(11)]],
    constant uint&      n_kv        [[buffer(12)]],
    constant uint&      n_q         [[buffer(13)]],
    constant uint*      tree_depths [[buffer(14)]], // [M] depth offsets (0..M-1)
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    uint rope_pos = pos0 + tree_depths[m];
    uint store_pos = pos0 + m;
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];

    if (tg_id.x < n_kv) {
        uint h = tg_id.x;
        uint kv_dim = n_kv * 128u;
        float kv = k_raw[uint64_t(m) * kv_dim + h * 128u + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float normed = kv * sg_buf[0];

        float ov = normed;
        if (theta > 0.0f) {
            s_buf[tid] = normed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float ang = float(rope_pos) / pow(theta, float(2u * tid) / 128.0f);
                ov = s_buf[tid] * cos(ang) - s_buf[tid + 64u] * sin(ang);
            } else {
                uint i = tid - 64u;
                float ang = float(rope_pos) / pow(theta, float(2u * i) / 128.0f);
                ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
            }
        }
        uint slot = use_ring ? (store_pos % cap) : store_pos;
        uint64_t dst = (uint64_t(h) * cap + slot) * 128u + tid;
        kv_k[dst] = half(ov);
        kv_v[dst] = half(v_raw[uint64_t(m) * kv_dim + h * 128u + tid]);
    } else {
        uint h = tg_id.x - n_kv;
        uint q_dim = n_q * 128u;
        float qv = q_raw[uint64_t(m) * q_dim + h * 128u + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps) * qk_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float normed = qv * sg_buf[0];

        float ov = normed;
        if (theta > 0.0f) {
            s_buf[tid] = normed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float ang = float(rope_pos) / pow(theta, float(2u * tid) / 128.0f);
                ov = s_buf[tid] * cos(ang) - s_buf[tid + 64u] * sin(ang);
            } else {
                uint i = tid - 64u;
                float ang = float(rope_pos) / pow(theta, float(2u * i) / 128.0f);
                ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
            }
        }
        q_out[uint64_t(m) * q_dim + h * 128u + tid] = ov;
    }
}

kernel void mg_gqa_attn_gated_tree(
    device const float* q_in        [[buffer(0)]],
    device const float* gate_in     [[buffer(1)]],
    device const half*  kv_k        [[buffer(2)]],
    device const half*  kv_v        [[buffer(3)]],
    device half*        out_h       [[buffer(4)]],
    constant uint&      pos0        [[buffer(5)]],
    constant uint&      window      [[buffer(6)]],
    constant uint&      cap         [[buffer(7)]],
    constant uint&      use_ring    [[buffer(8)]],
    constant uint&      n_q         [[buffer(9)]],
    constant uint&      n_kv        [[buffer(10)]],
    constant uint&      M           [[buffer(11)]],
    constant uint*      tree_masks  [[buffer(12)]], // [M] ancestor bitmask over 0..M-1
    constant uint*      tree_depths [[buffer(13)]], // [M] depth offsets
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint qh = tg_id.x, m = tg_id.y;
    uint gqa_ratio = n_q / n_kv;
    uint kvh = qh / gqa_ratio;
    uint q_dim = n_q * 128u;
    uint q_pos = pos0 + tree_depths[m];
    uint k_start = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint mask = tree_masks[m];

    constexpr float scale = 0.08838834764831845f;
    float4 q4 = (*(device const float4*)(q_in + uint64_t(m) * q_dim + qh * 128u + lid * 4u)) * scale;

    float4 o4 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    uint64_t kv_base = uint64_t(kvh) * cap * 128u;

    // 1. Prefix tokens [k_start .. pos0)
    for (uint kp = k_start + sg_id; kp < pos0; kp += 4u) {
        uint slot = use_ring ? (kp % cap) : kp;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
        float4 k4 = float4(*(device const half4*)(kv_k + off));
        float score = simd_sum(dot(q4, k4));
        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;
        float4 v4 = float4(*(device const half4*)(kv_v + off));
        o4 = o4 * f + p * v4;
    }

    // 2. Active tree ancestors in [0 .. M-1]
    for (uint j = sg_id; j < M; j += 4u) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint kp = pos0 + j;
        uint slot = use_ring ? (kp % cap) : kp;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
        float4 k4 = float4(*(device const half4*)(kv_k + off));
        float score = simd_sum(dot(q4, k4));
        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;
        float4 v4 = float4(*(device const half4*)(kv_v + off));
        o4 = o4 * f + p * v4;
    }

    threadgroup float s_m[4], s_l[4], s_o[4][128];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 4u]) = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float gl = 0.0f, go = 0.0f;
    if (gm > -1e30f) {
        for (uint s = 0; s < 4u; ++s) {
            if (s_m[s] > -1e30f) {
                float w = exp(s_m[s] - gm);
                gl += s_l[s] * w;
                go += s_o[s][tid] * w;
            }
        }
    }
    uint64_t out_idx = uint64_t(m) * q_dim + qh * 128u + tid;
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    out_h[out_idx] = half(val * fast_sigmoid(gate_in[out_idx]));
}

kernel void mg_gqa_splitkv_stage1_tree(
    device const float* q_in        [[buffer(0)]],
    device const half*  kv_k        [[buffer(1)]],
    device const half*  kv_v        [[buffer(2)]],
    device float*       part_o      [[buffer(3)]],
    device float*       part_ml     [[buffer(4)]],
    constant uint&      pos0        [[buffer(5)]],
    constant uint&      window      [[buffer(6)]],
    constant uint&      cap         [[buffer(7)]],
    constant uint&      use_ring    [[buffer(8)]],
    constant uint&      n_q         [[buffer(9)]],
    constant uint&      n_kv        [[buffer(10)]],
    constant uint&      n_splits    [[buffer(11)]],
    constant uint&      M           [[buffer(12)]],
    constant uint*      tree_masks  [[buffer(13)]],
    constant uint*      tree_depths [[buffer(14)]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint qh = tg_id.x, sp = tg_id.y, m = tg_id.z;
    uint gqa_ratio = n_q / n_kv;
    uint kvh = qh / gqa_ratio;
    uint q_dim = n_q * 128u;
    uint q_pos = pos0 + tree_depths[m];
    uint k_start_all = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint total_k = (pos0 > k_start_all) ? (pos0 - k_start_all) : 0u;
    uint chunk = (total_k + n_splits - 1u) / n_splits;
    uint ks = k_start_all + sp * chunk;
    uint ke = min(ks + chunk, pos0);

    constexpr float scale = 0.08838834764831845f;
    float4 q4 = (*(device const float4*)(q_in + uint64_t(m) * q_dim + qh * 128u + lid * 4u)) * scale;

    float4 o4 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    uint64_t kv_base = uint64_t(kvh) * cap * 128u;

    for (uint kp = ks + sg_id; kp < ke; kp += 4u) {
        uint slot = use_ring ? (kp % cap) : kp;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
        float4 k4 = float4(*(device const half4*)(kv_k + off));
        float score = simd_sum(dot(q4, k4));
        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;
        float4 v4 = float4(*(device const half4*)(kv_v + off));
        o4 = o4 * f + p * v4;
    }

    if (sp + 1u == n_splits) {
        uint mask = tree_masks[m];
        for (uint j = sg_id; j < M; j += 4u) {
            if (((mask >> j) & 1u) == 0u) continue;
            uint kp = pos0 + j;
            uint slot = use_ring ? (kp % cap) : kp;
            uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
            float4 k4 = float4(*(device const half4*)(kv_k + off));
            float score = simd_sum(dot(q4, k4));
            float new_m = max(m_score, score);
            float f = exp(m_score - new_m);
            float p = exp(score - new_m);
            m_score = new_m;
            l_sum = l_sum * f + p;
            float4 v4 = float4(*(device const half4*)(kv_v + off));
            o4 = o4 * f + p * v4;
        }
    }

    threadgroup float s_m[4], s_l[4], s_o[4][128];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 4u]) = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float gl = 0.0f, go = 0.0f;
    if (gm > -1e30f) {
        for (uint s = 0; s < 4u; ++s) {
            if (s_m[s] > -1e30f) {
                float w = exp(s_m[s] - gm);
                gl += s_l[s] * w;
                go += s_o[s][tid] * w;
            }
        }
    }
    uint64_t p_idx = (uint64_t(m) * n_q + qh) * n_splits + sp;
    part_o[p_idx * 128u + tid] = go;
    if (tid == 0) {
        part_ml[p_idx * 2u + 0u] = gm;
        part_ml[p_idx * 2u + 1u] = gl;
    }
}

// Compact accepted non-contiguous tree KV slots (src_idx[k] >= k, ascending) into contiguous pos0 + k
kernel void mg_compact_kv_layer(
    device half*    kv_k     [[buffer(0)]],
    device half*    kv_v     [[buffer(1)]],
    constant uint&  pos0     [[buffer(2)]],
    constant uint&  cap      [[buffer(3)]],
    constant uint&  use_ring [[buffer(4)]],
    constant uint&  n_acc    [[buffer(5)]],
    constant uint*  src_idx  [[buffer(6)]], // [n_acc], strictly increasing, src_idx[k] >= k
    uint tg_id               [[threadgroup_position_in_grid]], // 0..n_kv-1
    uint tid                 [[thread_index_in_threadgroup]])  // 0..127
{
    uint64_t kv_base = uint64_t(tg_id) * cap * 128u;
    for (uint k = 1u; k < n_acc; ++k) {
        uint s = src_idx[k];
        if (s == k) continue;
        uint src_slot = use_ring ? ((pos0 + s) % cap) : (pos0 + s);
        uint dst_slot = use_ring ? ((pos0 + k) % cap) : (pos0 + k);
        kv_k[kv_base + uint64_t(dst_slot) * 128u + tid] = kv_k[kv_base + uint64_t(src_slot) * 128u + tid];
        kv_v[kv_base + uint64_t(dst_slot) * 128u + tid] = kv_v[kv_base + uint64_t(src_slot) * 128u + tid];
    }
}

// Compact accepted non-contiguous DFlash2 tap rows [M, 5*H] half in-place (src_idx[k] >= k)
kernel void mg_compact_taps(
    device half*    taps    [[buffer(0)]],
    constant uint&  stride  [[buffer(1)]], // 5 * H
    constant uint&  n_acc   [[buffer(2)]],
    constant uint*  src_idx [[buffer(3)]],
    uint tid                [[thread_position_in_grid]])
{
    if (tid >= stride) return;
    for (uint k = 1u; k < n_acc; ++k) {
        uint s = src_idx[k];
        if (s == k) continue;
        taps[uint64_t(k) * stride + tid] = taps[uint64_t(s) * stride + tid];
    }
}

// ----------------------------------------------------------------------------
// 8. SwiGLU -> FP16
// ----------------------------------------------------------------------------
kernel void mg_swiglu_f16(
    device const float* gate  [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    device half*        out_h [[buffer(2)]],
    constant uint&      total [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]])
{
    if (tid >= total) return;
    out_h[tid] = half(fast_silu(gate[tid]) * up[tid]);
}

// ----------------------------------------------------------------------------
// 9. LM Head Q8_g64 with Output Multiplier + Tanh Softcap + Inline Block Argmax!
//    - For M == 1: bandwidth-saturated 4-row/TG GEMV with inline argmax (ZERO wasted compute)
//    - For M = 2..16: Zero-Smem Register-AMX32 (32 rows/TG, reads W ONCE for up to 16 tokens!)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// 9. LM Head Q8_g64 with Output Multiplier + Tanh Softcap + Inline Block Argmax!
//    - For M == 1: 64t (2 SGs x 4 rows = 8 rows/TG), uint4 16-byte loads, FP32 acc
//      Grid: (ceil(V / 8), 1, 1) x 64 threads
//    - For M = 2..16: Zero-Smem Register-AMX32 (32 rows/TG, inline wp unpack, 512B smem)
// ----------------------------------------------------------------------------
kernel void mg_lm_head_m1_q8(
    device const half*   x_h       [[buffer(0)]], // [H] half
    device const uint*   W         [[buffer(1)]], // [V, H/4]
    device const ushort* S         [[buffer(2)]], // [V, H/64]
    device const ushort* B         [[buffer(3)]], // [V, H/64]
    device float*        logits    [[buffer(4)]], // [V] float (written if save_logits != 0)
    device float*        blk_val   [[buffer(5)]], // [n_blks]
    device uint*         blk_idx   [[buffer(6)]], // [n_blks]
    constant uint&       V         [[buffer(7)]],
    constant uint&       H         [[buffer(8)]],
    constant float&      out_mult  [[buffer(9)]],
    constant float&      softcap   [[buffer(10)]],
    constant uint&       save_lg   [[buffer(11)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // ceil(V / 8)
    uint sg_id                     [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                       [[thread_index_in_simdgroup]])      // 0..31
{
    uint row0 = (tg_id * 2u + sg_id) * 4u;
    uint ng = H >> 6;
    uint ku = H >> 2;
    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3u; // 0..3

    float best_v = -3.4e38f;
    uint  best_i = 0xFFFFFFFFu;

    if (row0 < V) {
        uint r0 = row0;
        uint r1 = min(row0 + 1u, V - 1u);
        uint r2 = min(row0 + 2u, V - 1u);
        uint r3 = min(row0 + 3u, V - 1u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint g = g_sub; g < ng; g += 8u) {
            uint kb = g * 64u + w_sub * 16u;
            device const half4* xp = (device const half4*)(x_h + kb);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint wc = kb >> 2;

            #define MG_LM_F4(ACC, R) { \
                uint4 p = *(device const uint4*)(W + uint64_t(R) * ku + wc); \
                uint64_t so = uint64_t(R) * ng + g; \
                float4 m = fma(x0, float4(as_type<uchar4>(p.x)), \
                           fma(x1, float4(as_type<uchar4>(p.y)), \
                           fma(x2, float4(as_type<uchar4>(p.z)), \
                               x3 * float4(as_type<uchar4>(p.w))))); \
                ACC = fma(bf16_to_f32(S[so]), (m.x + m.y) + (m.z + m.w), \
                      fma(bf16_to_f32(B[so]), sx, ACC)); \
            }
            MG_LM_F4(a0, r0);
            MG_LM_F4(a1, r1);
            MG_LM_F4(a2, r2);
            MG_LM_F4(a3, r3);
            #undef MG_LM_F4
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (lid == 0) {
            float vals[4] = { a0, a1, a2, a3 };
            for (uint i = 0; i < 4u && (row0 + i) < V; ++i) {
                float lg = apply_softcap(vals[i], out_mult, softcap);
                if (save_lg) logits[row0 + i] = lg;
                if (lg > best_v || (lg == best_v && (row0 + i) < best_i)) {
                    best_v = lg;
                    best_i = row0 + i;
                }
            }
        }
    }

    threadgroup float sv[2];
    threadgroup uint  si[2];
    if (lid == 0) { sv[sg_id] = best_v; si[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0 && lid == 0) {
        if (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) {
            blk_val[tg_id] = sv[1];
            blk_idx[tg_id] = si[1];
        } else {
            blk_val[tg_id] = sv[0];
            blk_idx[tg_id] = si[0];
        }
    }
}

// Batched M=1..16 Register-AMX32 LM Head (4 SGs x 8 rows = 32 rows/TG, inline wp unpack, 512B smem!)
// Grid: (ceil(V / 32), 1, 1) x 128 threads
kernel void mg_lm_head_smallm_q8(
    device const half*   x_h       [[buffer(0)]], // [M, H] half
    device const uint*   W         [[buffer(1)]], // [V, H/4]
    device const ushort* S         [[buffer(2)]], // [V, H/64]
    device const ushort* B         [[buffer(3)]], // [V, H/64]
    device float*        logits    [[buffer(4)]], // [M, V] float (written if save_lg != 0)
    device float*        blk_val   [[buffer(5)]], // [M, n_blks]
    device uint*         blk_idx   [[buffer(6)]], // [M, n_blks]
    constant uint&       V         [[buffer(7)]],
    constant uint&       H         [[buffer(8)]],
    constant uint&       M         [[buffer(9)]], // 1..16
    constant float&      out_mult  [[buffer(10)]],
    constant float&      softcap   [[buffer(11)]],
    constant uint&       save_lg   [[buffer(12)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // ceil(V / 32)
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint v0 = tg_id * 32u + sg_id * 8u;
    uint ng = H >> 6;
    uint ku = H >> 2;
    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = v0 + fm;
    bool valid_r = (g_row < V);

    uint ma0 = min(fn, M - 1u);
    uint ma1 = min(fn + 1u, M - 1u);
    bool do_hi = (M > 8u);
    uint mb0 = min(8u + fn, M - 1u);
    uint mb1 = min(8u + fn + 1u, M - 1u);

    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    for (uint g = 0; g < ng; ++g) {
        uint kb = g * 64u + fm * 8u;
        uint4 wp = valid_r ? *(device const uint4*)(W + uint64_t(g_row) * ku + g * 16u + fn * 2u) : uint4(0);
        float sc = valid_r ? bf16_to_f32(S[uint64_t(g_row) * ng + g]) : 0.0f;
        float bi = valid_r ? bf16_to_f32(B[uint64_t(g_row) * ng + g]) : 0.0f;
        half2 w0 = q8_pair_to_half2((wp.x      ) & 0xFFu, (wp.z      ) & 0xFFu);
        half2 w1 = q8_pair_to_half2((wp.x >>  8) & 0xFFu, (wp.z >>  8) & 0xFFu);
        half2 w2 = q8_pair_to_half2((wp.x >> 16) & 0xFFu, (wp.z >> 16) & 0xFFu);
        half2 w3 = q8_pair_to_half2((wp.x >> 24)        , (wp.z >> 24)        );
        half2 w4 = q8_pair_to_half2((wp.y      ) & 0xFFu, (wp.w      ) & 0xFFu);
        half2 w5 = q8_pair_to_half2((wp.y >>  8) & 0xFFu, (wp.w >>  8) & 0xFFu);
        half2 w6 = q8_pair_to_half2((wp.y >> 16) & 0xFFu, (wp.w >> 16) & 0xFFu);
        half2 w7 = q8_pair_to_half2((wp.y >> 24)        , (wp.w >> 24)        );

        {
            device const half4* pa0 = (device const half4*)(x_h + uint64_t(ma0) * H + kb);
            device const half4* pa1 = (device const half4*)(x_h + uint64_t(ma1) * H + kb);
            half4 a0a = pa0[0], a0b = pa0[1], a1a = pa1[0], a1b = pa1[1];
            half4 sa0 = a0a + a0b, sa1 = a1a + a1b;
            float2 sxa = float2(float(sa0.x + sa0.y) + float(sa0.z + sa0.w),
                                float(sa1.x + sa1.y) + float(sa1.z + sa1.w));
            sxa += simd_shuffle_xor(sxa, 2); sxa += simd_shuffle_xor(sxa, 4); sxa += simd_shuffle_xor(sxa, 16);

            float2 dot0 = float2(0.0f);
            sg_mma_hhf(dot0, w0, half2(a0a.x, a1a.x));
            sg_mma_hhf(dot0, w1, half2(a0a.y, a1a.y));
            sg_mma_hhf(dot0, w2, half2(a0a.z, a1a.z));
            sg_mma_hhf(dot0, w3, half2(a0a.w, a1a.w));
            sg_mma_hhf(dot0, w4, half2(a0b.x, a1b.x));
            sg_mma_hhf(dot0, w5, half2(a0b.y, a1b.y));
            sg_mma_hhf(dot0, w6, half2(a0b.z, a1b.z));
            sg_mma_hhf(dot0, w7, half2(a0b.w, a1b.w));
            if (valid_r) acc0 = fma(dot0, sc, fma(sxa, bi, acc0));
        }

        if (do_hi) {
            device const half4* pb0 = (device const half4*)(x_h + uint64_t(mb0) * H + kb);
            device const half4* pb1 = (device const half4*)(x_h + uint64_t(mb1) * H + kb);
            half4 b0a = pb0[0], b0b = pb0[1], b1a = pb1[0], b1b = pb1[1];
            half4 sb0 = b0a + b0b, sb1 = b1a + b1b;
            float2 sxb = float2(float(sb0.x + sb0.y) + float(sb0.z + sb0.w),
                                float(sb1.x + sb1.y) + float(sb1.z + sb1.w));
            sxb += simd_shuffle_xor(sxb, 2); sxb += simd_shuffle_xor(sxb, 4); sxb += simd_shuffle_xor(sxb, 16);

            float2 dot1 = float2(0.0f);
            sg_mma_hhf(dot1, w0, half2(b0a.x, b1a.x));
            sg_mma_hhf(dot1, w1, half2(b0a.y, b1a.y));
            sg_mma_hhf(dot1, w2, half2(b0a.z, b1a.z));
            sg_mma_hhf(dot1, w3, half2(b0a.w, b1a.w));
            sg_mma_hhf(dot1, w4, half2(b0b.x, b1b.x));
            sg_mma_hhf(dot1, w5, half2(b0b.y, b1b.y));
            sg_mma_hhf(dot1, w6, half2(b0b.z, b1b.z));
            sg_mma_hhf(dot1, w7, half2(b0b.w, b1b.w));
            if (valid_r) acc1 = fma(dot1, sc, fma(sxb, bi, acc1));
        }
    }

    float l0x = valid_r ? apply_softcap(acc0.x, out_mult, softcap) : -3.4e38f;
    float l0y = valid_r ? apply_softcap(acc0.y, out_mult, softcap) : -3.4e38f;
    float l1x = (do_hi && valid_r) ? apply_softcap(acc1.x, out_mult, softcap) : -3.4e38f;
    float l1y = (do_hi && valid_r) ? apply_softcap(acc1.y, out_mult, softcap) : -3.4e38f;

    if (save_lg && valid_r) {
        if (fn < M)           logits[uint64_t(fn) * V + g_row] = l0x;
        if (fn + 1u < M)      logits[uint64_t(fn + 1u) * V + g_row] = l0y;
        if (8u + fn < M)      logits[uint64_t(8u + fn) * V + g_row] = l1x;
        if (8u + fn + 1u < M) logits[uint64_t(8u + fn + 1u) * V + g_row] = l1y;
    }

    // Reduce max over the 8 rows (fm = lane XOR masks 2, 4, 16) in registers!
    uint r_idx = valid_r ? g_row : 0xFFFFFFFFu;
    float mx0 = l0x, mx1 = l0y, mx2 = l1x, mx3 = l1y;
    uint  mi0 = r_idx, mi1 = r_idx, mi2 = r_idx, mi3 = r_idx;
    const uint masks[3] = {2u, 4u, 16u};
    for (uint k = 0; k < 3u; ++k) {
        float ov0 = simd_shuffle_xor(mx0, masks[k]); uint oi0 = simd_shuffle_xor(mi0, masks[k]);
        if (ov0 > mx0 || (ov0 == mx0 && oi0 < mi0)) { mx0 = ov0; mi0 = oi0; }
        float ov1 = simd_shuffle_xor(mx1, masks[k]); uint oi1 = simd_shuffle_xor(mi1, masks[k]);
        if (ov1 > mx1 || (ov1 == mx1 && oi1 < mi1)) { mx1 = ov1; mi1 = oi1; }
        if (do_hi) {
            float ov2 = simd_shuffle_xor(mx2, masks[k]); uint oi2 = simd_shuffle_xor(mi2, masks[k]);
            if (ov2 > mx2 || (ov2 == mx2 && oi2 < mi2)) { mx2 = ov2; mi2 = oi2; }
            float ov3 = simd_shuffle_xor(mx3, masks[k]); uint oi3 = simd_shuffle_xor(mi3, masks[k]);
            if (ov3 > mx3 || (ov3 == mx3 && oi3 < mi3)) { mx3 = ov3; mi3 = oi3; }
        }
    }

    threadgroup float sv[4][16];
    threadgroup uint  si[4][16];
    if (fm == 0u) {
        sv[sg_id][fn]     = mx0; si[sg_id][fn]     = mi0;
        sv[sg_id][fn + 1] = mx1; si[sg_id][fn + 1] = mi1;
        if (do_hi) {
            sv[sg_id][8u + fn]     = mx2; si[sg_id][8u + fn]     = mi2;
            sv[sg_id][8u + fn + 1] = mx3; si[sg_id][8u + fn + 1] = mi3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M) {
        float bv = sv[0][tid]; uint bi = si[0][tid];
        for (uint s = 1u; s < 4u; ++s) {
            float ov = sv[s][tid]; uint oi = si[s][tid];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        uint n_blks = (V + 31u) >> 5;
        blk_val[uint64_t(tid) * n_blks + tg_id] = bv;
        blk_idx[uint64_t(tid) * n_blks + tg_id] = bi;
    }
}

// Stage 2 Argmax across blocks: Grid (M, 1, 1) x 256 threads -> out_tok[M]
kernel void mg_argmax_reduce(
    device const float* blk_val [[buffer(0)]], // [M, n_blks]
    device const uint*  blk_idx [[buffer(1)]], // [M, n_blks]
    device uint*        out_tok [[buffer(2)]], // [M]
    constant uint&      n_blks  [[buffer(3)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint64_t row = uint64_t(m) * n_blks;
    float bv = -3.4e38f;
    uint  bi = 0u;
    for (uint i = tid; i < n_blks; i += 256u) {
        float v = blk_val[row + i];
        uint idx = blk_idx[row + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    float sm = simd_max(bv);
    uint sc = (bv == sm) ? bi : 0xFFFFFFFFu;
    uint si = simd_min(sc);

    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    if (lid == 0) { s_v[sg_id] = sm; s_i[sg_id] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float v = (lid < 8u) ? s_v[lid] : -3.4e38f;
        uint  i = (lid < 8u) ? s_i[lid] : 0xFFFFFFFFu;
        float gm = simd_max(v);
        uint gc = (v == gm) ? i : 0xFFFFFFFFu;
        uint gi = simd_min(gc);
        if (lid == 0) out_tok[m] = gi;
    }
}

// ----------------------------------------------------------------------------
// 10. Top-16 Extraction for DFlash 2 Candidate Selector (exact 2-stage GPU reduction)
// ----------------------------------------------------------------------------
kernel void mg_topk16_stage1(
    device const float* logits [[buffer(0)]], // [M, V]
    device float*       c_val  [[buffer(1)]], // [M, 256 * 16]
    device uint*        c_idx  [[buffer(2)]], // [M, 256 * 16]
    constant uint&      V      [[buffer(3)]],
    uint2 tg_id                [[threadgroup_position_in_grid]], // (256, M)
    uint tid                   [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint blk = tg_id.x, m = tg_id.y;
    uint chunk = (V + 255u) / 256u;
    uint s0 = blk * chunk;
    uint s1 = min(s0 + chunk, V);
    device const float* row = logits + uint64_t(m) * V;

    // Each thread keeps its own top-16 across its strided slice -> wait: simpler & fast!
    // Each TG extracts 16 maxima iteratively using shared-memory mask?
    // Even faster: 256 threads scan ~800 elems (~3 elems/thread!) into local top-2 or shared reduction 16 rounds!
    // 16 rounds of 256-thread max over ~3 elements = 0.03 ms total!
    float loc_v[4];
    uint  loc_i[4];
    uint cnt = 0u;
    for (uint i = s0 + tid; i < s1 && cnt < 4u; i += 256u) {
        loc_v[cnt] = row[i];
        loc_i[cnt] = i;
        cnt++;
    }
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    uint64_t out_base = (uint64_t(m) * 256u + blk) * 16u;

    for (uint k = 0; k < 16u; ++k) {
        float bv = -3.4e38f;
        uint  bi = 0xFFFFFFFFu;
        uint  bj = 4u;
        for (uint j = 0; j < cnt; ++j) {
            if (loc_v[j] > bv) { bv = loc_v[j]; bi = loc_i[j]; bj = j; }
        }
        float sm = simd_max(bv);
        uint  si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lid == 0) { s_v[sg_id] = sm; s_i[sg_id] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gm = -3.4e38f;
        uint  gi = 0xFFFFFFFFu;
        if (sg_id == 0) {
            float v = (lid < 8u) ? s_v[lid] : -3.4e38f;
            uint  i = (lid < 8u) ? s_i[lid] : 0xFFFFFFFFu;
            gm = simd_max(v);
            gi = simd_min((v == gm) ? i : 0xFFFFFFFFu);
            if (lid == 0) {
                s_v[0] = gm;
                s_i[0] = gi;
                c_val[out_base + k] = gm;
                c_idx[out_base + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint win = s_i[0];
        if (bj < cnt && bi == win) loc_v[bj] = -3.4e38f;
    }
}

kernel void mg_topk16_stage2(
    device const float* c_val   [[buffer(0)]], // [M, 4096]
    device const uint*  c_idx   [[buffer(1)]], // [M, 4096]
    device float*       top_val [[buffer(2)]], // [M, 16]
    device uint*        top_idx [[buffer(3)]], // [M, 16]
    uint m                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint64_t in_base = uint64_t(m) * 4096u;
    // Thread tid owns 16 candidates from block tid (already sorted descending!)
    uint ptr = 0u;
    float cur_v = c_val[in_base + tid * 16u];
    uint  cur_i = c_idx[in_base + tid * 16u];

    threadgroup float s_v[8];
    threadgroup uint  s_i[8];

    for (uint k = 0; k < 16u; ++k) {
        float sm = simd_max(cur_v);
        uint  si = simd_min((cur_v == sm) ? cur_i : 0xFFFFFFFFu);
        if (lid == 0) { s_v[sg_id] = sm; s_i[sg_id] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
            float v = (lid < 8u) ? s_v[lid] : -3.4e38f;
            uint  i = (lid < 8u) ? s_i[lid] : 0xFFFFFFFFu;
            float gm = simd_max(v);
            uint  gi = simd_min((v == gm) ? i : 0xFFFFFFFFu);
            if (lid == 0) {
                s_v[0] = gm;
                s_i[0] = gi;
                top_val[uint64_t(m) * 16u + k] = gm;
                top_idx[uint64_t(m) * 16u + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_i == s_i[0]) {
            ptr++;
            if (ptr < 16u) {
                cur_v = c_val[in_base + tid * 16u + ptr];
                cur_i = c_idx[in_base + tid * 16u + ptr];
            } else {
                cur_v = -3.4e38f;
                cur_i = 0xFFFFFFFFu;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 11. DFlash 2 Drafter Kernels (H=6656, 32Q/8KV, conv_k=2, conv_group=16 -> 416 groups)
// ----------------------------------------------------------------------------
kernel void mg_df_tap_copy(
    device const float* x_in   [[buffer(0)]], // [M, H]
    device half*        taps_h [[buffer(1)]], // [M, 5 * H] half (ready for Q8/Q4 fc GEMM!)
    constant uint&      H      [[buffer(2)]],
    constant uint&      slot   [[buffer(3)]], // 0..4
    uint2 gid                  [[thread_position_in_grid]]) // (H, M)
{
    uint d = gid.x, m = gid.y;
    if (d >= H) return;
    taps_h[uint64_t(m) * (5u * H) + uint64_t(slot) * H + d] = half(x_in[uint64_t(m) * H + d]);
}

// Grouped Dynamic Depthwise Conv Prepare (side=0, conv_k=2, group_size=16)
kernel void mg_df_dyn_conv_prepare(
    device const float*  xn     [[buffer(0)]], // [B, H]
    device const float*  dyn    [[buffer(1)]], // [B, 4 * G] (G = H / 16)
    device const ushort* base   [[buffer(2)]], // [2, 2, H] bf16
    device half*         out_h  [[buffer(3)]], // [B, H] half
    constant uint&       H      [[buffer(4)]],
    constant uint&       B      [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]]) // (H, B)
{
    uint c = gid.x, t = gid.y;
    if (c >= H || t >= B) return;
    uint G = H >> 4;
    uint g = c >> 4;
    uint dyn_stride = G * 4u;
    float c0 = bf16_to_f32(base[0u * H + c]) + dyn[t * dyn_stride + 0u * G + g];
    float acc = c0 * xn[uint64_t(t) * H + c];
    if (t >= 1u) {
        float c1 = bf16_to_f32(base[1u * H + c]) + dyn[t * dyn_stride + 1u * G + g];
        acc += c1 * xn[uint64_t(t - 1u) * H + c];
    }
    out_h[uint64_t(t) * H + c] = half(acc);
}

// Grouped Dynamic Depthwise Conv Finish + Residual Add (side=1)
kernel void mg_df_dyn_conv_finish_add(
    device const float*  sub_out [[buffer(0)]], // [B, H]
    device const float*  dyn     [[buffer(1)]], // [B, 4 * G]
    device const ushort* base    [[buffer(2)]], // [2, 2, H] bf16
    device float*        x_io    [[buffer(3)]], // [B, H]
    constant uint&       H       [[buffer(4)]],
    constant uint&       B       [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]]) // (H, B)
{
    uint c = gid.x, t = gid.y;
    if (c >= H || t >= B) return;
    uint G = H >> 4;
    uint g = c >> 4;
    uint dyn_stride = G * 4u;
    float c0 = bf16_to_f32(base[2u * H + c]) + dyn[t * dyn_stride + 2u * G + g];
    float acc = c0 * sub_out[uint64_t(t) * H + c];
    if (t >= 1u) {
        float c1 = bf16_to_f32(base[3u * H + c]) + dyn[t * dyn_stride + 3u * G + g];
        acc += c1 * sub_out[uint64_t(t - 1u) * H + c];
    }
    x_io[uint64_t(t) * H + c] += acc;
}

// DFlash 2 Qwen3-style Weighted QK-Norm + NeoX RoPE + Ring KV Store (32Q / 8KV, HD=128)
// Grid: (do_q ? (n_kv + n_q) : n_kv, M, 1) x 128 threads
kernel void mg_df_qk_norm_rope_store(
    device const float*  q_raw  [[buffer(0)]], // [M, n_q * 128]
    device const float*  k_raw  [[buffer(1)]], // [M, n_kv * 128]
    device const float*  v_raw  [[buffer(2)]], // [M, n_kv * 128]
    device const ushort* q_norm [[buffer(3)]], // [128] bf16
    device const ushort* k_norm [[buffer(4)]], // [128] bf16
    device float*        q_out  [[buffer(5)]], // [M, n_q * 128]
    device half*         ring_k [[buffer(6)]], // [n_kv, cap, 128]
    device half*         ring_v [[buffer(7)]], // [n_kv, cap, 128]
    constant uint&       pos0   [[buffer(8)]],
    constant uint&       cap    [[buffer(9)]],
    constant float&      theta  [[buffer(10)]],
    constant float&      eps    [[buffer(11)]],
    constant uint&       n_kv   [[buffer(12)]], // 8
    constant uint&       n_q    [[buffer(13)]], // 32
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]], // 0..127
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint m = tg_id.y;
    uint pos = pos0 + m;
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];

    if (tg_id.x < n_kv) {
        uint h = tg_id.x;
        uint kv_dim = n_kv * 128u;
        float kv = k_raw[uint64_t(m) * kv_dim + h * 128u + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = kv * sg_buf[0] * bf16_to_f32(k_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ov;
        if (tid < 64u) {
            float ang = float(pos) / pow(theta, float(2u * tid) / 128.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 64u] * sin(ang);
        } else {
            uint i = tid - 64u;
            float ang = float(pos) / pow(theta, float(2u * i) / 128.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        uint slot = pos % cap;
        uint64_t dst = (uint64_t(h) * cap + slot) * 128u + tid;
        ring_k[dst] = half(ov);
        ring_v[dst] = half(v_raw[uint64_t(m) * kv_dim + h * 128u + tid]);
    } else {
        uint h = tg_id.x - n_kv;
        uint q_dim = n_q * 128u;
        float qv = q_raw[uint64_t(m) * q_dim + h * 128u + tid];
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

        float ov;
        if (tid < 64u) {
            float ang = float(pos) / pow(theta, float(2u * tid) / 128.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 64u] * sin(ang);
        } else {
            uint i = tid - 64u;
            float ang = float(pos) / pow(theta, float(2u * i) / 128.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[uint64_t(m) * q_dim + h * 128u + tid] = ov;
    }
}

// DFlash 2 Sliding-Window GQA Attention (supports BOTH non-causal block diffusion & causal!)
// Grid: (n_q, B, 1) x 128 threads
kernel void mg_df_gqa_window_attn(
    device const float* q_in      [[buffer(0)]], // [B, n_q * 128]
    device const half*  ring_k    [[buffer(1)]], // [n_kv, cap, 128]
    device const half*  ring_v    [[buffer(2)]], // [n_kv, cap, 128]
    device half*        out_h     [[buffer(3)]], // [B, n_q * 128] half
    constant uint&      pos0      [[buffer(4)]],
    constant uint&      min_pos   [[buffer(5)]],
    constant uint&      window    [[buffer(6)]],
    constant uint&      cap       [[buffer(7)]],
    constant uint&      B         [[buffer(8)]],
    constant uint&      is_causal [[buffer(9)]],
    constant uint&      n_q       [[buffer(10)]], // 32
    constant uint&      n_kv      [[buffer(11)]], // 8
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (n_q, B)
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint qh = tg_id.x, m = tg_id.y;
    uint gqa_ratio = n_q / n_kv;
    uint kvh = qh / gqa_ratio;
    uint q_dim = n_q * 128u;
    uint q_pos = pos0 + m;
    // Non-causal block diffusion: every token in the block attends to [max(min_pos, pos0+B-window) .. pos0+B-1]
    uint k_end = is_causal ? (q_pos + 1u) : (pos0 + B);
    uint k_start = (k_end > window) ? (k_end - window) : 0u;
    if (k_start < min_pos) k_start = min_pos;

    constexpr float scale = 0.08838834764831845f;
    float4 q4 = (*(device const float4*)(q_in + uint64_t(m) * q_dim + qh * 128u + lid * 4u)) * scale;

    float4 o4 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    uint64_t kv_base = uint64_t(kvh) * cap * 128u;

    for (uint kp = k_start + sg_id; kp < k_end; kp += 4u) {
        uint slot = kp % cap;
        uint64_t off = kv_base + uint64_t(slot) * 128u + lid * 4u;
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
    *(threadgroup float4*)(&s_o[sg_id][lid * 4u]) = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        float w = exp(s_m[s] - gm);
        gl += s_l[s] * w;
        go += s_o[s][tid] * w;
    }
    out_h[uint64_t(m) * q_dim + qh * 128u + tid] = half((gl > 0.0f) ? (go / gl) : 0.0f);
}
