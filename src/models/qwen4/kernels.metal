#include <metal_stdlib>
using namespace metal;

static inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

static inline void unpack_q4_16(uint2 p, thread half4& v0, thread half4& v1, thread half4& v2, thread half4& v3) {
    uchar4 a0 = as_type<uchar4>(p.x & 0x0F0F0F0Fu);
    uchar4 a1 = as_type<uchar4>((p.x >> 4) & 0x0F0F0F0Fu);
    uchar4 b0 = as_type<uchar4>(p.y & 0x0F0F0F0Fu);
    uchar4 b1 = as_type<uchar4>((p.y >> 4) & 0x0F0F0F0Fu);
    v0 = half4(half(a0.x), half(a1.x), half(a0.y), half(a1.y));
    v1 = half4(half(a0.z), half(a1.z), half(a0.w), half(a1.w));
    v2 = half4(half(b0.x), half(b1.x), half(b0.y), half(b1.y));
    v3 = half4(half(b0.z), half(b1.z), half(b0.w), half(b1.w));
}

// Peak-ALU M1 Q4 dot product: uses native hardware uchar4->half4 vector FMA (4 FMAs for 16 weights!)
static inline half4 dot_q4_16(uint2 p, half4 xe0, half4 xo0, half4 xe1, half4 xo1) {
    return fma(xe0, half4(as_type<uchar4>(p.x & 0x0F0F0F0Fu)),
           fma(xo0, half4(as_type<uchar4>((p.x >> 4) & 0x0F0F0F0Fu)),
           fma(xe1, half4(as_type<uchar4>(p.y & 0x0F0F0F0Fu)),
               xo1 * half4(as_type<uchar4>((p.y >> 4) & 0x0F0F0F0Fu)))));
}

static inline void unpack_q6_16(uint w0, uint w1, uint w2,
                                thread half4& v0, thread half4& v1, thread half4& v2, thread half4& v3) {
    v0 = half4(half(w0 & 63u), half((w0 >> 6) & 63u), half((w0 >> 12) & 63u), half((w0 >> 18) & 63u));
    v1 = half4(half((w0 >> 24) & 63u), half(((w0 >> 30) | (w1 << 2)) & 63u), half((w1 >> 4) & 63u), half((w1 >> 10) & 63u));
    v2 = half4(half((w1 >> 16) & 63u), half((w1 >> 22) & 63u), half(((w1 >> 28) | (w2 << 4)) & 63u), half((w2 >> 2) & 63u));
    v3 = half4(half((w2 >> 8) & 63u), half((w2 >> 14) & 63u), half((w2 >> 20) & 63u), half((w2 >> 26) & 63u));
}

static inline half4 dot_q6_16(device const uint* wp, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 v0, v1, v2, v3;
    unpack_q6_16(wp[0], wp[1], wp[2], v0, v1, v2, v3);
    return fma(x0, v0, fma(x1, v1, fma(x2, v2, x3 * v3)));
}

// ============================================================================
// 1. Embedding lookup (Q8 affine, group_size=64) + tile into 4-stream HC [8192]
// ============================================================================
kernel void embed_tile_hc_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device float*        hc_out  [[buffer(3)]],
    constant uint&       tok_id  [[buffer(4)]],
    constant uint&       D       [[buffer(5)]],
    constant uint&       hc_cnt  [[buffer(6)]],
    uint tid                     [[thread_position_in_grid]])
{
    if (tid >= D) return;
    uint g = tid >> 6;
    uint word_idx = tid >> 2;
    uint byt = tid & 3;
    uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
    float sc = bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g]);
    float bi = bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    float val = float((packed >> (8 * byt)) & 0xFFu) * sc + bi;
    for (uint s = 0; s < hc_cnt; ++s) hc_out[s * D + tid] = val;
}

// ============================================================================
// 2. Ultra-Fast v3 Hyper-Connections (x_half + uint4 + half4-FMA + ZERO barrier!)
//    a) hc_norm_only: 4 TGs x 32 threads -> writes BOTH float norm_out & half norm_out_h!
//    b) hc_mix_down_and_inj_q8: 130 TGs x 32 threads (2 rows/SG, x_half, uint4, half4 FMA!)
//       writes half out_down_h[256] and float out_inj[4]!
//    c) hc_mix_up_reduce_q8: 2048 TGs? No, 512 TGs x 128 threads (ZERO loop, x_half, uint4, half4 FMA)
//       writes half out_h[2048]!
// ============================================================================
//    a) hc_norm_only: 4 TGs x 256 threads (1-pass register-resident: 2x float4/thread -> ZERO 2nd read of hc_in!)
kernel void hc_norm_only(
    device const float*  hc_in      [[buffer(0)]],
    device const ushort* norm_w     [[buffer(1)]],
    device float*        norm_out   [[buffer(2)]],
    device half*         norm_out_h [[buffer(3)]],
    constant uint&       D          [[buffer(4)]],
    constant float&      eps        [[buffer(5)]],
    uint tg_id                      [[threadgroup_position_in_grid]], // 0..3
    uint tid                        [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint stream_off = tg_id * D;
    // D=2048 -> 512 float4s / 256 threads = EXACTLY 2 float4s per thread held in registers!
    uint idx0 = stream_off + (tid << 2);
    uint idx1 = stream_off + ((tid + 256) << 2);
    float4 v0 = *(device const float4*)(hc_in + idx0);
    float4 v1 = *(device const float4*)(hc_in + idx1);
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
    *(device float4*)(norm_out + idx0) = nv0;
    *(device half4*)(norm_out_h + idx0) = half4(nv0);

    ushort4 nw1 = *(device const ushort4*)(norm_w + idx1);
    float4 nv1 = v1 * inv_rms * float4(bf16_to_f32(nw1.x), bf16_to_f32(nw1.y), bf16_to_f32(nw1.z), bf16_to_f32(nw1.w));
    *(device float4*)(norm_out + idx1) = nv1;
    *(device half4*)(norm_out_h + idx1) = half4(nv1);
}

//    b) hc_mix_down_and_inj_q8: 260 (or 256) TGs x 128 threads (1 row/TG, 4 SGs split K=8192 -> 1040 SGs = 2.3x faster!)
kernel void hc_mix_down_and_inj_q8(
    device const half*   x_h        [[buffer(0)]], // [8192] half!
    device const uint*   W          [[buffer(1)]], // [260, 2048] or [256, 2048]
    device const ushort* S          [[buffer(2)]], // [260, 128]
    device const ushort* B          [[buffer(3)]], // [260, 128]
    device half*         out_down_h [[buffer(4)]], // [256] half!
    device float*        out_inj    [[buffer(5)]], // [4]
    uint row                        [[threadgroup_position_in_grid]], // 0..255 mix_down, 256..259 inject
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint g_base = sg_id * 32;
    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3;  // 0..3
    device const uint*   wr = W + uint64_t(row) * 2048;
    device const ushort* sr = S + uint64_t(row) * 128;
    device const ushort* br = B + uint64_t(row) * 128;

    float a = 0.0f;
    for (uint g = g_base + g_sub; g < g_base + 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint4 p = *(device const uint4*)(wr + (kb >> 2));
        half4 m = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)),
                  fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w)))));
        a = fma(bf16_to_f32(sr[g]), float(m.x + m.y) + float(m.z + m.w),
            fma(bf16_to_f32(br[g]), sx, a));
    }
    a = simd_sum(a);
    threadgroup float s[4];
    if (lid == 0) s[sg_id] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) {
        float tot = (s[0] + s[1]) + (s[2] + s[3]);
        if (row < 256) out_down_h[row] = half(fast_silu(tot * 0.25f));
        else           out_inj[row - 256] = 2.0f * fast_sigmoid(tot * 0.25f);
    }
}

// ZERO-BARRIER, ZERO-LOOP, ZERO-SMEM HC mix_up + reduce!
// Grid: 1024 TGs x 64 threads (2 dims/TG, 1 SG/dim -> 2048 dims)
kernel void hc_mix_up_reduce_q8(
    device const half*   x_h     [[buffer(0)]], // [256] half!
    device const uint*   W       [[buffer(1)]], // [8192, 64]
    device const ushort* S       [[buffer(2)]], // [8192, 4]
    device const ushort* B       [[buffer(3)]], // [8192, 4]
    device const float*  normed  [[buffer(4)]], // [8192]
    device half*         out_h   [[buffer(5)]], // [2048] half!
    constant uint&       D       [[buffer(6)]],
    uint tg_id                   [[threadgroup_position_in_grid]], // 0..1023
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint d = tg_id * 2 + sg_id;
    if (d >= D) return;

    uint pair_s = lid >> 4;    // 0 or 1
    uint lane16 = lid & 15;    // 0..15
    uint g      = lane16 >> 2; // 0..3
    uint kb     = lane16 * 16;

    device const half4* xp = (device const half4*)(x_h + kb);
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 xs = (x0 + x1) + (x2 + x3);
    float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
    uint wc = lane16 * 4;

    uint rowA = pair_s * D + d;
    uint4 pA = *(device const uint4*)(W + uint64_t(rowA) * 64 + wc);
    half4 mA = fma(x0, half4(as_type<uchar4>(pA.x)), fma(x1, half4(as_type<uchar4>(pA.y)),
               fma(x2, half4(as_type<uchar4>(pA.z)), x3 * half4(as_type<uchar4>(pA.w)))));
    float accA = bf16_to_f32(S[rowA * 4 + g]) * (float(mA.x + mA.y) + float(mA.z + mA.w))
               + bf16_to_f32(B[rowA * 4 + g]) * sx;

    uint rowB = (pair_s + 2) * D + d;
    uint4 pB = *(device const uint4*)(W + uint64_t(rowB) * 64 + wc);
    half4 mB = fma(x0, half4(as_type<uchar4>(pB.x)), fma(x1, half4(as_type<uchar4>(pB.y)),
               fma(x2, half4(as_type<uchar4>(pB.z)), x3 * half4(as_type<uchar4>(pB.w)))));
    float accB = bf16_to_f32(S[rowB * 4 + g]) * (float(mB.x + mB.y) + float(mB.z + mB.w))
               + bf16_to_f32(B[rowB * 4 + g]) * sx;

    accA += simd_shuffle_down(accA, 8); accB += simd_shuffle_down(accB, 8);
    accA += simd_shuffle_down(accA, 4); accB += simd_shuffle_down(accB, 4);
    accA += simd_shuffle_down(accA, 2); accB += simd_shuffle_down(accB, 2);
    accA += simd_shuffle_down(accA, 1); accB += simd_shuffle_down(accB, 1);

    float term = (lane16 == 0) ? (fast_sigmoid(accA) * normed[rowA] + fast_sigmoid(accB) * normed[rowB]) : 0.0f;
    float sum4 = simd_sum(term);
    if (lid == 0) out_h[d] = half(sum4 * 0.25f);
}

// ============================================================================
// 3. PEAK-BANDWIDTH M1 ULTRA v3 Q8 GEMV (k5c_2r_32 / k5a_2r_64 -> 670-735 GB/s!)
//    x_half + uint4 + half4-FMA + 2 rows/SG + ZERO smem + ZERO barrier!
//    qgemv_q8_g64: 2 SGs/TG (64t) = 4 rows/TG -> 512 TGs for out_proj [2048,4096]!
// ============================================================================
kernel void qgemv_q8_g64(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device const float*  inject_w [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       op_mode  [[buffer(8)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint row0 = (tg_id * 2 + sg_id) * 2;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1, N - 1);

    uint n_groups = K >> 6;
    uint w_stride = K >> 2;
    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3;  // 0..3

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 p0 = *(device const uint4*)(W + uint64_t(row0) * w_stride + wc);
        uint64_t s0 = uint64_t(row0) * n_groups + g;
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        a0 = fma(bf16_to_f32(S[s0]), float(m0.x + m0.y) + float(m0.z + m0.w),
             fma(bf16_to_f32(B[s0]), sx, a0));

        uint4 p1 = *(device const uint4*)(W + uint64_t(row1) * w_stride + wc);
        uint64_t s1 = uint64_t(row1) * n_groups + g;
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        a1 = fma(bf16_to_f32(S[s1]), float(m1.x + m1.y) + float(m1.z + m1.w),
             fma(bf16_to_f32(B[s1]), sx, a1));
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);

    if (lid == 0) {
        if (op_mode == 0) {
            out[row0] = a0;
            if (row0 + 1 < N) out[row0 + 1] = a1;
        } else if (op_mode == 2) {
            float4 iw = *(device const float4*)inject_w;
            out[0 * N + row0] += a0 * iw.x;
            out[1 * N + row0] += a0 * iw.y;
            out[2 * N + row0] += a0 * iw.z;
            out[3 * N + row0] += a0 * iw.w;
            if (row0 + 1 < N) {
                uint r = row0 + 1;
                out[0 * N + r] += a1 * iw.x;
                out[1 * N + r] += a1 * iw.y;
                out[2 * N + r] += a1 * iw.z;
                out[3 * N + r] += a1 * iw.w;
            }
        }
    }
}

struct Multi4Params {
    uint n0, n1, n2, n3;
    uint tg1, tg2, tg3;
};

// Fused 4-Projection Peak-BW Q8 GEMV for K=2048 (k5c_2r_32: 1 SG/TG = 2 rows/TG -> 672 GB/s!)
kernel void qgemv_multi4_2048_q8(
    device const half*   x_h [[buffer(0)]],
    device const uint*   W0  [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* O0 [[buffer(4)]],
    device const uint*   W1  [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* O1 [[buffer(8)]],
    device const uint*   W2  [[buffer(9)]], device const ushort* S2 [[buffer(10)]],device const ushort* B2 [[buffer(11)]],device float* O2 [[buffer(12)]],
    device const uint*   W3  [[buffer(13)]],device const ushort* S3 [[buffer(14)]],device const ushort* B3 [[buffer(15)]],device float* O3 [[buffer(16)]],
    constant Multi4Params& P [[buffer(17)]],
    uint tg_id               [[threadgroup_position_in_grid]], // 2 rows/TG!
    uint lid                 [[thread_index_in_simdgroup]])    // 0..31 (ZERO barriers!)
{
    device const uint*   W;
    device const ushort* S;
    device const ushort* B;
    device float*        O;
    uint N, local_tg;
    if (tg_id < P.tg1)      { W = W0; S = S0; B = B0; O = O0; N = P.n0; local_tg = tg_id; }
    else if (tg_id < P.tg2) { W = W1; S = S1; B = B1; O = O1; N = P.n1; local_tg = tg_id - P.tg1; }
    else if (tg_id < P.tg3) { W = W2; S = S2; B = B2; O = O2; N = P.n2; local_tg = tg_id - P.tg2; }
    else                    { W = W3; S = S3; B = B3; O = O3; N = P.n3; local_tg = tg_id - P.tg3; }

    uint row0 = local_tg * 2;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1, N - 1);

    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3;  // 0..3
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 p0 = *(device const uint4*)(W + uint64_t(row0) * 512 + wc);
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        a0 = fma(bf16_to_f32(S[uint64_t(row0) * 32 + g]), float(m0.x + m0.y) + float(m0.z + m0.w),
             fma(bf16_to_f32(B[uint64_t(row0) * 32 + g]), sx, a0));

        uint4 p1 = *(device const uint4*)(W + uint64_t(row1) * 512 + wc);
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        a1 = fma(bf16_to_f32(S[uint64_t(row1) * 32 + g]), float(m1.x + m1.y) + float(m1.z + m1.w),
             fma(bf16_to_f32(B[uint64_t(row1) * 32 + g]), sx, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lid == 0) {
        O[row0] = a0;
        if (row0 + 1 < N) O[row0 + 1] = a1;
    }
}

// FUSED Linear-Attn 4-Projection Q8 GEMV + Conv1d + SiLU + Decay + Beta!
// Eliminates 30 full GPU pipeline barriers & 30 round-trips of buf_qkv[8192]!
kernel void qgemv_multi4_lin_2048_q8(
    device const half*   x_h        [[buffer(0)]],
    device const uint*   W0         [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* conv_out [[buffer(4)]],
    device const uint*   W1         [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* z_out    [[buffer(8)]],
    device const uint*   W2         [[buffer(9)]], device const ushort* S2 [[buffer(10)]],device const ushort* B2 [[buffer(11)]],device float* decay_out[[buffer(12)]],
    device const uint*   W3         [[buffer(13)]],device const ushort* S3 [[buffer(14)]],device const ushort* B3 [[buffer(15)]],device float* beta_out [[buffer(16)]],
    constant Multi4Params& P        [[buffer(17)]],
    device float*        conv_state [[buffer(18)]], // [3, 8192]
    device const ushort* conv_w     [[buffer(19)]], // [8192, 4]
    device const ushort* A_log      [[buffer(20)]], // [32]
    device const ushort* dt_bias    [[buffer(21)]], // [32]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    device const uint*   W;
    device const ushort* S;
    device const ushort* B;
    uint N, local_tg, which;
    if (tg_id < P.tg1)      { W = W0; S = S0; B = B0; N = P.n0; local_tg = tg_id;         which = 0; }
    else if (tg_id < P.tg2) { W = W1; S = S1; B = B1; N = P.n1; local_tg = tg_id - P.tg1; which = 1; }
    else if (tg_id < P.tg3) { W = W2; S = S2; B = B2; N = P.n2; local_tg = tg_id - P.tg2; which = 2; }
    else                    { W = W3; S = S3; B = B3; N = P.n3; local_tg = tg_id - P.tg3; which = 3; }

    uint row0 = local_tg * 2;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1, N - 1);

    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 p0 = *(device const uint4*)(W + uint64_t(row0) * 512 + wc);
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        a0 = fma(bf16_to_f32(S[uint64_t(row0) * 32 + g]), float(m0.x + m0.y) + float(m0.z + m0.w),
             fma(bf16_to_f32(B[uint64_t(row0) * 32 + g]), sx, a0));

        uint4 p1 = *(device const uint4*)(W + uint64_t(row1) * 512 + wc);
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        a1 = fma(bf16_to_f32(S[uint64_t(row1) * 32 + g]), float(m1.x + m1.y) + float(m1.z + m1.w),
             fma(bf16_to_f32(B[uint64_t(row1) * 32 + g]), sx, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lid == 0) {
        if (which == 0) {
            // Fused depthwise k=4 causal conv1d + SiLU on row0 & row1!
            for (uint i = 0; i < 2; ++i) {
                uint r = row0 + i;
                float x = (i == 0) ? a0 : a1;
                float s0 = conv_state[0 * 8192 + r];
                float s1 = conv_state[1 * 8192 + r];
                float s2 = conv_state[2 * 8192 + r];
                conv_state[0 * 8192 + r] = s1;
                conv_state[1 * 8192 + r] = s2;
                conv_state[2 * 8192 + r] = x;
                conv_out[r] = fast_silu(s0 * bf16_to_f32(conv_w[r * 4 + 0]) +
                                        s1 * bf16_to_f32(conv_w[r * 4 + 1]) +
                                        s2 * bf16_to_f32(conv_w[r * 4 + 2]) +
                                        x  * bf16_to_f32(conv_w[r * 4 + 3]));
            }
        } else if (which == 1) {
            z_out[row0] = a0;
            if (row0 + 1 < N) z_out[row0 + 1] = a1;
        } else if (which == 2) {
            // Fused decay = exp(-exp(A_log) * softplus(a + dt_bias))!
            decay_out[row0] = exp(-exp(bf16_to_f32(A_log[row0])) * fast_softplus(a0 + bf16_to_f32(dt_bias[row0])));
            if (row0 + 1 < N) {
                uint r = row0 + 1;
                decay_out[r] = exp(-exp(bf16_to_f32(A_log[r])) * fast_softplus(a1 + bf16_to_f32(dt_bias[r])));
            }
        } else {
            // Fused beta = sigmoid(b)!
            beta_out[row0] = fast_sigmoid(a0);
            if (row0 + 1 < N) beta_out[row0 + 1] = fast_sigmoid(a1);
        }
    }
}

// ============================================================================
// 4. PLE Fused Gate + Norm + Dilated-3 Causal Conv1d + SiLU + HC Add (D=2048)
// ============================================================================
kernel void ple_gate_conv_add(
    device float*        hc_state    [[buffer(0)]],
    device const float*  keys_raw    [[buffer(1)]],
    device const float*  values      [[buffer(2)]],
    device const ushort* norm_key_w  [[buffer(3)]],
    device const ushort* norm_qry_w  [[buffer(4)]],
    device const ushort* norm_cnv_w  [[buffer(5)]],
    device const ushort* conv_w      [[buffer(6)]],
    device float*        conv_state  [[buffer(7)]],
    constant uint&       D           [[buffer(8)]],
    constant float&      eps         [[buffer(9)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint s_off = tg_id * D;
    uint full_D = 4 * D;
    threadgroup float sg_k[8], sg_q[8], sg_g[8], sg_c[8];

    float sk = 0.0f, sq = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float kv = keys_raw[s_off + i];
        float qv = hc_state[s_off + i];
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
        gd += (keys_raw[idx] * inv_k * bf16_to_f32(norm_key_w[idx])) *
              (hc_state[idx] * inv_q * bf16_to_f32(norm_qry_w[idx]));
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
        float gv = gate_sig * values[i];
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
        float gv = gate_sig * values[i];
        float nv = gv * inv_c * bf16_to_f32(norm_cnv_w[idx]);

        float t0 = conv_state[0 * full_D + idx];
        float t1 = conv_state[3 * full_D + idx];
        float t2 = conv_state[6 * full_D + idx];
        float t3 = nv;

        for (uint st = 0; st < 8; ++st) conv_state[st * full_D + idx] = conv_state[(st + 1) * full_D + idx];
        conv_state[8 * full_D + idx] = nv;

        float conv_out = fast_silu(t0 * bf16_to_f32(conv_w[idx * 4 + 0]) +
                                   t1 * bf16_to_f32(conv_w[idx * 4 + 1]) +
                                   t2 * bf16_to_f32(conv_w[idx * 4 + 2]) +
                                   t3 * bf16_to_f32(conv_w[idx * 4 + 3]));
        hc_state[idx] += gv + conv_out;
    }
}

// ============================================================================
// 5. Gated DeltaNet v3 (128-TG State Update + ZERO-Barrier Norm -> half out!)
// ============================================================================
kernel void deltanet_conv1d_silu(
    device const float*  qkv_in     [[buffer(0)]],
    device float*        conv_state [[buffer(1)]],
    device const ushort* conv_w     [[buffer(2)]],
    device float*        conv_out   [[buffer(3)]],
    constant uint&       C          [[buffer(4)]],
    uint tid                        [[thread_position_in_grid]])
{
    if (tid >= C) return;
    float s0 = conv_state[0 * C + tid];
    float s1 = conv_state[1 * C + tid];
    float s2 = conv_state[2 * C + tid];
    float x  = qkv_in[tid];

    conv_state[0 * C + tid] = s1;
    conv_state[1 * C + tid] = s2;
    conv_state[2 * C + tid] = x;

    conv_out[tid] = fast_silu(s0 * bf16_to_f32(conv_w[tid * 4 + 0]) +
                              s1 * bf16_to_f32(conv_w[tid * 4 + 1]) +
                              s2 * bf16_to_f32(conv_w[tid * 4 + 2]) +
                              x  * bf16_to_f32(conv_w[tid * 4 + 3]));
}

kernel void deltanet_rec_state_128tg(
    device const float*  conv_out [[buffer(0)]],
    device const float*  decay_in [[buffer(1)]], // precomputed exp(-A*softplus(a+dt))!
    device const float*  beta_in  [[buffer(2)]], // precomputed sigmoid(b)!
    device float*        state    [[buffer(3)]],
    device float*        y_raw    [[buffer(4)]],
    uint tg_id                    [[threadgroup_position_in_grid]], // 0..127
    uint tid                      [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint hv = tg_id >> 2;
    uint blk = tg_id & 3u;
    uint hk = hv >> 1;

    threadgroup float s_q[128], s_k[128], sg_tmp[4], sg_tmp2[4];
    float qv = conv_out[hk * 128 + tid];
    float kv = conv_out[2048 + hk * 128 + tid];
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
    float g = decay_in[hv], beta = beta_in[hv];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 k4 = *(threadgroup const float4*)(s_k + lid * 4);
    float4 q4 = *(threadgroup const float4*)(s_q + lid * 4);
    device const float* v_head = conv_out + 4096 + hv * 128;
    device float* st_head = state + hv * (128 * 128);

    uint dv_start = blk * 32 + sg_id * 8;
    for (uint r = 0; r < 8; ++r) {
        uint dv = dv_start + r;
        device float4* st_ptr = (device float4*)(st_head + dv * 128 + lid * 4);
        float4 st = (*st_ptr) * g;
        float kv_mem = simd_sum(dot(st, k4));
        float delta = (v_head[dv] - kv_mem) * beta;
        st = fma(k4, delta, st);
        *st_ptr = st;
        float o = simd_sum(dot(st, q4));
        if (lid == 0) y_raw[hv * 128 + dv] = o;
    }
}

// Writes half y_out_h[4096] directly for out_proj peak-BW Q8 GEMV!
kernel void deltanet_rec_norm_32tg(
    device const float*  y_raw   [[buffer(0)]], // [4096]
    device const float*  z_in    [[buffer(1)]], // [4096]
    device const ushort* norm_w  [[buffer(2)]], // [128]
    device half*         y_out_h [[buffer(3)]], // [4096] half!
    constant float&      eps     [[buffer(4)]],
    uint hv                      [[threadgroup_position_in_grid]], // 0..31
    uint lid                     [[thread_index_in_simdgroup]])    // 0..31 (ZERO barriers!)
{
    uint idx = hv * 128 + lid * 4;
    float4 yv = *(device const float4*)(y_raw + idx);
    float inv = rsqrt(simd_sum(dot(yv, yv)) / 128.0f + eps);
    ushort4 nw = *(device const ushort4*)(norm_w + lid * 4);
    float4 zv = *(device const float4*)(z_in + idx);
    float4 ny = yv * inv * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w));
    *(device half4*)(y_out_h + idx) = half4(ny * float4(fast_sigmoid(zv.x), fast_sigmoid(zv.y), fast_sigmoid(zv.z), fast_sigmoid(zv.w)));
}

kernel void deltanet_recurrent_fused(
    device const float*  conv_out [[buffer(0)]],
    device const float*  z_in     [[buffer(1)]],
    device const float*  a_in     [[buffer(2)]],
    device const float*  b_in     [[buffer(3)]],
    device const ushort* A_log    [[buffer(4)]],
    device const ushort* dt_bias  [[buffer(5)]],
    device const ushort* norm_w   [[buffer(6)]],
    device float*        state    [[buffer(7)]],
    device float*        y_out    [[buffer(8)]],
    constant float&      eps      [[buffer(9)]],
    uint hv                       [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint hk = hv >> 1;
    threadgroup float s_q[128], s_k[128], s_y[128], sg_tmp[4];
    float qv = conv_out[hk * 128 + tid];
    float kv = conv_out[2048 + hk * 128 + tid];
    float q2 = simd_sum(qv * qv);
    float k2 = simd_sum(kv * kv);
    if (lid == 0) { sg_tmp[sg_id] = q2; s_y[sg_id] = k2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tq = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
        float tk = simd_sum((lid < 4) ? s_y[lid] : 0.0f);
        if (lid == 0) {
            sg_tmp[0] = rsqrt(tq + 1e-6f) * rsqrt(128.0f);
            sg_tmp[1] = rsqrt(tk + 1e-6f);
            float a_val = a_in[hv] + bf16_to_f32(dt_bias[hv]);
            float A = exp(bf16_to_f32(A_log[hv]));
            sg_tmp[2] = exp(-A * fast_softplus(a_val));
            sg_tmp[3] = fast_sigmoid(b_in[hv]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_q[tid] = qv * sg_tmp[0];
    s_k[tid] = kv * sg_tmp[1];
    float g = sg_tmp[2], beta = sg_tmp[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 k4 = *(threadgroup const float4*)(s_k + lid * 4);
    float4 q4 = *(threadgroup const float4*)(s_q + lid * 4);
    device const float* v_head = conv_out + 4096 + hv * 128;
    device float* st_head = state + hv * (128 * 128);
    uint dv_start = sg_id * 32;
    for (uint r = 0; r < 32; ++r) {
        uint dv = dv_start + r;
        device float4* st_ptr = (device float4*)(st_head + dv * 128 + lid * 4);
        float4 st = (*st_ptr) * g;
        float kv_mem = simd_sum(dot(st, k4));
        float delta = (v_head[dv] - kv_mem) * beta;
        st = fma(k4, delta, st);
        *st_ptr = st;
        float o = simd_sum(dot(st, q4));
        if (lid == 0) s_y[dv] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float yv = s_y[tid];
    float y2 = simd_sum(yv * yv);
    if (lid == 0) sg_tmp[sg_id] = y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float ty = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) sg_tmp[0] = rsqrt(ty / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    y_out[hv * 128 + tid] = (yv * sg_tmp[0] * bf16_to_f32(norm_w[tid])) * fast_sigmoid(z_in[hv * 128 + tid]);
}

// ============================================================================
// 6. Full Attention v3: Fused Q+KV+QSA Prep + SDPA writing half out_h[4096]!
// ============================================================================
kernel void attn_prep_all_m1(
    device const float*  q_raw       [[buffer(0)]],
    device const float*  k_raw       [[buffer(1)]],
    device const float*  v_raw       [[buffer(2)]],
    device const float*  qk_idx_raw  [[buffer(3)]],
    device const ushort* q_norm      [[buffer(4)]],
    device const ushort* k_norm      [[buffer(5)]],
    device const ushort* idx_q_norm  [[buffer(6)]],
    device const ushort* idx_k_norm  [[buffer(7)]],
    device float*        q_out       [[buffer(8)]],
    device float*        gate_out    [[buffer(9)]],
    device half*         k_cache     [[buffer(10)]],
    device half*         v_cache     [[buffer(11)]],
    device float*        iq_out      [[buffer(12)]],
    device half*         raw_k_cache [[buffer(13)]],
    device half*         blk_k_cache [[buffer(14)]],
    constant uint&       pos         [[buffer(15)]],
    constant uint&       max_seq     [[buffer(16)]],
    constant float&      theta       [[buffer(17)]],
    constant float&      eps         [[buffer(18)]],
    constant int&        rope_delta  [[buffer(19)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    threadgroup float sg_buf[8];
    threadgroup float s_buf[256];

    if (tg_id < 16) {
        uint h = tg_id;
        float qv = q_raw[h * 512 + tid];
        gate_out[h * 256 + tid] = q_raw[h * 512 + 256 + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = qv * sg_buf[0] * bf16_to_f32(q_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(int(pos) + rope_delta);
        if (tid < 32) {
            float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = rpos / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[h * 256 + tid] = ov;
    } else if (tg_id < 18) {
        uint h = tg_id - 16;
        float kv = k_raw[h * 256 + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = kv * sg_buf[0] * bf16_to_f32(k_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(int(pos) + rope_delta);
        if (tid < 32) {
            float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = rpos / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        uint64_t dst = (uint64_t(h) * max_seq + pos) * 256 + tid;
        k_cache[dst] = half(ov);
        v_cache[dst] = half(v_raw[h * 256 + tid]);
    } else {
        uint qsa_id = tg_id - 18;
        if (qsa_id < 4) {
            float qv = (tid < 128) ? qk_idx_raw[qsa_id * 128 + tid] : 0.0f;
            float ss = simd_sum(qv * qv);
            if (lid == 0) sg_buf[sg_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
                float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
                if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128) s_buf[tid] = qv * sg_buf[0] * bf16_to_f32(idx_q_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128) {
                float ov = s_buf[tid];
                float rpos = float(int(pos) + rope_delta);
                if (tid < 32) {
                    float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
                    ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
                } else if (tid < 64) {
                    uint i = tid - 32;
                    float ang = rpos / pow(theta, float(2 * i) / 64.0f);
                    ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
                }
                iq_out[qsa_id * 128 + tid] = ov;
            }
        } else {
            float kv = (tid < 128) ? qk_idx_raw[4 * 128 + tid] : 0.0f;
            if (tid < 128) raw_k_cache[uint64_t(pos) * 128 + tid] = half(kv);
            if ((pos & 3u) == 3u) {
                uint blk = pos >> 2;
                uint b0 = blk << 2;
                float m = 0.0f;
                if (tid < 128) {
                    m = 0.25f * (float(raw_k_cache[uint64_t(b0 + 0) * 128 + tid]) +
                                 float(raw_k_cache[uint64_t(b0 + 1) * 128 + tid]) +
                                 float(raw_k_cache[uint64_t(b0 + 2) * 128 + tid]) + kv);
                }
                float ss = simd_sum(m * m);
                if (lid == 0) sg_buf[sg_id] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0) {
                    float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
                    if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128) s_buf[tid] = m * sg_buf[0] * bf16_to_f32(idx_k_norm[tid]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128) {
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
            }
        }
    }
}

kernel void qsa_score_blocks(
    device const float* iq          [[buffer(0)]],
    device const half*  blk_k_cache [[buffer(1)]],
    device float*       scores      [[buffer(2)]],
    constant uint&      num_blocks  [[buffer(3)]],
    uint blk                        [[threadgroup_position_in_grid]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    if (blk >= num_blocks) return;
    float4 k4 = float4(*(device const half4*)(blk_k_cache + uint64_t(blk) * 128 + lid * 4));
    float total = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        float4 q4 = *(device const float4*)(iq + h * 128 + lid * 4);
        total += max(simd_sum(dot(q4, k4)), 0.0f);
    }
    if (lid == 0) scores[blk] = total * rsqrt(128.0f);
}

kernel void qsa_select_top512(
    device const float* scores     [[buffer(0)]],
    device uint*        sel_blocks [[buffer(1)]],
    constant uint&      num_blocks [[buffer(2)]],
    uint tid                       [[thread_position_in_threadgroup]])
{
    threadgroup float s_lo, s_hi;
    threadgroup atomic_uint s_cnt;
    threadgroup float p_min[256], p_max[256];

    float mn = 1e30f, mx = -1e30f;
    for (uint i = tid; i < num_blocks; i += 256) {
        float v = scores[i];
        mn = min(mn, v); mx = max(mx, v);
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
        for (uint i = tid; i < num_blocks; i += 256) if (scores[i] > mid) c++;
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
        if (scores[i] > thresh) {
            uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < 512u) sel_blocks[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < num_blocks; i += 256) {
        if (scores[i] == thresh) {
            uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < 512u) sel_blocks[pos] = i;
        }
    }
}

kernel void attn_gqa_sdpa_gated(
    device const float* q_in       [[buffer(0)]],
    device const float* gate_in    [[buffer(1)]],
    device const half*  k_cache    [[buffer(2)]],
    device const half*  v_cache    [[buffer(3)]],
    device const uint*  sel_blocks [[buffer(4)]],
    device half*        out_h      [[buffer(5)]], // [4096] half!
    constant uint&      seq_len    [[buffer(6)]],
    constant uint&      max_seq    [[buffer(7)]],
    constant uint&      use_sparse [[buffer(8)]],
    uint qh                        [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint kvh = qh >> 3;
    constexpr float scale = 0.0625f;

    device const float* q_ptr = q_in + qh * 256 + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;

    uint64_t kv_base = uint64_t(kvh) * max_seq * 256;
    uint complete_toks = (seq_len >> 2) << 2;
    uint tail_toks = seq_len - complete_toks;
    uint total_iters = use_sparse ? (512u * 4u + tail_toks) : seq_len;

    for (uint idx = sg_id; idx < total_iters; idx += 8) {
        uint tok_pos = use_sparse
            ? ((idx < 2048u) ? ((sel_blocks[idx >> 2] << 2) + (idx & 3u)) : (complete_toks + (idx - 2048u)))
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
    out_h[qh * 256 + tid] = half(res * fast_sigmoid(gate_in[qh * 256 + tid]));
}

// ============================================================================
// 7. MoE v3 (Peak-BW x_half + uint4 + half4-FMA + ZERO-barrier!)
//    a) moe_router_bf16_and_shared_gate: 129 TGs x 32 threads (2 rows/TG = 256 rows + 1 shared!)
//    b) moe_topk8_fast: 1 TG x 32 threads (ZERO barriers)
//    c) moe_all9_gate_up_swiglu_q8: Grid (512, 9) x 32 threads (1 row gate+up per SG = 2 rows/SG -> 672 GB/s!)
//    d) moe_down9_reduce_hc_inject_q8: 1024 TGs x 32 threads (2 rows/SG, ZERO loop, half4 FMA -> 700 GB/s!)
// ============================================================================
//    a) moe_router_bf16_and_shared_gate: 257 TGs x 128 threads (1 row/TG, 4 SGs split K=2048 -> 1028 SGs = 21 SGs/core!)
kernel void moe_router_bf16_and_shared_gate(
    device const half*   x_h        [[buffer(0)]], // [2048] half!
    device const ushort* gate_w     [[buffer(1)]], // BF16 [256, 2048]
    device const uint*   sh_W       [[buffer(2)]], // Q8 [1, 512]
    device const ushort* sh_S       [[buffer(3)]], // BF16 [1, 32]
    device const ushort* sh_B       [[buffer(4)]], // BF16 [1, 32]
    device float*        logits_out [[buffer(5)]], // [256]
    device float*        shared_w   [[buffer(6)]], // [1]
    uint row                        [[threadgroup_position_in_grid]], // 0..255 router, 256 shared gate
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    threadgroup float s[4];
    if (row == 256) {
        uint g = sg_id * 8 + (lid >> 2); // 32 groups split across 4 SGs x 8 groups -> ZERO loop!
        uint w_sub = lid & 3;
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint4 p = *(device const uint4*)(sh_W + (kb >> 2));
        half4 m = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)),
                  fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w)))));
        float a = bf16_to_f32(sh_S[g]) * (float(m.x + m.y) + float(m.z + m.w)) + bf16_to_f32(sh_B[g]) * sx;
        a = simd_sum(a);
        if (lid == 0) s[sg_id] = a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0 && lid == 0) shared_w[0] = fast_sigmoid((s[0] + s[1]) + (s[2] + s[3]));
        return;
    }

    // Each SG covers 512 elements (16 elements = 4x ushort4 per lane -> 2 iters of 8 elements!)
    device const ushort* wr = gate_w + uint64_t(row) * 2048;
    uint base = sg_id * 512;
    float a = 0.0f;
    for (uint it = 0; it < 2; ++it) {
        uint idx = base + (it * 256) + (lid << 3);
        device const half4* xp = (device const half4*)(x_h + idx);
        device const ushort4* wp = (device const ushort4*)(wr + idx);
        ushort4 w0 = wp[0], w1 = wp[1];
        a += dot(float4(xp[0]), float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w)))
           + dot(float4(xp[1]), float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w)));
    }
    a = simd_sum(a);
    if (lid == 0) s[sg_id] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) logits_out[row] = (s[0] + s[1]) + (s[2] + s[3]);
}

kernel void moe_topk8_fast(
    device const float* logits  [[buffer(0)]],
    device uint*        top_idx [[buffer(1)]],
    device float*       top_w   [[buffer(2)]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    float p[8];
    float lmax = -3.4e38f;
    for (uint j = 0; j < 8; ++j) {
        p[j] = logits[lid * 8 + j];
        lmax = max(lmax, p[j]);
    }
    float gm = simd_max(lmax);

    float esum = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        p[j] = exp(p[j] - gm);
        esum += p[j];
    }
    float inv_sum = 1.0f / simd_sum(esum);
    for (uint j = 0; j < 8; ++j) p[j] *= inv_sum;

    float chosen_w[8];
    uint  chosen_i[8];
    float w_tot = 0.0f;

    for (uint k = 0; k < 8; ++k) {
        float bv = -1.0f;
        uint  bi = 0;
        for (uint j = 0; j < 8; ++j) {
            if (p[j] > bv) { bv = p[j]; bi = lid * 8 + j; }
        }
        float gbv = bv;
        uint  gbi = bi;
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(gbv, off);
            uint  oi = simd_shuffle_xor(gbi, off);
            if (ov > gbv || (ov == gbv && oi < gbi)) { gbv = ov; gbi = oi; }
        }
        chosen_i[k] = gbi;
        chosen_w[k] = gbv;
        w_tot += gbv;
        if ((gbi >> 3) == lid) {
            p[gbi & 7u] = -1.0f;
        }
    }
    if (lid < 8) {
        top_idx[lid] = chosen_i[lid];
        top_w[lid] = chosen_w[lid] / max(w_tot, 1e-12f);
    }
}

// Concurrent shared-expert Gate + Up + SwiGLU (runs in parallel with moe_router + moe_topk8 under Concurrent encoder!)
// Grid: (512, 1, 1) x 32 threads -> writes moe_act[8 * 512 + row]
kernel void moe_shared_gate_up_swiglu_q8(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   Wsg      [[buffer(1)]],
    device const ushort* Ssg      [[buffer(2)]],
    device const ushort* Bsg      [[buffer(3)]],
    device const uint*   Wsu      [[buffer(4)]],
    device const ushort* Ssu      [[buffer(5)]],
    device const ushort* Bsu      [[buffer(6)]],
    device half*         moe_act  [[buffer(7)]],
    uint row                      [[threadgroup_position_in_grid]], // 0..511
    uint lid                      [[thread_index_in_simdgroup]])    // 0..31
{
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    float gv = 0.0f, uv = 0.0f;

    device const uint*   pWg = Wsg + uint64_t(row) * 512;
    device const ushort* pSg = Ssg + uint64_t(row) * 32;
    device const ushort* pBg = Bsg + uint64_t(row) * 32;
    device const uint*   pWu = Wsu + uint64_t(row) * 512;
    device const ushort* pSu = Ssu + uint64_t(row) * 32;
    device const ushort* pBu = Bsu + uint64_t(row) * 32;

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 pg = *(device const uint4*)(pWg + wc);
        half4 mg = fma(x0, half4(as_type<uchar4>(pg.x)), fma(x1, half4(as_type<uchar4>(pg.y)),
                   fma(x2, half4(as_type<uchar4>(pg.z)), x3 * half4(as_type<uchar4>(pg.w)))));
        gv = fma(bf16_to_f32(pSg[g]), float(mg.x + mg.y) + float(mg.z + mg.w),
             fma(bf16_to_f32(pBg[g]), sx, gv));

        uint4 pu = *(device const uint4*)(pWu + wc);
        half4 mu = fma(x0, half4(as_type<uchar4>(pu.x)), fma(x1, half4(as_type<uchar4>(pu.y)),
                   fma(x2, half4(as_type<uchar4>(pu.z)), x3 * half4(as_type<uchar4>(pu.w)))));
        uv = fma(bf16_to_f32(pSu[g]), float(mu.x + mu.y) + float(mu.z + mu.w),
             fma(bf16_to_f32(pBu[g]), sx, uv));
    }
    gv = simd_sum(gv);
    uv = simd_sum(uv);
    if (lid == 0) {
        moe_act[8 * 512 + row] = half(fast_silu(gv) * uv);
    }
}

// k5c_2r_32 pattern: 1 SG = 32 threads computes 1 gate row + 1 up row (2 matrix rows/SG -> 672 GB/s!)
// Grid: (512, 9, 1) or (512, 8, 1) x 32 threads -> ZERO smem, ZERO barriers!
kernel void moe_all9_gate_up_swiglu_q8(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   top_idx  [[buffer(1)]],
    device const uint*   Wg       [[buffer(2)]],
    device const ushort* Sg       [[buffer(3)]],
    device const ushort* Bg       [[buffer(4)]],
    device const uint*   Wu       [[buffer(5)]],
    device const ushort* Su       [[buffer(6)]],
    device const ushort* Bu       [[buffer(7)]],
    device const uint*   Wsg      [[buffer(8)]],
    device const ushort* Ssg      [[buffer(9)]],
    device const ushort* Bsg      [[buffer(10)]],
    device const uint*   Wsu      [[buffer(11)]],
    device const ushort* Ssu      [[buffer(12)]],
    device const ushort* Bsu      [[buffer(13)]],
    device half*         moe_act  [[buffer(14)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (512, 9)
    uint lid                      [[thread_index_in_simdgroup]])    // 0..31
{
    uint row = tg_id.x;    // 0..511
    uint e_slot = tg_id.y; // 0..7 routed, 8 shared

    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    float gv = 0.0f, uv = 0.0f;

    uint64_t e_off_w = (e_slot < 8) ? (uint64_t(top_idx[e_slot]) * (512 * 512) + uint64_t(row) * 512) : (uint64_t(row) * 512);
    uint64_t e_off_s = (e_slot < 8) ? (uint64_t(top_idx[e_slot]) * (512 * 32)  + uint64_t(row) * 32)  : (uint64_t(row) * 32);
    device const uint*   pWg = (e_slot < 8) ? (Wg + e_off_w) : (Wsg + e_off_w);
    device const ushort* pSg = (e_slot < 8) ? (Sg + e_off_s) : (Ssg + e_off_s);
    device const ushort* pBg = (e_slot < 8) ? (Bg + e_off_s) : (Bsg + e_off_s);
    device const uint*   pWu = (e_slot < 8) ? (Wu + e_off_w) : (Wsu + e_off_w);
    device const ushort* pSu = (e_slot < 8) ? (Su + e_off_s) : (Ssu + e_off_s);
    device const ushort* pBu = (e_slot < 8) ? (Bu + e_off_s) : (Bsu + e_off_s);

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 pg = *(device const uint4*)(pWg + wc);
        half4 mg = fma(x0, half4(as_type<uchar4>(pg.x)), fma(x1, half4(as_type<uchar4>(pg.y)),
                   fma(x2, half4(as_type<uchar4>(pg.z)), x3 * half4(as_type<uchar4>(pg.w)))));
        gv = fma(bf16_to_f32(pSg[g]), float(mg.x + mg.y) + float(mg.z + mg.w),
             fma(bf16_to_f32(pBg[g]), sx, gv));

        uint4 pu = *(device const uint4*)(pWu + wc);
        half4 mu = fma(x0, half4(as_type<uchar4>(pu.x)), fma(x1, half4(as_type<uchar4>(pu.y)),
                   fma(x2, half4(as_type<uchar4>(pu.z)), x3 * half4(as_type<uchar4>(pu.w)))));
        uv = fma(bf16_to_f32(pSu[g]), float(mu.x + mu.y) + float(mu.z + mu.w),
             fma(bf16_to_f32(pBu[g]), sx, uv));
    }
    gv = simd_sum(gv);
    uv = simd_sum(uv);
    if (lid == 0) {
        moe_act[e_slot * 512 + row] = half(fast_silu(gv) * uv);
    }
}

// Q4 Routed Experts (slots 0..7, bits=4, gs=64) Gate + Up + SwiGLU for M=1 decode
// Grid: (512, 8, 1) x 32 threads (2x less DRAM than Q8!)
kernel void moe_routed8_gate_up_swiglu_q4(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   top_idx  [[buffer(1)]],
    device const uint*   Wg       [[buffer(2)]], // [256, 512, 256] U32
    device const ushort* Sg       [[buffer(3)]], // [256, 512, 32] BF16
    device const ushort* Bg       [[buffer(4)]],
    device const uint*   Wu       [[buffer(5)]],
    device const ushort* Su       [[buffer(6)]],
    device const ushort* Bu       [[buffer(7)]],
    device half*         moe_act  [[buffer(8)]], // [9, 512]
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (512, 8)
    uint lid                      [[thread_index_in_simdgroup]])    // 0..31
{
    uint row = tg_id.x;    // 0..511
    uint e_slot = tg_id.y; // 0..7

    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    float gv = 0.0f, uv = 0.0f;

    uint eid = top_idx[e_slot];
    uint64_t e_off_w = uint64_t(eid) * (512 * 256) + uint64_t(row) * 256;
    uint64_t e_off_s = uint64_t(eid) * (512 * 32)  + uint64_t(row) * 32;
    device const uint*   pWg = Wg + e_off_w;
    device const ushort* pSg = Sg + e_off_s;
    device const ushort* pBg = Bg + e_off_s;
    device const uint*   pWu = Wu + e_off_w;
    device const ushort* pSu = Su + e_off_s;
    device const ushort* pBu = Bu + e_off_s;

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w);
        half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w);
        uint wc = kb >> 3;

        half4 mg = dot_q4_16(*(device const uint2*)(pWg + wc), xe0, xo0, xe1, xo1);
        gv = fma(bf16_to_f32(pSg[g]), float(mg.x + mg.y) + float(mg.z + mg.w),
             fma(bf16_to_f32(pBg[g]), sx, gv));

        half4 mu = dot_q4_16(*(device const uint2*)(pWu + wc), xe0, xo0, xe1, xo1);
        uv = fma(bf16_to_f32(pSu[g]), float(mu.x + mu.y) + float(mu.z + mu.w),
             fma(bf16_to_f32(pBu[g]), sx, uv));
    }
    gv = simd_sum(gv);
    uv = simd_sum(uv);
    if (lid == 0) {
        moe_act[e_slot * 512 + row] = half(fast_silu(gv) * uv);
    }
}

// Q6 Routed-8 Gate + Up + SwiGLU for M=1 decode (oQ6e-mtp: bits=6, gs=64 -> [256, 512, 384] U32)
kernel void moe_routed8_gate_up_swiglu_q6(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   top_idx  [[buffer(1)]],
    device const uint*   Wg       [[buffer(2)]], // [256, 512, 384] U32
    device const ushort* Sg       [[buffer(3)]], // [256, 512, 32] BF16
    device const ushort* Bg       [[buffer(4)]],
    device const uint*   Wu       [[buffer(5)]],
    device const ushort* Su       [[buffer(6)]],
    device const ushort* Bu       [[buffer(7)]],
    device half*         moe_act  [[buffer(8)]], // [9, 512]
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (512, 8)
    uint lid                      [[thread_index_in_simdgroup]])    // 0..31
{
    uint row = tg_id.x;
    uint e_slot = tg_id.y;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    float gv = 0.0f, uv = 0.0f;

    uint eid = top_idx[e_slot];
    uint64_t e_off_w = uint64_t(eid) * (512 * 384) + uint64_t(row) * 384;
    uint64_t e_off_s = uint64_t(eid) * (512 * 32)  + uint64_t(row) * 32;
    device const uint*   pWg = Wg + e_off_w;
    device const ushort* pSg = Sg + e_off_s;
    device const ushort* pBg = Bg + e_off_s;
    device const uint*   pWu = Wu + e_off_w;
    device const ushort* pSu = Su + e_off_s;
    device const ushort* pBu = Bu + e_off_s;

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        uint wc = g * 12 + w_sub * 3;

        half4 mg = dot_q6_16(pWg + wc, x0, x1, x2, x3);
        gv = fma(bf16_to_f32(pSg[g]), float(mg.x + mg.y) + float(mg.z + mg.w),
             fma(bf16_to_f32(pBg[g]), sx, gv));

        half4 mu = dot_q6_16(pWu + wc, x0, x1, x2, x3);
        uv = fma(bf16_to_f32(pSu[g]), float(mu.x + mu.y) + float(mu.z + mu.w),
             fma(bf16_to_f32(pBu[g]), sx, uv));
    }
    gv = simd_sum(gv);
    uv = simd_sum(uv);
    if (lid == 0) {
        moe_act[e_slot * 512 + row] = half(fast_silu(gv) * uv);
    }
}

// ZERO-BARRIER, ZERO-LOOP, k5c_2r_32 MoE Down9 + Reduce + HC-Inject!
// 1024 TGs x 32 threads (2 rows/TG = 2048 rows, 32 lanes x uint4 = ENTIRE 512-elem row!)
kernel void moe_down9_reduce_hc_inject_q8(
    device const half*   moe_act   [[buffer(0)]], // [9, 512] half
    device const uint*   top_idx   [[buffer(1)]],
    device const float*  top_w     [[buffer(2)]],
    device const float*  shared_w  [[buffer(3)]],
    device const uint*   Wd        [[buffer(4)]], // [256, 2048, 128]
    device const ushort* Sd        [[buffer(5)]], // [256, 2048, 8]
    device const ushort* Bd        [[buffer(6)]],
    device const uint*   Wsh       [[buffer(7)]], // [2048, 128]
    device const ushort* Ssh       [[buffer(8)]], // [2048, 8]
    device const ushort* Bsh       [[buffer(9)]],
    device const float*  inject_w  [[buffer(10)]],
    device float*        hc_state  [[buffer(11)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // 0..1023
    uint lid                       [[thread_index_in_simdgroup]])    // 0..31 (ZERO barriers!)
{
    uint row0 = tg_id * 2;
    uint g    = lid >> 2; // 0..7
    uint kb   = lid * 16;
    uint wc   = lid * 4;

    float t0 = 0.0f, t1 = 0.0f;

    for (uint e = 0; e < 8; ++e) {
        device const half4* xp = (device const half4*)(moe_act + e * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        uint eid = top_idx[e];
        float ew = top_w[e];
        uint64_t ew_base = uint64_t(eid) * (2048 * 128) + uint64_t(row0) * 128 + wc;
        uint64_t es_base = uint64_t(eid) * (2048 * 8)   + uint64_t(row0) * 8   + g;

        uint4 p0 = *(device const uint4*)(Wd + ew_base);
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        t0 = fma(ew, fma(bf16_to_f32(Sd[es_base]), float(m0.x + m0.y) + float(m0.z + m0.w),
                         bf16_to_f32(Bd[es_base]) * sx), t0);

        uint4 p1 = *(device const uint4*)(Wd + ew_base + 128);
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        t1 = fma(ew, fma(bf16_to_f32(Sd[es_base + 8]), float(m1.x + m1.y) + float(m1.z + m1.w),
                         bf16_to_f32(Bd[es_base + 8]) * sx), t1);
    }

    // Shared expert (e == 8)
    {
        device const half4* xp = (device const half4*)(moe_act + 8 * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        float sw = shared_w[0];
        uint64_t w_base = uint64_t(row0) * 128 + wc;
        uint64_t s_base = uint64_t(row0) * 8   + g;

        uint4 p0 = *(device const uint4*)(Wsh + w_base);
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        t0 = fma(sw, fma(bf16_to_f32(Ssh[s_base]), float(m0.x + m0.y) + float(m0.z + m0.w),
                         bf16_to_f32(Bsh[s_base]) * sx), t0);

        uint4 p1 = *(device const uint4*)(Wsh + w_base + 128);
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        t1 = fma(sw, fma(bf16_to_f32(Ssh[s_base + 8]), float(m1.x + m1.y) + float(m1.z + m1.w),
                         bf16_to_f32(Bsh[s_base + 8]) * sx), t1);
    }

    t0 = simd_sum(t0);
    t1 = simd_sum(t1);

    if (lid == 0) {
        float4 iw = *(device const float4*)inject_w;
        hc_state[0 * 2048 + row0]     += t0 * iw.x;
        hc_state[1 * 2048 + row0]     += t0 * iw.y;
        hc_state[2 * 2048 + row0]     += t0 * iw.z;
        hc_state[3 * 2048 + row0]     += t0 * iw.w;
        hc_state[0 * 2048 + row0 + 1] += t1 * iw.x;
        hc_state[1 * 2048 + row0 + 1] += t1 * iw.y;
        hc_state[2 * 2048 + row0 + 1] += t1 * iw.z;
        hc_state[3 * 2048 + row0 + 1] += t1 * iw.w;
    }
}

// Q4 Routed (e=0..7) + Q8 Shared (e=8) MoE Down9 + Reduce + HC-Inject for M=1 decode
// 1024 TGs x 32 threads (2 rows/TG = 2048 rows)
kernel void moe_down9_reduce_hc_inject_q4(
    device const half*   moe_act   [[buffer(0)]], // [9, 512] half
    device const uint*   top_idx   [[buffer(1)]],
    device const float*  top_w     [[buffer(2)]],
    device const float*  shared_w  [[buffer(3)]],
    device const uint*   Wd        [[buffer(4)]], // Q4 [256, 2048, 64]
    device const ushort* Sd        [[buffer(5)]], // [256, 2048, 8]
    device const ushort* Bd        [[buffer(6)]],
    device const uint*   Wsh       [[buffer(7)]], // Q8 [2048, 128]
    device const ushort* Ssh       [[buffer(8)]], // [2048, 8]
    device const ushort* Bsh       [[buffer(9)]],
    device const float*  inject_w  [[buffer(10)]],
    device float*        hc_state  [[buffer(11)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // 0..1023
    uint lid                       [[thread_index_in_simdgroup]])    // 0..31
{
    uint row0 = tg_id * 2;
    uint g    = lid >> 2; // 0..7
    uint kb   = lid * 16;
    uint wc4  = lid * 2;
    uint wc8  = lid * 4;

    float t0 = 0.0f, t1 = 0.0f;

    for (uint e = 0; e < 8; ++e) {
        device const half4* xp = (device const half4*)(moe_act + e * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w);
        half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w);

        uint eid = top_idx[e];
        float ew = top_w[e];
        uint64_t ew_base = uint64_t(eid) * (2048 * 64) + uint64_t(row0) * 64 + wc4;
        uint64_t es_base = uint64_t(eid) * (2048 * 8)  + uint64_t(row0) * 8  + g;

        half4 m0 = dot_q4_16(*(device const uint2*)(Wd + ew_base), xe0, xo0, xe1, xo1);
        t0 = fma(ew, fma(bf16_to_f32(Sd[es_base]), float(m0.x + m0.y) + float(m0.z + m0.w),
                         bf16_to_f32(Bd[es_base]) * sx), t0);

        half4 m1 = dot_q4_16(*(device const uint2*)(Wd + ew_base + 64), xe0, xo0, xe1, xo1);
        t1 = fma(ew, fma(bf16_to_f32(Sd[es_base + 8]), float(m1.x + m1.y) + float(m1.z + m1.w),
                         bf16_to_f32(Bd[es_base + 8]) * sx), t1);
    }

    // Shared expert (e == 8, Q8)
    {
        device const half4* xp = (device const half4*)(moe_act + 8 * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        float sw = shared_w[0];
        uint64_t w_base = uint64_t(row0) * 128 + wc8;
        uint64_t s_base = uint64_t(row0) * 8   + g;

        uint4 p0 = *(device const uint4*)(Wsh + w_base);
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        t0 = fma(sw, fma(bf16_to_f32(Ssh[s_base]), float(m0.x + m0.y) + float(m0.z + m0.w),
                         bf16_to_f32(Bsh[s_base]) * sx), t0);

        uint4 p1 = *(device const uint4*)(Wsh + w_base + 128);
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        t1 = fma(sw, fma(bf16_to_f32(Ssh[s_base + 8]), float(m1.x + m1.y) + float(m1.z + m1.w),
                         bf16_to_f32(Bsh[s_base + 8]) * sx), t1);
    }

    t0 = simd_sum(t0);
    t1 = simd_sum(t1);

    if (lid == 0) {
        float4 iw = *(device const float4*)inject_w;
        hc_state[0 * 2048 + row0]     += t0 * iw.x;
        hc_state[1 * 2048 + row0]     += t0 * iw.y;
        hc_state[2 * 2048 + row0]     += t0 * iw.z;
        hc_state[3 * 2048 + row0]     += t0 * iw.w;
        hc_state[0 * 2048 + row0 + 1] += t1 * iw.x;
        hc_state[1 * 2048 + row0 + 1] += t1 * iw.y;
        hc_state[2 * 2048 + row0 + 1] += t1 * iw.z;
        hc_state[3 * 2048 + row0 + 1] += t1 * iw.w;
    }
}

// Q6 Routed (e=0..7, [256, 2048, 96]) + Q8 Shared (e=8) MoE Down9 + Reduce + HC-Inject for M=1 decode
kernel void moe_down9_reduce_hc_inject_q6(
    device const half*   moe_act   [[buffer(0)]], // [9, 512] half
    device const uint*   top_idx   [[buffer(1)]],
    device const float*  top_w     [[buffer(2)]],
    device const float*  shared_w  [[buffer(3)]],
    device const uint*   Wd        [[buffer(4)]], // Q6 [256, 2048, 96]
    device const ushort* Sd        [[buffer(5)]], // [256, 2048, 8]
    device const ushort* Bd        [[buffer(6)]],
    device const uint*   Wsh       [[buffer(7)]], // Q8 [2048, 128]
    device const ushort* Ssh       [[buffer(8)]], // [2048, 8]
    device const ushort* Bsh       [[buffer(9)]],
    device const float*  inject_w  [[buffer(10)]],
    device float*        hc_state  [[buffer(11)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // 0..1023
    uint lid                       [[thread_index_in_simdgroup]])    // 0..31
{
    uint row0 = tg_id * 2;
    uint g    = lid >> 2; // 0..7
    uint kb   = lid * 16;
    uint wc6  = lid * 3;
    uint wc8  = lid * 4;

    float t0 = 0.0f, t1 = 0.0f;

    for (uint e = 0; e < 8; ++e) {
        device const half4* xp = (device const half4*)(moe_act + e * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        uint eid = top_idx[e];
        float ew = top_w[e];
        uint64_t ew_base = uint64_t(eid) * (2048 * 96) + uint64_t(row0) * 96 + wc6;
        uint64_t es_base = uint64_t(eid) * (2048 * 8)  + uint64_t(row0) * 8  + g;

        half4 m0 = dot_q6_16(Wd + ew_base, x0, x1, x2, x3);
        t0 = fma(ew, fma(bf16_to_f32(Sd[es_base]), float(m0.x + m0.y) + float(m0.z + m0.w),
                         bf16_to_f32(Bd[es_base]) * sx), t0);

        half4 m1 = dot_q6_16(Wd + ew_base + 96, x0, x1, x2, x3);
        t1 = fma(ew, fma(bf16_to_f32(Sd[es_base + 8]), float(m1.x + m1.y) + float(m1.z + m1.w),
                         bf16_to_f32(Bd[es_base + 8]) * sx), t1);
    }

    // Shared expert (e == 8, Q8)
    {
        device const half4* xp = (device const half4*)(moe_act + 8 * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        float sw = shared_w[0];
        uint64_t w_base = uint64_t(row0) * 128 + wc8;
        uint64_t s_base = uint64_t(row0) * 8   + g;

        uint4 p0 = *(device const uint4*)(Wsh + w_base);
        half4 m0 = fma(x0, half4(as_type<uchar4>(p0.x)), fma(x1, half4(as_type<uchar4>(p0.y)),
                   fma(x2, half4(as_type<uchar4>(p0.z)), x3 * half4(as_type<uchar4>(p0.w)))));
        t0 = fma(sw, fma(bf16_to_f32(Ssh[s_base]), float(m0.x + m0.y) + float(m0.z + m0.w),
                         bf16_to_f32(Bsh[s_base]) * sx), t0);

        uint4 p1 = *(device const uint4*)(Wsh + w_base + 128);
        half4 m1 = fma(x0, half4(as_type<uchar4>(p1.x)), fma(x1, half4(as_type<uchar4>(p1.y)),
                   fma(x2, half4(as_type<uchar4>(p1.z)), x3 * half4(as_type<uchar4>(p1.w)))));
        t1 = fma(sw, fma(bf16_to_f32(Ssh[s_base + 8]), float(m1.x + m1.y) + float(m1.z + m1.w),
                         bf16_to_f32(Bsh[s_base + 8]) * sx), t1);
    }

    t0 = simd_sum(t0);
    t1 = simd_sum(t1);

    if (lid == 0) {
        float4 iw = *(device const float4*)inject_w;
        hc_state[0 * 2048 + row0]     += t0 * iw.x;
        hc_state[1 * 2048 + row0]     += t0 * iw.y;
        hc_state[2 * 2048 + row0]     += t0 * iw.z;
        hc_state[3 * 2048 + row0]     += t0 * iw.w;
        hc_state[0 * 2048 + row0 + 1] += t1 * iw.x;
        hc_state[1 * 2048 + row0 + 1] += t1 * iw.y;
        hc_state[2 * 2048 + row0 + 1] += t1 * iw.z;
        hc_state[3 * 2048 + row0 + 1] += t1 * iw.w;
    }
}

// ============================================================================
// 8. Fused LM-Head Peak-BW Q8 GEMV (k5b_4r_64 -> 729 GB/s!) + Block Argmax!
//    Grid: ceil(V / 16) = 15520 TGs x 128 threads (4 SGs x 4 rows/SG = 16 rows/TG)
//    OR ceil(V / 8) = 31040 TGs x 64 threads (2 SGs x 4 rows/SG = 8 rows/TG -> 729 GB/s!)
// ============================================================================
kernel void lm_head_argmax_stage1_q8(
    device const half*   x_h        [[buffer(0)]],
    device const uint*   W          [[buffer(1)]], // [V, 512]
    device const ushort* S          [[buffer(2)]], // [V, 32]
    device const ushort* B          [[buffer(3)]], // [V, 32]
    device float*        logits_out [[buffer(4)]],
    device float*        blk_val    [[buffer(5)]],
    device uint*         blk_idx    [[buffer(6)]],
    constant uint&       V          [[buffer(7)]],
    constant uint&       save_logits[[buffer(8)]],
    uint tg_id                      [[threadgroup_position_in_grid]], // 0..31039 (8 rows/TG)
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint row0 = (tg_id * 2 + sg_id) * 4;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;

    float best_v = -3.4e38f;
    uint  best_i = 0;

    if (row0 < V) {
        uint r0 = row0, r1 = min(row0 + 1, V - 1), r2 = min(row0 + 2, V - 1), r3 = min(row0 + 3, V - 1);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16;
            device const half4* xp = (device const half4*)(x_h + kb);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 xs = (x0 + x1) + (x2 + x3);
            float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
            uint wc = kb >> 2;
            #define LM_H4(ACC, R) { \
                uint4 p = *(device const uint4*)(W + uint64_t(R) * 512 + wc); \
                uint64_t so = uint64_t(R) * 32 + g; \
                half4 m = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)), \
                          fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w))))); \
                ACC = fma(bf16_to_f32(S[so]), float(m.x + m.y) + float(m.z + m.w), \
                      fma(bf16_to_f32(B[so]), sx, ACC)); \
            }
            LM_H4(a0, r0); LM_H4(a1, r1); LM_H4(a2, r2); LM_H4(a3, r3);
            #undef LM_H4
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lid == 0) {
            float vals[4] = {a0, a1, a2, a3};
            for (uint i = 0; i < 4 && (row0 + i) < V; ++i) {
                if (save_logits) logits_out[row0 + i] = vals[i];
                if (vals[i] > best_v) { best_v = vals[i]; best_i = row0 + i; }
            }
        }
    }

    threadgroup float sg_v[2];
    threadgroup uint  sg_i[2];
    if (lid == 0) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) {
        if (sg_v[1] > sg_v[0]) { blk_val[tg_id] = sg_v[1]; blk_idx[tg_id] = sg_i[1]; }
        else                   { blk_val[tg_id] = sg_v[0]; blk_idx[tg_id] = sg_i[0]; }
    }
}

// Q6 (bits=6, gs=64) LM Head Stage 1 (8 rows/TG, 64 threads -> same n_blks as Q8, 25% less DRAM!)
kernel void lm_head_argmax_stage1_q6(
    device const half*   x_h        [[buffer(0)]],
    device const uint*   W          [[buffer(1)]], // [V, 384] U32
    device const ushort* S          [[buffer(2)]], // [V, 32] BF16
    device const ushort* B          [[buffer(3)]], // [V, 32] BF16
    device float*        logits_out [[buffer(4)]],
    device float*        blk_val    [[buffer(5)]],
    device uint*         blk_idx    [[buffer(6)]],
    constant uint&       V          [[buffer(7)]],
    constant uint&       save_logits[[buffer(8)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 2 + sg_id) * 4;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;

    float best_v = -3.4e38f;
    uint  best_i = 0;

    if (row0 < V) {
        uint r0 = row0, r1 = min(row0 + 1, V - 1), r2 = min(row0 + 2, V - 1), r3 = min(row0 + 3, V - 1);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint g = g_sub; g < 32; g += 8) {
            uint kb = g * 64 + w_sub * 16;
            device const half4* xp = (device const half4*)(x_h + kb);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 xs = (x0 + x1) + (x2 + x3);
            float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
            uint wc = g * 12 + w_sub * 3;
            #define LM_H6(ACC, R) { \
                device const uint* wp = W + uint64_t(R) * 384 + wc; \
                half4 v0, v1, v2, v3; \
                unpack_q6_16(wp[0], wp[1], wp[2], v0, v1, v2, v3); \
                uint64_t so = uint64_t(R) * 32 + g; \
                half4 m = fma(x0, v0, fma(x1, v1, fma(x2, v2, x3 * v3))); \
                ACC = fma(bf16_to_f32(S[so]), float(m.x + m.y) + float(m.z + m.w), \
                      fma(bf16_to_f32(B[so]), sx, ACC)); \
            }
            LM_H6(a0, r0); LM_H6(a1, r1); LM_H6(a2, r2); LM_H6(a3, r3);
            #undef LM_H6
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lid == 0) {
            float vals[4] = {a0, a1, a2, a3};
            for (uint i = 0; i < 4 && (row0 + i) < V; ++i) {
                if (save_logits) logits_out[row0 + i] = vals[i];
                if (vals[i] > best_v) { best_v = vals[i]; best_i = row0 + i; }
            }
        }
    }

    threadgroup float sg_v[2];
    threadgroup uint  sg_i[2];
    if (lid == 0) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) {
        if (sg_v[1] > sg_v[0]) { blk_val[tg_id] = sg_v[1]; blk_idx[tg_id] = sg_i[1]; }
        else                   { blk_val[tg_id] = sg_v[0]; blk_idx[tg_id] = sg_i[0]; }
    }
}

kernel void lm_head_argmax_stage2(
    device const float* blk_val [[buffer(0)]],
    device const uint*  blk_idx [[buffer(1)]],
    device uint*        out_tok [[buffer(2)]],
    device float*       out_val [[buffer(3)]],
    constant uint&      n_blks  [[buffer(4)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    float bv = -3.4e38f;
    uint  bi = 0;
    for (uint i = tid; i < n_blks; i += 256) {
        float v = blk_val[i];
        if (v > bv) { bv = v; bi = blk_idx[i]; }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint  oi = simd_shuffle_down(bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lid == 0) { sg_v[sg_id] = bv; sg_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float fv = (lid < 8) ? sg_v[lid] : -3.4e38f;
        uint  fi = (lid < 8) ? sg_i[lid] : 0u;
        for (uint off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(fv, off);
            uint  oi = simd_shuffle_down(fi, off);
            if (ov > fv) { fv = ov; fi = oi; }
        }
        if (lid == 0) { out_tok[0] = fi; out_val[0] = fv; }
    }
}

// Tiny helper: cast float[N] -> half[N] (used only once for PLE emb [2048]!)
kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint tid                [[thread_position_in_grid]])
{
    if (tid < N) dst[tid] = half(src[tid]);
}

// ============================================================================
// 9. INT8 Symmetric KV Cache Variants (2x smaller KV + 2x less KV read BW!)
//    Per-head-per-token scale stored as half in k_scale[h * max_seq + pos]
// ============================================================================
kernel void attn_prep_all_m1_i8(
    device const float*  q_raw       [[buffer(0)]],
    device const float*  k_raw       [[buffer(1)]],
    device const float*  v_raw       [[buffer(2)]],
    device const float*  qk_idx_raw  [[buffer(3)]],
    device const ushort* q_norm      [[buffer(4)]],
    device const ushort* k_norm      [[buffer(5)]],
    device const ushort* idx_q_norm  [[buffer(6)]],
    device const ushort* idx_k_norm  [[buffer(7)]],
    device float*        q_out       [[buffer(8)]],
    device float*        gate_out    [[buffer(9)]],
    device char*         k_cache     [[buffer(10)]],
    device char*         v_cache     [[buffer(11)]],
    device half*         k_scale     [[buffer(12)]],
    device half*         v_scale     [[buffer(13)]],
    device float*        iq_out      [[buffer(14)]],
    device half*         raw_k_cache [[buffer(15)]],
    device half*         blk_k_cache [[buffer(16)]],
    constant uint&       pos         [[buffer(17)]],
    constant uint&       max_seq     [[buffer(18)]],
    constant float&      theta       [[buffer(19)]],
    constant float&      eps         [[buffer(20)]],
    constant int&        rope_delta  [[buffer(21)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    threadgroup float sg_buf[8];
    threadgroup float sg_buf2[8];
    threadgroup float s_buf[256];

    if (tg_id < 16) {
        uint h = tg_id;
        float qv = q_raw[h * 512 + tid];
        gate_out[h * 256 + tid] = q_raw[h * 512 + 256 + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = qv * sg_buf[0] * bf16_to_f32(q_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(int(pos) + rope_delta);
        if (tid < 32) {
            float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = rpos / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[h * 256 + tid] = ov;
    } else if (tg_id < 18) {
        uint h = tg_id - 16;
        float kv = k_raw[h * 256 + tid];
        float vv = v_raw[h * 256 + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = kv * sg_buf[0] * bf16_to_f32(k_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(int(pos) + rope_delta);
        if (tid < 32) {
            float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = rpos / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        float kmx = simd_max(abs(ov));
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
        k_cache[dst] = char(clamp(rint(ov / ks), -127.0f, 127.0f));
        v_cache[dst] = char(clamp(rint(vv / vs), -127.0f, 127.0f));
    } else {
        uint qsa_id = tg_id - 18;
        if (qsa_id < 4) {
            float qv = (tid < 128) ? qk_idx_raw[qsa_id * 128 + tid] : 0.0f;
            float ss = simd_sum(qv * qv);
            if (lid == 0) sg_buf[sg_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
                float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
                if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128) s_buf[tid] = qv * sg_buf[0] * bf16_to_f32(idx_q_norm[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128) {
                float ov = s_buf[tid];
                float rpos = float(int(pos) + rope_delta);
                if (tid < 32) {
                    float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
                    ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
                } else if (tid < 64) {
                    uint i = tid - 32;
                    float ang = rpos / pow(theta, float(2 * i) / 64.0f);
                    ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
                }
                iq_out[qsa_id * 128 + tid] = ov;
            }
        } else {
            float kv = (tid < 128) ? qk_idx_raw[4 * 128 + tid] : 0.0f;
            if (tid < 128) raw_k_cache[uint64_t(pos) * 128 + tid] = half(kv);
            if ((pos & 3u) == 3u) {
                uint blk = pos >> 2;
                uint b0 = blk << 2;
                float m = 0.0f;
                if (tid < 128) {
                    m = 0.25f * (float(raw_k_cache[uint64_t(b0 + 0) * 128 + tid]) +
                                 float(raw_k_cache[uint64_t(b0 + 1) * 128 + tid]) +
                                 float(raw_k_cache[uint64_t(b0 + 2) * 128 + tid]) + kv);
                }
                float ss = simd_sum(m * m);
                if (lid == 0) sg_buf[sg_id] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0) {
                    float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
                    if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128) s_buf[tid] = m * sg_buf[0] * bf16_to_f32(idx_k_norm[tid]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 128) {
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
            }
        }
    }
}

kernel void attn_gqa_sdpa_gated_i8(
    device const float* q_in       [[buffer(0)]],
    device const float* gate_in    [[buffer(1)]],
    device const char*  k_cache    [[buffer(2)]],
    device const char*  v_cache    [[buffer(3)]],
    device const half*  k_scale    [[buffer(4)]],
    device const half*  v_scale    [[buffer(5)]],
    device const uint*  sel_blocks [[buffer(6)]],
    device half*        out_h      [[buffer(7)]],
    constant uint&      seq_len    [[buffer(8)]],
    constant uint&      max_seq    [[buffer(9)]],
    constant uint&      use_sparse [[buffer(10)]],
    uint qh                        [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint kvh = qh >> 3;
    constexpr float scale = 0.0625f;

    device const float* q_ptr = q_in + qh * 256 + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;

    uint64_t sc_base = uint64_t(kvh) * max_seq;
    uint64_t kv_base = sc_base * 256;
    uint complete_toks = (seq_len >> 2) << 2;
    uint tail_toks = seq_len - complete_toks;
    uint total_iters = use_sparse ? (512u * 4u + tail_toks) : seq_len;

    for (uint idx = sg_id; idx < total_iters; idx += 8) {
        uint tok_pos = use_sparse
            ? ((idx < 2048u) ? ((sel_blocks[idx >> 2] << 2) + (idx & 3u)) : (complete_toks + (idx - 2048u)))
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
    out_h[qh * 256 + tid] = half(res * fast_sigmoid(gate_in[qh * 256 + tid]));
}
