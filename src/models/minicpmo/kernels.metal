#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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

static inline float fast_gelu_tanh(float x) {
    float x3 = x * x * x;
    float u = clamp(0.7978845608f * (x + 0.044715f * x3), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(u));
}

static inline float fast_gelu_exact(float x) {
    // Abramowitz & Stegun erf approximation (max error < 1.5e-7)
    float z = x * 0.7071067811865475f;
    float az = abs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = 1.0f - poly * exp(-az * az);
    if (z < 0.0f) erf_v = -erf_v;
    return 0.5f * x * (1.0f + erf_v);
}

// ============================================================================
// 1. Embedding Lookup (Q8 affine, group_size=64)
// ============================================================================
kernel void mc_embed_q8(
    device const uint*   W      [[buffer(0)]],
    device const ushort* S      [[buffer(1)]],
    device const ushort* B      [[buffer(2)]],
    device float*        x_out  [[buffer(3)]],
    constant uint&       tok_id [[buffer(4)]],
    constant uint&       D      [[buffer(5)]],
    uint tid                    [[thread_position_in_grid]])
{
    if (tid >= D) return;
    uint g = tid >> 6;
    uint word_idx = tid >> 2;
    uint byt = tid & 3;
    uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
    float sc = bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g]);
    float bi = bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    x_out[tid] = float((packed >> (8 * byt)) & 0xFFu) * sc + bi;
}

kernel void mc_embed_batch_mm_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_ids [[buffer(3)]],
    device float*        x_out   [[buffer(4)]],
    device const float*  mm_emb  [[buffer(5)]], // [N_mm, D] (vision + audio embeddings)
    device const int*    mm_idx  [[buffer(6)]], // [M]: -1 -> text, >=0 -> mm_emb row
    constant uint&       D       [[buffer(7)]],
    constant uint&       M       [[buffer(8)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    int idx = mm_idx[m];
    float val;
    if (idx >= 0) {
        val = mm_emb[uint64_t(idx) * D + d];
    } else {
        uint tok_id = tok_ids[m];
        uint g = d >> 6, word_idx = d >> 2, byt = d & 3;
        uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
        val = float((packed >> (8 * byt)) & 0xFFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
            + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    }
    x_out[uint64_t(m) * D + d] = val;
}

// ============================================================================
// 2. Single-Pass Register-Resident RMSNorm (M=1 and Batched)
//    Supports centered (norm_offset + w) RMSNorm used by Qwen3.5 / MiniCPM-o!
// ============================================================================
kernel void mc_rmsnorm_m1(
    device const float*  x_in       [[buffer(0)]],
    device const ushort* norm_w     [[buffer(1)]],
    device float*        norm_out   [[buffer(2)]],
    device half*         norm_out_h [[buffer(3)]],
    constant uint&       D          [[buffer(4)]],
    constant float&      eps        [[buffer(5)]],
    constant float&      norm_off   [[buffer(6)]],
    uint tid                        [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    // D=2048 -> 512 float4s / 256 threads = exactly 2 float4s per thread in registers!
    uint idx0 = tid << 2;
    uint idx1 = (tid + 256) << 2;
    float4 v0 = *(device const float4*)(x_in + idx0);
    float4 v1 = *(device const float4*)(x_in + idx1);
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
    float4 w0 = float4(bf16_to_f32(nw0.x), bf16_to_f32(nw0.y), bf16_to_f32(nw0.z), bf16_to_f32(nw0.w)) + norm_off;
    float4 nv0 = v0 * inv_rms * w0;
    *(device float4*)(norm_out + idx0) = nv0;
    *(device half4*)(norm_out_h + idx0) = half4(nv0);

    ushort4 nw1 = *(device const ushort4*)(norm_w + idx1);
    float4 w1 = float4(bf16_to_f32(nw1.x), bf16_to_f32(nw1.y), bf16_to_f32(nw1.z), bf16_to_f32(nw1.w)) + norm_off;
    float4 nv1 = v1 * inv_rms * w1;
    *(device float4*)(norm_out + idx1) = nv1;
    *(device half4*)(norm_out_h + idx1) = half4(nv1);
}

kernel void mc_rmsnorm_batch(
    device const float*  x_in     [[buffer(0)]],
    device const ushort* norm_w   [[buffer(1)]],
    device float*        norm_out [[buffer(2)]],
    constant uint&       D        [[buffer(3)]],
    constant float&      eps      [[buffer(4)]],
    constant float&      norm_off [[buffer(5)]],
    uint m                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * D;
    float ss = 0.0f;
    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        float4 v = *(device const float4*)(x_in + base + (v4 << 2));
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_buf[0];

    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        uint idx = v4 << 2;
        float4 v = *(device const float4*)(x_in + base + idx);
        ushort4 nw = *(device const ushort4*)(norm_w + idx);
        float4 w = float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w)) + norm_off;
        *(device float4*)(norm_out + base + idx) = v * inv_rms * w;
    }
}

// ============================================================================
// 3. PEAK-BANDWIDTH M1 ULTRA Q8 GEMV (k5c_2r_32 / k5a_2r_64 -> 600+ GB/s!)
// ============================================================================
kernel void mc_qgemv_q8_g64(
    device const half*   x_h     [[buffer(0)]],
    device const uint*   W       [[buffer(1)]],
    device const ushort* S       [[buffer(2)]],
    device const ushort* B       [[buffer(3)]],
    device float*        out     [[buffer(4)]],
    constant uint&       N       [[buffer(5)]],
    constant uint&       K       [[buffer(6)]],
    constant uint&       op_mode [[buffer(7)]], // 0 = write, 1 = residual add
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint row0 = (tg_id * 2 + sg_id) * 2;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1, N - 1);

    uint n_groups = K >> 6;
    uint w_stride = K >> 2;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;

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
        } else {
            out[row0] += a0;
            if (row0 + 1 < N) out[row0 + 1] += a1;
        }
    }
}

struct Multi3Params {
    uint n0, n1, n2;
    uint tg1, tg2;
};

// Fused 3-Projection Q8 GEMV for Full-Attention Q/K/V (K=2048, 2 rows/TG, zero barriers!)
kernel void mc_qgemv_multi3_2048_q8(
    device const half*   x_h [[buffer(0)]],
    device const uint*   W0  [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* O0 [[buffer(4)]],
    device const uint*   W1  [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* O1 [[buffer(8)]],
    device const uint*   W2  [[buffer(9)]], device const ushort* S2 [[buffer(10)]],device const ushort* B2 [[buffer(11)]],device float* O2 [[buffer(12)]],
    constant Multi3Params& P [[buffer(13)]],
    uint tg_id               [[threadgroup_position_in_grid]],
    uint lid                 [[thread_index_in_simdgroup]])
{
    device const uint*   W;
    device const ushort* S;
    device const ushort* B;
    device float*        O;
    uint N, local_tg;
    if (tg_id < P.tg1)      { W = W0; S = S0; B = B0; O = O0; N = P.n0; local_tg = tg_id; }
    else if (tg_id < P.tg2) { W = W1; S = S1; B = B1; O = O1; N = P.n1; local_tg = tg_id - P.tg1; }
    else                    { W = W2; S = S2; B = B2; O = O2; N = P.n2; local_tg = tg_id - P.tg2; }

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
        O[row0] = a0;
        if (row0 + 1 < N) O[row0 + 1] = a1;
    }
}

struct Multi4Params {
    uint n0, n1, n2, n3;
    uint tg1, tg2, tg3;
    uint a_log_is_f32;
};

// FUSED Linear-Attn 4-Projection Q8 GEMV + Conv1d + SiLU + Decay + Beta!
kernel void mc_qgemv_multi4_lin_2048_q8(
    device const half*   x_h        [[buffer(0)]],
    device const uint*   W0         [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* conv_out [[buffer(4)]],
    device const uint*   W1         [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* z_out    [[buffer(8)]],
    device const uint*   W2         [[buffer(9)]], device const ushort* S2 [[buffer(10)]],device const ushort* B2 [[buffer(11)]],device float* decay_out[[buffer(12)]],
    device const uint*   W3         [[buffer(13)]],device const ushort* S3 [[buffer(14)]],device const ushort* B3 [[buffer(15)]],device float* beta_out [[buffer(16)]],
    constant Multi4Params& P        [[buffer(17)]],
    device float*        conv_state [[buffer(18)]], // [3, 8192]
    device const ushort* conv_w     [[buffer(19)]], // [8192, 4]
    device const uchar*  A_log_raw  [[buffer(20)]], // [32] F32 or BF16
    device const ushort* dt_bias    [[buffer(21)]], // [32] BF16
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
            float al0 = P.a_log_is_f32
                ? ((device const float*)A_log_raw)[row0]
                : bf16_to_f32(((device const ushort*)A_log_raw)[row0]);
            decay_out[row0] = exp(-exp(al0) * fast_softplus(a0 + bf16_to_f32(dt_bias[row0])));
            if (row0 + 1 < N) {
                uint r = row0 + 1;
                float al1 = P.a_log_is_f32
                    ? ((device const float*)A_log_raw)[r]
                    : bf16_to_f32(((device const ushort*)A_log_raw)[r]);
                decay_out[r] = exp(-exp(al1) * fast_softplus(a1 + bf16_to_f32(dt_bias[r])));
            }
        } else {
            beta_out[row0] = fast_sigmoid(a0);
            if (row0 + 1 < N) beta_out[row0 + 1] = fast_sigmoid(a1);
        }
    }
}

// ============================================================================
// 4. Gated DeltaNet (M=1 Decode & Batched Prefill)
// ============================================================================
kernel void mc_deltanet_rec_state_128tg(
    device const float* conv_out [[buffer(0)]],
    device const float* decay_in [[buffer(1)]],
    device const float* beta_in  [[buffer(2)]],
    device float*       state    [[buffer(3)]],
    device float*       y_raw    [[buffer(4)]],
    uint tg_id                   [[threadgroup_position_in_grid]], // 0..127
    uint tid                     [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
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

// Qwen3.5 GatedDeltaNet output norm uses SiLU gate: rmsnorm(y) * silu(z)!
kernel void mc_deltanet_rec_norm_32tg(
    device const float*  y_raw   [[buffer(0)]], // [4096]
    device const float*  z_in    [[buffer(1)]], // [4096]
    device const ushort* norm_w  [[buffer(2)]], // [128]
    device half*         y_out_h [[buffer(3)]], // [4096] half
    constant float&      eps     [[buffer(4)]],
    uint hv                      [[threadgroup_position_in_grid]], // 0..31
    uint lid                     [[thread_index_in_simdgroup]])    // 0..31
{
    uint idx = hv * 128 + lid * 4;
    float4 yv = *(device const float4*)(y_raw + idx);
    float inv = rsqrt(simd_sum(dot(yv, yv)) / 128.0f + eps);
    ushort4 nw = *(device const ushort4*)(norm_w + lid * 4);
    float4 zv = *(device const float4*)(z_in + idx);
    float4 ny = yv * inv * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w));
    *(device half4*)(y_out_h + idx) = half4(ny * float4(fast_silu(zv.x), fast_silu(zv.y), fast_silu(zv.z), fast_silu(zv.w)));
}

// Batched depthwise k=4 causal Conv1d + SiLU for prefill (M tokens, C=8192)
kernel void mc_deltanet_conv1d_batch(
    device const float*  qkv_in     [[buffer(0)]], // [M, 8192]
    device float*        conv_state [[buffer(1)]], // [3, 8192]
    device const ushort* conv_w     [[buffer(2)]], // [8192, 4]
    device float*        conv_out   [[buffer(3)]], // [M, 8192]
    constant uint&       M          [[buffer(4)]],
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
        conv_out[uint64_t(m) * 8192 + c] = fast_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    conv_state[0 * 8192 + c] = s0;
    conv_state[1 * 8192 + c] = s1;
    conv_state[2 * 8192 + c] = s2;
}

// Batched DeltaNet recurrent scan over M tokens: 128 TGs x 128 threads (4 blocks/head x 32 heads)
kernel void mc_deltanet_prefill_scan(
    device const float*  conv_out   [[buffer(0)]], // [M, 8192]
    device const float*  z_in       [[buffer(1)]], // [M, 4096]
    device const float*  a_in       [[buffer(2)]], // [M, 32]
    device const float*  b_in       [[buffer(3)]], // [M, 32]
    device const uchar*  A_log_raw  [[buffer(4)]], // [32]
    device const ushort* dt_bias    [[buffer(5)]], // [32]
    device const ushort* norm_w     [[buffer(6)]], // [128]
    device float*        state      [[buffer(7)]], // [32, 128, 128]
    device float*        y_out      [[buffer(8)]], // [M, 4096]
    constant uint&       M          [[buffer(9)]],
    constant float&      eps        [[buffer(10)]],
    constant uint&       a_log_f32  [[buffer(11)]],
    uint hv                         [[threadgroup_position_in_grid]], // 0..31
    uint tid                        [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint hk = hv >> 1;
    float A = exp(a_log_f32 ? ((device const float*)A_log_raw)[hv] : bf16_to_f32(((device const ushort*)A_log_raw)[hv]));
    float dtb = bf16_to_f32(dt_bias[hv]);
    float nw_t = bf16_to_f32(norm_w[tid]);

    threadgroup float s_q[128], s_k[128], s_y[128], sg_tmp[4], sg_tmp2[4];
    device float* st_head = state + hv * (128 * 128);

    // Keep 32 rows of state in registers? 32*4 = 128 floats would spill; stream from L2 per step.
    for (uint m = 0; m < M; ++m) {
        device const float* co = conv_out + uint64_t(m) * 8192;
        float qv = co[hk * 128 + tid];
        float kv = co[2048 + hk * 128 + tid];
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
                sg_tmp[2] = exp(-A * fast_softplus(a_in[uint64_t(m) * 32 + hv] + dtb));
                sg_tmp[3] = fast_sigmoid(b_in[uint64_t(m) * 32 + hv]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_q[tid] = qv * sg_tmp[0];
        s_k[tid] = kv * sg_tmp[1];
        float g = sg_tmp[2], beta = sg_tmp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 k4 = *(threadgroup const float4*)(s_k + lid * 4);
        float4 q4 = *(threadgroup const float4*)(s_q + lid * 4);
        device const float* v_head = co + 4096 + hv * 128;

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
        float zv = z_in[uint64_t(m) * 4096 + hv * 128 + tid];
        y_out[uint64_t(m) * 4096 + hv * 128 + tid] = (yv * sg_tmp[0] * nw_t) * fast_silu(zv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 5. Full GQA Attention (16Q / 2KV, head_dim=256, rotary_dim=64, gated output)
// ============================================================================
kernel void mc_attn_prep_m1(
    device const float*  q_raw    [[buffer(0)]], // [16, 512] interleaved [Q(256), gate(256)]
    device const float*  k_raw    [[buffer(1)]], // [2, 256]
    device const float*  v_raw    [[buffer(2)]], // [2, 256]
    device const ushort* q_norm   [[buffer(3)]], // [256]
    device const ushort* k_norm   [[buffer(4)]], // [256]
    device float*        q_out    [[buffer(5)]], // [16, 256]
    device float*        gate_out [[buffer(6)]], // [16, 256]
    device half*         k_cache  [[buffer(7)]], // [2, max_seq, 256]
    device half*         v_cache  [[buffer(8)]], // [2, max_seq, 256]
    constant uint&       pos      [[buffer(9)]],
    constant uint&       max_seq  [[buffer(10)]],
    constant float&      theta    [[buffer(11)]],
    constant float&      eps      [[buffer(12)]],
    constant float&      norm_off [[buffer(13)]],
    uint tg_id                    [[threadgroup_position_in_grid]], // 0..17 (16 Q + 2 KV)
    uint tid                      [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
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
        s_buf[tid] = qv * sg_buf[0] * (bf16_to_f32(q_norm[tid]) + norm_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(pos);
        if (tid < 32) {
            float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = rpos / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[h * 256 + tid] = ov;
    } else {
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
        s_buf[tid] = kv * sg_buf[0] * (bf16_to_f32(k_norm[tid]) + norm_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(pos);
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
    }
}

kernel void mc_attn_gqa_sdpa_gated_m1(
    device const float* q_in    [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half*  k_cache [[buffer(2)]],
    device const half*  v_cache [[buffer(3)]],
    device half*        out_h   [[buffer(4)]], // [4096] half
    constant uint&      seq_len [[buffer(5)]],
    constant uint&      max_seq [[buffer(6)]],
    uint qh                     [[threadgroup_position_in_grid]], // 0..15
    uint tid                    [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint kvh = qh >> 3;
    constexpr float scale = 0.0625f; // 1 / sqrt(256)

    device const float* q_ptr = q_in + qh * 256 + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;

    uint64_t kv_base = uint64_t(kvh) * max_seq * 256;
    for (uint tok_pos = sg_id; tok_pos < seq_len; tok_pos += 8) {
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

// Batched Full-Attention Prep: grid (18, M) x 256t
kernel void mc_attn_prep_batch(
    device const float*  q_raw     [[buffer(0)]], // [M, 8192]
    device const float*  k_raw     [[buffer(1)]], // [M, 512]
    device const float*  v_raw     [[buffer(2)]], // [M, 512]
    device const ushort* q_norm    [[buffer(3)]], // [256]
    device const ushort* k_norm    [[buffer(4)]], // [256]
    device float*        q_out     [[buffer(5)]], // [M, 4096]
    device float*        gate_out  [[buffer(6)]], // [M, 4096]
    device half*         k_cache   [[buffer(7)]], // [2, max_seq, 256]
    device half*         v_cache   [[buffer(8)]], // [2, max_seq, 256]
    constant uint&       start_pos [[buffer(9)]],
    constant uint&       max_seq   [[buffer(10)]],
    constant float&      theta     [[buffer(11)]],
    constant float&      eps       [[buffer(12)]],
    constant float&      norm_off  [[buffer(13)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]], // (0..17, 0..M-1)
    uint2 tid2                     [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m = tg_id.y;
    uint pos = start_pos + m;
    threadgroup float sg_buf[8];
    threadgroup float s_buf[256];

    if (tg_id.x < 16) {
        uint h = tg_id.x;
        device const float* qr = q_raw + uint64_t(m) * 8192 + h * 512;
        float qv = qr[tid];
        gate_out[uint64_t(m) * 4096 + h * 256 + tid] = qr[256 + tid];
        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = qv * sg_buf[0] * (bf16_to_f32(q_norm[tid]) + norm_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(pos);
        if (tid < 32) {
            float ang = rpos / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = rpos / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[uint64_t(m) * 4096 + h * 256 + tid] = ov;
    } else {
        uint h = tg_id.x - 16;
        device const float* kr = k_raw + uint64_t(m) * 512 + h * 256;
        device const float* vr = v_raw + uint64_t(m) * 512 + h * 256;
        float kv = kr[tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = kv * sg_buf[0] * (bf16_to_f32(k_norm[tid]) + norm_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = s_buf[tid];
        float rpos = float(pos);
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
        v_cache[dst] = half(vr[tid]);
    }
}

// Batched Causal GQA SDPA + Gate: grid (16, M) x 256t
kernel void mc_attn_gqa_sdpa_gated_batch(
    device const float* q_in      [[buffer(0)]], // [M, 4096]
    device const float* gate_in   [[buffer(1)]], // [M, 4096]
    device const half*  k_cache   [[buffer(2)]], // [2, max_seq, 256]
    device const half*  v_cache   [[buffer(3)]], // [2, max_seq, 256]
    device float*       out_f32   [[buffer(4)]], // [M, 4096]
    constant uint&      start_pos [[buffer(5)]],
    constant uint&      max_seq   [[buffer(6)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (qh=0..15, m=0..M-1)
    uint2 tid2                    [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint qh = tg_id.x;
    uint m = tg_id.y;
    uint kvh = qh >> 3;
    uint seq_len = start_pos + m + 1;
    constexpr float scale = 0.0625f;

    device const float* q_ptr = q_in + uint64_t(m) * 4096 + qh * 256 + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f;
    float l_sum = 0.0f;

    uint64_t kv_base = uint64_t(kvh) * max_seq * 256;
    for (uint tok_pos = sg_id; tok_pos < seq_len; tok_pos += 8) {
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
    uint64_t o_idx = uint64_t(m) * 4096 + qh * 256 + tid;
    out_f32[o_idx] = res * fast_sigmoid(gate_in[o_idx]);
}

// ============================================================================
// 6. MoE M=1 Decode (256 experts, top-8 + 1 shared expert, Q8_g64)
//    Supports BOTH Q8_g64 router (MLX-8bit pack) and BF16 router!
// ============================================================================
kernel void mc_moe_router_q8_and_shared_gate(
    device const half*   x_h        [[buffer(0)]], // [2048] half
    device const uint*   r_W        [[buffer(1)]], // Q8 [256, 512]
    device const ushort* r_S        [[buffer(2)]], // BF16 [256, 32]
    device const ushort* r_B        [[buffer(3)]], // BF16 [256, 32]
    device const uint*   sh_W       [[buffer(4)]], // Q8 [1, 512]
    device const ushort* sh_S       [[buffer(5)]], // BF16 [1, 32]
    device const ushort* sh_B       [[buffer(6)]], // BF16 [1, 32]
    device float*        logits_out [[buffer(7)]], // [256]
    device float*        shared_w   [[buffer(8)]], // [1]
    uint row                        [[threadgroup_position_in_grid]], // 0..255 router, 256 shared gate
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    threadgroup float s[4];
    uint g = sg_id * 8 + (lid >> 2); // 32 groups split across 4 SGs x 8 groups -> ZERO loop!
    uint w_sub = lid & 3;
    uint kb = g * 64 + w_sub * 16;
    device const half4* xp = (device const half4*)(x_h + kb);
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 xs = (x0 + x1) + (x2 + x3);
    float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

    uint4 p;
    ushort sc, bi;
    if (row == 256) {
        p = *(device const uint4*)(sh_W + (kb >> 2));
        sc = sh_S[g];
        bi = sh_B[g];
    } else {
        p = *(device const uint4*)(r_W + uint64_t(row) * 512 + (kb >> 2));
        sc = r_S[uint64_t(row) * 32 + g];
        bi = r_B[uint64_t(row) * 32 + g];
    }
    half4 m = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)),
              fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w)))));
    float a = bf16_to_f32(sc) * (float(m.x + m.y) + float(m.z + m.w)) + bf16_to_f32(bi) * sx;
    a = simd_sum(a);
    if (lid == 0) s[sg_id] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) {
        float tot = (s[0] + s[1]) + (s[2] + s[3]);
        if (row == 256) shared_w[0] = fast_sigmoid(tot);
        else            logits_out[row] = tot;
    }
}

kernel void mc_moe_router_bf16_and_shared_gate(
    device const half*   x_h        [[buffer(0)]],
    device const ushort* gate_w     [[buffer(1)]], // BF16 [256, 2048]
    device const uint*   sh_W       [[buffer(2)]],
    device const ushort* sh_S       [[buffer(3)]],
    device const ushort* sh_B       [[buffer(4)]],
    device float*        logits_out [[buffer(5)]],
    device float*        shared_w   [[buffer(6)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    threadgroup float s[4];
    if (row == 256) {
        uint g = sg_id * 8 + (lid >> 2);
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

// Top-8 softmax + norm_topk_prob=true (works for M=1 or M>1 with tg_id = m!)
kernel void mc_moe_topk8_fast(
    device const float* logits  [[buffer(0)]], // [M, 256]
    device uint*        top_idx [[buffer(1)]], // [M, 8]
    device float*       top_w   [[buffer(2)]], // [M, 8]
    uint m                      [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* lr = logits + uint64_t(m) * 256;
    float p[8];
    float lmax = -3.4e38f;
    for (uint j = 0; j < 8; ++j) {
        p[j] = lr[lid * 8 + j];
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
        top_idx[uint64_t(m) * 8 + lid] = chosen_i[lid];
        top_w[uint64_t(m) * 8 + lid] = chosen_w[lid] / max(w_tot, 1e-12f);
    }
}

// Concurrent shared-expert Gate + Up + SwiGLU (runs in parallel with router + topk8!)
// Grid: (512, 1, 1) x 32t -> writes moe_act[8 * 512 + row]
kernel void mc_moe_shared_gate_up_swiglu_q8(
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

// Grid: (512, 9, M) x 32t -> works for both M=1 decode (x_is_half=1) and M>1 prefill (x_is_half=0)!
kernel void mc_moe_all9_gate_up_swiglu_q8(
    device const uchar*  x_raw    [[buffer(0)]], // half[M, 2048] if x_is_half else float[M, 2048]
    device const uint*   top_idx  [[buffer(1)]], // [M, 8]
    device const uint*   Wg       [[buffer(2)]], // [256, 512, 512]
    device const ushort* Sg       [[buffer(3)]], // [256, 512, 32]
    device const ushort* Bg       [[buffer(4)]],
    device const uint*   Wu       [[buffer(5)]],
    device const ushort* Su       [[buffer(6)]],
    device const ushort* Bu       [[buffer(7)]],
    device const uint*   Wsg      [[buffer(8)]], // [512, 512]
    device const ushort* Ssg      [[buffer(9)]], // [512, 32]
    device const ushort* Bsg      [[buffer(10)]],
    device const uint*   Wsu      [[buffer(11)]],
    device const ushort* Ssu      [[buffer(12)]],
    device const ushort* Bsu      [[buffer(13)]],
    device half*         moe_act  [[buffer(14)]], // [M, 9, 512]
    constant uint&       x_is_h   [[buffer(15)]],
    uint3 tg_id                   [[threadgroup_position_in_grid]], // (512, 9, M)
    uint lid                      [[thread_index_in_simdgroup]])    // 0..31
{
    uint row = tg_id.x;
    uint e_slot = tg_id.y;
    uint m = tg_id.z;

    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    float gv = 0.0f, uv = 0.0f;

    uint eid = (e_slot < 8) ? top_idx[uint64_t(m) * 8 + e_slot] : 0u;
    uint64_t e_off_w = (e_slot < 8) ? (uint64_t(eid) * (512 * 512) + uint64_t(row) * 512) : (uint64_t(row) * 512);
    uint64_t e_off_s = (e_slot < 8) ? (uint64_t(eid) * (512 * 32)  + uint64_t(row) * 32)  : (uint64_t(row) * 32);
    device const uint*   pWg = (e_slot < 8) ? (Wg + e_off_w) : (Wsg + e_off_w);
    device const ushort* pSg = (e_slot < 8) ? (Sg + e_off_s) : (Ssg + e_off_s);
    device const ushort* pBg = (e_slot < 8) ? (Bg + e_off_s) : (Bsg + e_off_s);
    device const uint*   pWu = (e_slot < 8) ? (Wu + e_off_w) : (Wsu + e_off_w);
    device const ushort* pSu = (e_slot < 8) ? (Su + e_off_s) : (Ssu + e_off_s);
    device const ushort* pBu = (e_slot < 8) ? (Bu + e_off_s) : (Bsu + e_off_s);

    for (uint g = g_sub; g < 32; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        half4 x0, x1, x2, x3;
        if (x_is_h) {
            device const half4* xp = (device const half4*)(((device const half*)x_raw) + uint64_t(m) * 2048 + kb);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        } else {
            device const float4* xp = (device const float4*)(((device const float*)x_raw) + uint64_t(m) * 2048 + kb);
            x0 = half4(xp[0]); x1 = half4(xp[1]); x2 = half4(xp[2]); x3 = half4(xp[3]);
        }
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
        moe_act[(uint64_t(m) * 9 + e_slot) * 512 + row] = half(fast_silu(gv) * uv);
    }
}

// Grid: (1024, M) x 32t -> reduces all 9 experts and adds directly into residual x_state[M, 2048]!
kernel void mc_moe_down9_reduce_res_q8(
    device const half*   moe_act   [[buffer(0)]], // [M, 9, 512]
    device const uint*   top_idx   [[buffer(1)]], // [M, 8]
    device const float*  top_w     [[buffer(2)]], // [M, 8]
    device const float*  shared_w  [[buffer(3)]], // [M]
    device const uint*   Wd        [[buffer(4)]], // [256, 2048, 128]
    device const ushort* Sd        [[buffer(5)]], // [256, 2048, 8]
    device const ushort* Bd        [[buffer(6)]],
    device const uint*   Wsh       [[buffer(7)]], // [2048, 128]
    device const ushort* Ssh       [[buffer(8)]], // [2048, 8]
    device const ushort* Bsh       [[buffer(9)]],
    device float*        x_state   [[buffer(10)]], // [M, 2048] residual add
    uint2 tg_id                    [[threadgroup_position_in_grid]], // (0..1023, 0..M-1)
    uint lid                       [[thread_index_in_simdgroup]])    // 0..31
{
    uint row0 = tg_id.x * 2;
    uint m = tg_id.y;
    uint g  = lid >> 2; // 0..7
    uint kb = lid * 16;
    uint wc = lid * 4;

    float t0 = 0.0f, t1 = 0.0f;

    for (uint e = 0; e < 8; ++e) {
        device const half4* xp = (device const half4*)(moe_act + (uint64_t(m) * 9 + e) * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

        uint eid = top_idx[uint64_t(m) * 8 + e];
        float ew = top_w[uint64_t(m) * 8 + e];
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
        device const half4* xp = (device const half4*)(moe_act + (uint64_t(m) * 9 + 8) * 512 + kb);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 xs = (x0 + x1) + (x2 + x3);
        float sx = float(xs.x + xs.y) + float(xs.z + xs.w);
        float sw = shared_w[m];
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
        x_state[uint64_t(m) * 2048 + row0]     += t0;
        x_state[uint64_t(m) * 2048 + row0 + 1] += t1;
    }
}

// Batched MoE Router (Q8 or BF16) + Shared Gate for Prefill (grid: (257, M) x 128t)
kernel void mc_moe_router_batch_q8(
    device const float*  x          [[buffer(0)]], // [M, 2048]
    device const uint*   r_W        [[buffer(1)]],
    device const ushort* r_S        [[buffer(2)]],
    device const ushort* r_B        [[buffer(3)]],
    device const uint*   sh_W       [[buffer(4)]],
    device const ushort* sh_S       [[buffer(5)]],
    device const ushort* sh_B       [[buffer(6)]],
    device float*        logits_out [[buffer(7)]], // [M, 256]
    device float*        shared_w   [[buffer(8)]], // [M]
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (row=0..256, m=0..M-1)
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint row = tg_id.x;
    uint m = tg_id.y;
    threadgroup float s[4];
    uint g = sg_id * 8 + (lid >> 2);
    uint w_sub = lid & 3;
    uint kb = g * 64 + w_sub * 16;
    device const float4* xp = (device const float4*)(x + uint64_t(m) * 2048 + kb);
    half4 x0 = half4(xp[0]), x1 = half4(xp[1]), x2 = half4(xp[2]), x3 = half4(xp[3]);
    half4 xs = (x0 + x1) + (x2 + x3);
    float sx = float(xs.x + xs.y) + float(xs.z + xs.w);

    uint4 p;
    ushort sc, bi;
    if (row == 256) {
        p = *(device const uint4*)(sh_W + (kb >> 2));
        sc = sh_S[g]; bi = sh_B[g];
    } else {
        p = *(device const uint4*)(r_W + uint64_t(row) * 512 + (kb >> 2));
        sc = r_S[uint64_t(row) * 32 + g]; bi = r_B[uint64_t(row) * 32 + g];
    }
    half4 mv = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)),
               fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w)))));
    float a = bf16_to_f32(sc) * (float(mv.x + mv.y) + float(mv.z + mv.w)) + bf16_to_f32(bi) * sx;
    a = simd_sum(a);
    if (lid == 0) s[sg_id] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) {
        float tot = (s[0] + s[1]) + (s[2] + s[3]);
        if (row == 256) shared_w[m] = fast_sigmoid(tot);
        else            logits_out[uint64_t(m) * 256 + row] = tot;
    }
}

// ============================================================================
// 7. Hardware AMX simdgroup_half8x8 64x64 Q8 Prefill GEMM (8 KB union SRAM)
// ============================================================================
kernel void mc_qgemm_prefill_sgmm64_q8(
    device const float*  x       [[buffer(0)]], // [M, K]
    device const uint*   W       [[buffer(1)]], // [N, K/4]
    device const ushort* S       [[buffer(2)]], // [N, K/64]
    device const ushort* B       [[buffer(3)]], // [N, K/64]
    device float*        out     [[buffer(4)]], // [M, N]
    constant uint&       N       [[buffer(5)]],
    constant uint&       K       [[buffer(6)]],
    constant uint&       M       [[buffer(7)]],
    constant uint&       op_mode [[buffer(8)]], // 0 = write, 1 = residual add
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (ceil(N/64), ceil(M/64))
    uint2 tid2                   [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    uint n0 = tg_id.x * 64;
    uint m0 = tg_id.y * 64;
    uint n_groups = K >> 6;
    uint w_stride = K >> 2;

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1;

    threadgroup union {
        struct {
            half sA[64 * 32];
            half sB[64 * 32];
        } ab;
        float sC[64 * 32];
    } smem;

    simdgroup_float8x8 C[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 1;
    uint c0 = (tid & 1) * 16;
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

    // Store left 32 cols (sg_n == 0), then right 32 cols (sg_n == 1) through 8 KB sC
    for (uint pass = 0; pass < 2; ++pass) {
        if (sg_n == pass) {
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(C[i][j], smem.sC + (sg_m * 32 + i * 8) * 32 + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint elem = tid; elem < 64 * 32; elem += 128) {
            uint lm = elem >> 5;
            uint ln = (elem & 31) + pass * 32;
            uint gm = m0 + lm;
            uint gn = n0 + ln;
            if (gm < M && gn < N) {
                float v = smem.sC[elem];
                if (op_mode == 0) out[uint64_t(gm) * N + gn] = v;
                else              out[uint64_t(gm) * N + gn] += v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. Fused LM-Head Peak-BW Q8 GEMV (k5b_4r_64) + Block Argmax!
// ============================================================================
kernel void mc_lm_head_argmax_stage1_q8(
    device const half*   x_h         [[buffer(0)]],
    device const uint*   W           [[buffer(1)]], // [V, 512]
    device const ushort* S           [[buffer(2)]], // [V, 32]
    device const ushort* B           [[buffer(3)]], // [V, 32]
    device float*        logits_out  [[buffer(4)]],
    device float*        blk_val     [[buffer(5)]],
    device uint*         blk_idx     [[buffer(6)]],
    constant uint&       V           [[buffer(7)]],
    constant uint&       save_logits [[buffer(8)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                         [[thread_index_in_simdgroup]])      // 0..31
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
            #define MC_LM_H4(ACC, R) { \
                uint4 p = *(device const uint4*)(W + uint64_t(R) * 512 + wc); \
                uint64_t so = uint64_t(R) * 32 + g; \
                half4 m = fma(x0, half4(as_type<uchar4>(p.x)), fma(x1, half4(as_type<uchar4>(p.y)), \
                          fma(x2, half4(as_type<uchar4>(p.z)), x3 * half4(as_type<uchar4>(p.w))))); \
                ACC = fma(bf16_to_f32(S[so]), float(m.x + m.y) + float(m.z + m.w), \
                      fma(bf16_to_f32(B[so]), sx, ACC)); \
            }
            MC_LM_H4(a0, r0); MC_LM_H4(a1, r1); MC_LM_H4(a2, r2); MC_LM_H4(a3, r3);
            #undef MC_LM_H4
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

kernel void mc_lm_head_argmax_stage2(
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

// ============================================================================
// 9. Omni Multimodal Kernels (Vision SigLIP + Audio Whisper + TTS 20L Llama)
// ============================================================================
struct Bf16GemmParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint act_mode; // 0=none, 1=gelu_tanh, 2=gelu_exact, 3=silu
    uint add_res;  // 0=overwrite, 1=out += val
    uint w_is_f32; // 0=BF16, 1=FP32
};

// General BF16/FP32 Linear: out[M, N] = x[M, K] @ W[N, K]^T + bias[N]
// Grid: (ceil(N/32), ceil(M/32)) x 128t (Hardware AMX simdgroup_half8x8)
kernel void mc_bf16_gemm(
    device const float* x       [[buffer(0)]],
    device const uchar* W_raw   [[buffer(1)]],
    device const uchar* b_raw   [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant Bf16GemmParams& P  [[buffer(4)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                  [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    uint n0 = tg_id.x * 32;
    uint m0 = tg_id.y * 32;
    uint sg_m = sg_id >> 1; // 0..1 -> 16 rows
    uint sg_n = sg_id & 1;  // 0..1 -> 16 cols

    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 32];
    threadgroup float sC[32 * 32];

    simdgroup_float8x8 C[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2;        // 0..31
    uint c0 = (tid & 3) * 8;  // 0, 8, 16, 24
    uint gm = min(m0 + r, P.M - 1);
    uint gn = min(n0 + r, P.N - 1);

    for (uint k0 = 0; k0 < P.K; k0 += 32) {
        for (uint j = 0; j < 8; ++j) {
            uint k = k0 + c0 + j;
            sA[r * 32 + c0 + j] = (k < P.K) ? half(x[uint64_t(gm) * P.K + k]) : half(0.0h);
            float wv = 0.0f;
            if (k < P.K) {
                uint64_t wi = uint64_t(gn) * P.K + k;
                wv = P.w_is_f32 ? ((device const float*)W_raw)[wi]
                                : bf16_to_f32(((device const ushort*)W_raw)[wi]);
            }
            sB[r * 32 + c0 + j] = half(wv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 A[2], Bm[2];
            for (uint i = 0; i < 2; ++i)
                simdgroup_load(A[i], sA + (sg_m * 16 + i * 8) * 32 + kk, 32, ulong2(0), false);
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(Bm[j], sB + (sg_n * 16 + j * 8) * 32 + kk, 32, ulong2(0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], Bm[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            simdgroup_store(C[i][j], sC + (sg_m * 16 + i * 8) * 32 + sg_n * 16 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint elem = tid; elem < 32 * 32; elem += 128) {
        uint lm = elem >> 5;
        uint ln = elem & 31;
        uint om = m0 + lm;
        uint on = n0 + ln;
        if (om < P.M && on < P.N) {
            float v = sC[elem];
            if (P.has_bias) {
                v += P.w_is_f32 ? ((device const float*)b_raw)[on]
                                : bf16_to_f32(((device const ushort*)b_raw)[on]);
            }
            if (P.act_mode == 1)      v = fast_gelu_tanh(v);
            else if (P.act_mode == 2) v = fast_gelu_exact(v);
            else if (P.act_mode == 3) v = fast_silu(v);
            if (P.add_res) out[uint64_t(om) * P.N + on] += v;
            else           out[uint64_t(om) * P.N + on] = v;
        }
    }
}

// LayerNorm for SigLIP (H=1152) and Whisper (H=1024): grid M x 256t
kernel void mc_layernorm_bf16(
    device const float* x       [[buffer(0)]],
    device const uchar* w_raw   [[buffer(1)]],
    device const uchar* b_raw   [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant uint&      D       [[buffer(4)]],
    constant float&     eps     [[buffer(5)]],
    constant uint&      is_f32  [[buffer(6)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * D;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256) sum += x[base + i];
    sum = simd_sum(sum);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = tot / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sg_buf[0];

    float var = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float d = x[base + i] - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lid == 0) sg_buf[sg_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_buf[0];

    for (uint i = tid; i < D; i += 256) {
        float w = is_f32 ? ((device const float*)w_raw)[i] : bf16_to_f32(((device const ushort*)w_raw)[i]);
        float b = is_f32 ? ((device const float*)b_raw)[i] : bf16_to_f32(((device const ushort*)b_raw)[i]);
        out[base + i] = (x[base + i] - mean) * inv * w + b;
    }
}

struct MhaParams {
    uint M_q;
    uint M_kv;
    uint n_heads;
    uint head_dim;
    uint causal;
    uint pos_offset;
    float scale;
};

// General Multi-Head SDPA for Vision (16h, HD=72), Audio (16h, HD=64), and TTS (12h, HD=64)
// Grid: (n_heads, M_q) x 128t
kernel void mc_mha_sdpa(
    device const float* Q     [[buffer(0)]], // [M_q, n_heads * head_dim]
    device const float* K     [[buffer(1)]], // [M_kv, n_heads * head_dim]
    device const float* V     [[buffer(2)]], // [M_kv, n_heads * head_dim]
    device float*       O     [[buffer(3)]], // [M_q, n_heads * head_dim]
    constant MhaParams& P     [[buffer(4)]],
    uint2 tg_id               [[threadgroup_position_in_grid]], // (h, q_idx)
    uint2 tid2                [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                  [[thread_index_in_simdgroup]])      // 0..31
{
    uint tid = tid2.x;
    uint h = tg_id.x;
    uint qi = tg_id.y;
    uint D = P.n_heads * P.head_dim;
    uint hd = P.head_dim;
    uint max_k = P.causal ? min(P.M_kv, P.pos_offset + qi + 1) : P.M_kv;

    threadgroup float s_q[128];
    if (tid < hd) s_q[tid] = Q[uint64_t(qi) * D + h * hd + tid] * P.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_score = -3.4e38f;
    float l_sum = 0.0f;
    // Each of the 4 SGs handles a subset of keys and accumulates into threadgroup s_o[4][128]
    threadgroup float s_m[4], s_l[4], s_o[4][128];
    for (uint d = lid; d < hd; d += 32) s_o[sg_id][d] = 0.0f;

    for (uint ki = sg_id; ki < max_k; ki += 4) {
        device const float* kp = K + uint64_t(ki) * D + h * hd;
        float dot_v = 0.0f;
        for (uint d = lid; d < hd; d += 32) dot_v += s_q[d] * kp[d];
        float score = simd_sum(dot_v);

        float new_m = max(m_score, score);
        float f = exp(m_score - new_m);
        float p = exp(score - new_m);
        m_score = new_m;
        l_sum = l_sum * f + p;

        device const float* vp = V + uint64_t(ki) * D + h * hd;
        for (uint d = lid; d < hd; d += 32) {
            s_o[sg_id][d] = s_o[sg_id][d] * f + p * vp[d];
        }
    }
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < hd) {
        float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float gl = 0.0f, go = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            float w = exp(s_m[s] - gm);
            gl += s_l[s] * w;
            go += s_o[s][tid] * w;
        }
        O[uint64_t(qi) * D + h * hd + tid] = (gl > 0.0f) ? (go / gl) : 0.0f;
    }
}

// TTS Llama RMSNorm + RoPE + SwiGLU helpers
kernel void mc_tts_rmsnorm(
    device const float* x      [[buffer(0)]],
    device const uchar* w_raw  [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint&      D      [[buffer(3)]],
    constant float&     eps    [[buffer(4)]],
    constant uint&      is_f32 [[buffer(5)]],
    uint m                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]], // 0..255
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lid                   [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float v = x[base + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sg_buf[8];
    if (lid == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_buf[0];
    for (uint i = tid; i < D; i += 256) {
        float w = is_f32 ? ((device const float*)w_raw)[i] : bf16_to_f32(((device const ushort*)w_raw)[i]);
        out[base + i] = x[base + i] * inv * w;
    }
}

kernel void mc_tts_rope_inplace(
    device float*   Q          [[buffer(0)]], // [M, 768]
    device float*   K          [[buffer(1)]], // [M, 768]
    constant uint&  start_pos  [[buffer(2)]],
    constant uint&  n_heads    [[buffer(3)]],
    constant uint&  head_dim   [[buffer(4)]],
    constant float& theta      [[buffer(5)]],
    uint3 gid                  [[thread_position_in_grid]]) // (half_hd, n_heads, M)
{
    uint half_hd = head_dim >> 1;
    if (gid.x >= half_hd || gid.y >= n_heads) return;
    uint i = gid.x;
    uint h = gid.y;
    uint m = gid.z;
    float pos = float(start_pos + m);
    float ang = pos / pow(theta, float(2 * i) / float(head_dim));
    float c = cos(ang), s = sin(ang);
    uint64_t off = uint64_t(m) * (n_heads * head_dim) + h * head_dim;

    float q0 = Q[off + i], q1 = Q[off + i + half_hd];
    Q[off + i]           = q0 * c - q1 * s;
    Q[off + i + half_hd] = q1 * c + q0 * s;

    float k0 = K[off + i], k1 = K[off + i + half_hd];
    K[off + i]           = k0 * c - k1 * s;
    K[off + i + half_hd] = k1 * c + k0 * s;
}

kernel void mc_swiglu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      N    [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < N) out[tid] = fast_silu(gate[tid]) * up[tid];
}
