#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float v_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline half v_bf16_to_f16(ushort b) {
    return half(as_type<float>(uint(b) << 16));
}

static inline float v_gelu_tanh(float x) {
    // PyTorch gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

static inline float v_gelu_exact(float x) {
    // Abramowitz & Stegun 7.1.26 erf approximation (< 1.5e-7 max error)
    float ax = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_val = 1.0f - poly * exp(-ax * ax);
    if (x < 0.0f) erf_val = -erf_val;
    return 0.5f * x * (1.0f + erf_val);
}

// ============================================================================
// 1. Tiled AMX 8x8 BF16 GEMM: Y[M, N] = act(X[M, K] @ W[N, K]^T + bias[N]) (+ res)
//    op_mode: 0 = plain, 1 = +residual (add to Y), 2 = gelu_tanh, 3 = gelu_exact
//    Grid: (ceil(N/32), ceil(M/32), 1), Threads: 128 (4 simdgroups, 2x2 x 16x16)
// ============================================================================
kernel void vit_bf16_gemm(
    device const float*  X       [[buffer(0)]], // [M, K]
    device const ushort* W       [[buffer(1)]], // [N, K] BF16
    device const ushort* bias    [[buffer(2)]], // [N] BF16
    device float*        Y       [[buffer(3)]], // [M, N] (in/out if op_mode==1)
    constant uint&       M       [[buffer(4)]],
    constant uint&       N       [[buffer(5)]],
    constant uint&       K       [[buffer(6)]],
    constant uint&       op_mode [[buffer(7)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tg_id.x * 32;
    const uint m0 = tg_id.y * 32;
    const uint sg_r = (sg_id >> 1) * 16; // 0 or 16
    const uint sg_c = (sg_id & 1)  * 16; // 0 or 16

    // Pad stride to 32 (half) -> bank-conflict friendly with AMX 8x8 loads
    threadgroup half As[32][32];
    threadgroup half Bs[32][32]; // stored as [k_local][n_local] for direct A @ B

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 32) {
        // 128 threads load 32x32 = 1024 elements -> 8 elements per thread
        for (uint e = tid; e < 1024; e += 128) {
            uint r = e >> 5;
            uint c = e & 31;
            uint gm = m0 + r;
            uint gk = k0 + c;
            As[r][c] = (gm < M && gk < K) ? half(X[uint64_t(gm) * K + gk]) : half(0.0h);

            uint gn = n0 + r;
            Bs[c][r] = (gn < N && gk < K) ? v_bf16_to_f16(W[uint64_t(gn) * K + gk]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_r + 0][kk], 32);
            simdgroup_load(a1, &As[sg_r + 8][kk], 32);
            simdgroup_load(b0, &Bs[kk][sg_c + 0], 32);
            simdgroup_load(b1, &Bs[kk][sg_c + 8], 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators into shared float staging [32][32] for bias / activation / bounds-safe writeback
    threadgroup float Cs[32][32];
    simdgroup_store(acc00, &Cs[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &Cs[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &Cs[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &Cs[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 1024; e += 128) {
        uint r = e >> 5;
        uint c = e & 31;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < M && gn < N) {
            float v = Cs[r][c] + v_bf16_to_f32(bias[gn]);
            if (op_mode == 1) {
                Y[uint64_t(gm) * N + gn] += v;
            } else {
                if (op_mode == 2) v = v_gelu_tanh(v);
                else if (op_mode == 3) v = v_gelu_exact(v);
                Y[uint64_t(gm) * N + gn] = v;
            }
        }
    }
}

// ============================================================================
// 2. Add bilinearly interpolated 48x48 pos_embed [2304, D] to hidden [N, D]
//    Grid: (ceil(D/256), N, 1), Threads: 256
// ============================================================================
kernel void vit_add_pos_embed(
    device float*        hidden    [[buffer(0)]], // [N, D]
    device const ushort* pos_emb   [[buffer(1)]], // [2304, D] BF16
    device const uint4*  idx4      [[buffer(2)]], // [N]
    device const float4* wt4       [[buffer(3)]], // [N]
    constant uint&       D         [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint p = gid.y;
    if (d >= D) return;
    uint4 idx = idx4[p];
    float4 wt = wt4[p];
    float pe = wt.x * v_bf16_to_f32(pos_emb[uint64_t(idx.x) * D + d])
             + wt.y * v_bf16_to_f32(pos_emb[uint64_t(idx.y) * D + d])
             + wt.z * v_bf16_to_f32(pos_emb[uint64_t(idx.z) * D + d])
             + wt.w * v_bf16_to_f32(pos_emb[uint64_t(idx.w) * D + d]);
    hidden[uint64_t(p) * D + d] += pe;
}

// ============================================================================
// 3. LayerNorm FP32 with BF16 weight & bias (eps=1e-6)
//    Grid: (N, 1, 1), Threads: 256 (8 simdgroups)
// ============================================================================
kernel void vit_layernorm(
    device const float*  X      [[buffer(0)]], // [N, D]
    device const ushort* W      [[buffer(1)]], // [D] BF16
    device const ushort* B      [[buffer(2)]], // [D] BF16
    device float*        Y      [[buffer(3)]], // [N, D]
    constant uint&       D      [[buffer(4)]],
    constant float&      eps    [[buffer(5)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* xr = X + uint64_t(tg_id) * D;
    device float*       yr = Y + uint64_t(tg_id) * D;

    float sum = 0.0f;
    for (uint d = tid; d < D; d += 256) sum += xr[d];
    sum = simd_sum(sum);

    threadgroup float s_buf[8];
    if (lid == 0) s_buf[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? s_buf[lid] : 0.0f);
        if (lid == 0) s_buf[0] = tot / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_buf[0];

    float var_sum = 0.0f;
    for (uint d = tid; d < D; d += 256) {
        float diff = xr[d] - mean;
        var_sum += diff * diff;
    }
    var_sum = simd_sum(var_sum);
    if (lid == 0) s_buf[sg_id] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? s_buf[lid] : 0.0f);
        if (lid == 0) s_buf[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_buf[0];

    for (uint d = tid; d < D; d += 256) {
        float n = (xr[d] - mean) * inv_std;
        yr[d] = n * v_bf16_to_f32(W[d]) + v_bf16_to_f32(B[d]);
    }
}

// ============================================================================
// 4. Split QKV [N, 3, H, Dh] -> Q, K, V [H, N, Dh] (half) + 2D Axial RoPE
//    H = 16, Dh = 72 (half_dh = 36). Grid: (H, N, 1), Threads: 36 (1..36 <= 64)
// ============================================================================
kernel void vit_qkv_rope(
    device const float* qkv      [[buffer(0)]], // [N, 3 * H * Dh]
    device const float* cos_buf  [[buffer(1)]], // [N, 36]
    device const float* sin_buf  [[buffer(2)]], // [N, 36]
    device half*        Q_out    [[buffer(3)]], // [H, N, Dh]
    device half*        K_out    [[buffer(4)]], // [H, N, Dh]
    device half*        V_out    [[buffer(5)]], // [H, N, Dh]
    constant uint&      N        [[buffer(6)]],
    constant uint&      H        [[buffer(7)]],
    constant uint&      Dh       [[buffer(8)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (h, p)
    uint tid                     [[thread_index_in_threadgroup]])  // 0..half_dh-1
{
    uint h = tg_id.x;
    uint p = tg_id.y;
    uint half_dh = Dh >> 1;
    if (tid >= half_dh) return;

    uint dim = H * Dh;
    uint64_t q_base = uint64_t(p) * (3 * dim) + 0 * dim + h * Dh;
    uint64_t k_base = uint64_t(p) * (3 * dim) + 1 * dim + h * Dh;
    uint64_t v_base = uint64_t(p) * (3 * dim) + 2 * dim + h * Dh;

    float c = cos_buf[uint64_t(p) * half_dh + tid];
    float s = sin_buf[uint64_t(p) * half_dh + tid];

    float q0 = qkv[q_base + tid];
    float q1 = qkv[q_base + tid + half_dh];
    float k0 = qkv[k_base + tid];
    float k1 = qkv[k_base + tid + half_dh];

    uint64_t dst = (uint64_t(h) * N + p) * Dh;
    Q_out[dst + tid]           = half(q0 * c - q1 * s);
    Q_out[dst + tid + half_dh] = half(q1 * c + q0 * s);
    K_out[dst + tid]           = half(k0 * c - k1 * s);
    K_out[dst + tid + half_dh] = half(k1 * c + k0 * s);
    V_out[dst + tid]           = half(qkv[v_base + tid]);
    V_out[dst + tid + half_dh] = half(qkv[v_base + tid + half_dh]);
}

// ============================================================================
// 5. Bidirectional ViT Multi-Head Online-Softmax SDPA (H=16, Dh=72)
//    Grid: (N, H, 1), Threads: 32 (1 simdgroup per (query_pos, head))
// ============================================================================
kernel void vit_sdpa(
    device const half* Q     [[buffer(0)]], // [H, N, Dh]
    device const half* K     [[buffer(1)]], // [H, N, Dh]
    device const half* V     [[buffer(2)]], // [H, N, Dh]
    device float*      out   [[buffer(3)]], // [N, H * Dh]
    constant uint&     N     [[buffer(4)]],
    constant uint&     H     [[buffer(5)]],
    constant uint&     Dh    [[buffer(6)]],
    uint2 tg_id              [[threadgroup_position_in_grid]], // (q_pos, h)
    uint lid                 [[thread_index_in_simdgroup]])    // 0..31
{
    uint q_pos = tg_id.x;
    uint h = tg_id.y;
    float scale = rsqrt(float(Dh));

    uint64_t head_base = uint64_t(h) * N * Dh;
    device const half* qp = Q + head_base + uint64_t(q_pos) * Dh;

    // Dh = 72 -> 3 elements per lane (lid, lid+32, lid+64)
    float q0 = (lid      < Dh) ? float(qp[lid])      * scale : 0.0f;
    float q1 = (lid + 32 < Dh) ? float(qp[lid + 32]) * scale : 0.0f;
    float q2 = (lid + 64 < Dh) ? float(qp[lid + 64]) * scale : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    device const half* kh = K + head_base;
    device const half* vh = V + head_base;

    for (uint k_pos = 0; k_pos < N; ++k_pos) {
        device const half* kp = kh + uint64_t(k_pos) * Dh;
        float dot = 0.0f;
        if (lid      < Dh) dot = fma(q0, float(kp[lid]), dot);
        if (lid + 32 < Dh) dot = fma(q1, float(kp[lid + 32]), dot);
        if (lid + 64 < Dh) dot = fma(q2, float(kp[lid + 64]), dot);
        float score = simd_sum(dot);

        float new_max = max(m_max, score);
        float corr = exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = fma(l_sum, corr, p);

        device const half* vp = vh + uint64_t(k_pos) * Dh;
        acc0 = fma(acc0, corr, (lid      < Dh) ? p * float(vp[lid])      : 0.0f);
        acc1 = fma(acc1, corr, (lid + 32 < Dh) ? p * float(vp[lid + 32]) : 0.0f);
        acc2 = fma(acc2, corr, (lid + 64 < Dh) ? p * float(vp[lid + 64]) : 0.0f);
        m_max = new_max;
    }

    float inv_l = 1.0f / max(l_sum, 1e-20f);
    device float* op = out + uint64_t(q_pos) * (H * Dh) + h * Dh;
    if (lid      < Dh) op[lid]      = acc0 * inv_l;
    if (lid + 32 < Dh) op[lid + 32] = acc1 * inv_l;
    if (lid + 64 < Dh) op[lid + 64] = acc2 * inv_l;
}
