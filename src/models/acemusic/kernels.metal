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

static inline half clamp_f16(float v) {
    return half(clamp(v, -65000.0f, 65000.0f));
}

// ============================================================================
// A. COMMON UTILITIES (OffsetRMSNorm, Residual Add, SwiGLU)
// ============================================================================

// Qwen3.5 RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (norm_offset + w)
// norm_offset = 0.0 for MLX-converted LM (already +1 folded), 1.0 for PyTorch DiT (zero-centered)
// Grid: T TGs x 256 threads. If add_delta != 0, first computes x += delta in-place.
kernel void ace_offset_rmsnorm(
    device float*        x           [[buffer(0)]],
    device const float*  delta       [[buffer(1)]],
    device const ushort* weight      [[buffer(2)]],
    device float*        out_f32     [[buffer(3)]],
    device half*         out_h       [[buffer(4)]],
    constant uint&       D           [[buffer(5)]],
    constant float&      eps         [[buffer(6)]],
    constant uint&       add_delta   [[buffer(7)]],
    constant float&      norm_offset [[buffer(8)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(t) * D;
    float ss = 0.0f;
    for (uint d = tid; d < D; d += 256) {
        float v = x[base + d];
        if (add_delta) {
            v += delta[base + d];
            x[base + d] = v;
        }
        ss = fma(v, v, ss);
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

    for (uint d = tid; d < D; d += 256) {
        float nv = x[base + d] * inv_rms * (norm_offset + bf16_to_f32(weight[d]));
        if (out_f32) out_f32[base + d] = nv;
        if (out_h)   out_h[base + d]   = clamp_f16(nv);
    }
}

kernel void ace_add_f32(
    device float*       a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint&      N [[buffer(2)]],
    uint tid              [[thread_position_in_grid]])
{
    if (tid < N) a[tid] += b[tid];
}

kernel void ace_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint tid                [[thread_position_in_grid]])
{
    if (tid < N) dst[tid] = clamp_f16(src[tid]);
}

kernel void ace_swiglu_to_f16(
    device const float* gate  [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    device half*        out_h [[buffer(2)]],
    constant uint&      N     [[buffer(3)]],
    constant float&     scale [[buffer(4)]],
    uint tid                  [[thread_position_in_grid]])
{
    if (tid < N) {
        float v = fast_silu(gate[tid]) * up[tid] * scale;
        out_h[tid] = clamp_f16(v);
    }
}

// ============================================================================
// B. LOOPED QWEN3.5 LM KERNELS (Q8 AFFINE GS=64)
// ============================================================================

kernel void ace_lm_embed_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const int*    tok_ids [[buffer(3)]],
    device float*        out     [[buffer(4)]],
    constant uint&       T       [[buffer(5)]],
    constant uint&       D       [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]) // x=d, y=t
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= D || t >= T) return;
    uint tok = uint(tok_ids[t]);
    uint g = d >> 6;
    uint word = d >> 2;
    uint byt = d & 3u;
    uint packed = W[uint64_t(tok) * (D >> 2) + word];
    float sc = bf16_to_f32(S[uint64_t(tok) * (D >> 6) + g]);
    float bi = bf16_to_f32(B[uint64_t(tok) * (D >> 6) + g]);
    out[uint64_t(t) * D + d] = float((packed >> (8u * byt)) & 0xFFu) * sc + bi;
}

// Peak-bandwidth M1 Ultra Q8 affine gs=64 GEMV (2 rows/SG, 2 SGs/TG = 4 rows/TG)
// Supports row_offset (for restricted music LM head!) and optional residual add.
kernel void ace_qgemv_q8_g64(
    device const half*   x_h        [[buffer(0)]],
    device const uint*   W          [[buffer(1)]],
    device const ushort* S          [[buffer(2)]],
    device const ushort* B          [[buffer(3)]],
    device float*        out        [[buffer(4)]],
    constant uint&       N          [[buffer(5)]],
    constant uint&       K          [[buffer(6)]],
    constant uint&       row_offset [[buffer(7)]],
    constant uint&       add_mode   [[buffer(8)]], // 0=write, 1=add
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint local_row0 = (tg_id * 2u + sg_id) * 2u;
    if (local_row0 >= N) return;
    uint local_row1 = min(local_row0 + 1u, N - 1u);
    uint row0 = row_offset + local_row0;
    uint row1 = row_offset + local_row1;

    uint n_groups = K >> 6;
    uint w_stride = K >> 2;
    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3u; // 0..3

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 8u) {
        uint kb = g * 64u + w_sub * 16u;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 p0 = *(device const uint4*)(W + uint64_t(row0) * w_stride + wc);
        uint64_t s0 = uint64_t(row0) * n_groups + g;
        float4 m0 = fma(x0, float4(as_type<uchar4>(p0.x)), fma(x1, float4(as_type<uchar4>(p0.y)),
                    fma(x2, float4(as_type<uchar4>(p0.z)), x3 * float4(as_type<uchar4>(p0.w)))));
        a0 = fma(bf16_to_f32(S[s0]), (m0.x + m0.y) + (m0.z + m0.w),
             fma(bf16_to_f32(B[s0]), sx, a0));

        uint4 p1 = *(device const uint4*)(W + uint64_t(row1) * w_stride + wc);
        uint64_t s1 = uint64_t(row1) * n_groups + g;
        float4 m1 = fma(x0, float4(as_type<uchar4>(p1.x)), fma(x1, float4(as_type<uchar4>(p1.y)),
                    fma(x2, float4(as_type<uchar4>(p1.z)), x3 * float4(as_type<uchar4>(p1.w)))));
        a1 = fma(bf16_to_f32(S[s1]), (m1.x + m1.y) + (m1.z + m1.w),
             fma(bf16_to_f32(B[s1]), sx, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lid == 0) {
        if (add_mode) {
            out[local_row0] += a0;
            if (local_row0 + 1u < N) out[local_row1] += a1;
        } else {
            out[local_row0] = a0;
            if (local_row0 + 1u < N) out[local_row1] = a1;
        }
    }
}

// Score an explicit list of token IDs (e.g. [eos_id, im_end_id]) appended after music logits
kernel void ace_qgemv_q8_g64_indexed(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device const int*    row_ids  [[buffer(4)]],
    device float*        out      [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    uint row_idx                  [[threadgroup_position_in_grid]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    if (row_idx >= N) return;
    uint row = uint(row_ids[row_idx]);
    uint n_groups = K >> 6;
    uint w_stride = K >> 2;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3u;
    float a = 0.0f;
    for (uint g = g_sub; g < n_groups; g += 8u) {
        uint kb = g * 64u + w_sub * 16u;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint4 p = *(device const uint4*)(W + uint64_t(row) * w_stride + (kb >> 2));
        uint64_t si = uint64_t(row) * n_groups + g;
        float4 m = fma(x0, float4(as_type<uchar4>(p.x)), fma(x1, float4(as_type<uchar4>(p.y)),
                   fma(x2, float4(as_type<uchar4>(p.z)), x3 * float4(as_type<uchar4>(p.w)))));
        a = fma(bf16_to_f32(S[si]), (m.x + m.y) + (m.z + m.w),
            fma(bf16_to_f32(B[si]), sx, a));
    }
    a = simd_sum(a);
    if (lid == 0) out[row_idx] = a;
}

// Tiled AMX Q8 affine gs=64 GEMM for LM prefill: Y[M, N] = X_h[M, K] @ dequant(W[N, K])^T
// Grid: (ceil(N/32), ceil(M/32)) TGs x 128 threads (4 SGs = 2x2 of 16x16)
kernel void ace_qgemm_q8_g64_amx(
    device const half*   X_h      [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        Y        [[buffer(4)]],
    constant uint&       M        [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       add_mode [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    if (n0 >= N || m0 >= M) return;

    threadgroup half As[32 * 32]; // [m_sub, k_sub]
    threadgroup half Bs[32 * 32]; // [k_sub, n_sub] (transposed for AMX!)

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_stride = K >> 2;
    uint n_groups = K >> 6;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        // Load As[32, 32] (1024 halfs / 128 threads = 8 halfs/thread = 2 rows x 4? No: 128 threads, 4 threads per row -> 8 halfs each)
        uint a_r = tid >> 2;        // 0..31
        uint a_c = (tid & 3u) * 8u; // 0, 8, 16, 24
        uint gm = m0 + a_r;
        if (gm < M) {
            device const half4* xp = (device const half4*)(X_h + uint64_t(gm) * K + k0 + a_c);
            *(threadgroup half4*)(As + a_r * 32u + a_c)      = xp[0];
            *(threadgroup half4*)(As + a_r * 32u + a_c + 4u) = xp[1];
        } else {
            *(threadgroup half4*)(As + a_r * 32u + a_c)      = half4(0.0h);
            *(threadgroup half4*)(As + a_r * 32u + a_c + 4u) = half4(0.0h);
        }

        // Load & dequantize W[n0..n0+31, k0..k0+31] into Bs[k_sub, n_sub]
        uint b_n = tid >> 2;        // 0..31 (row of W)
        uint b_k = (tid & 3u) * 8u; // 0, 8, 16, 24 (col of W within k-tile)
        uint gn = n0 + b_n;
        if (gn < N) {
            uint g = (k0 + b_k) >> 6;
            float sc = bf16_to_f32(S[uint64_t(gn) * n_groups + g]);
            float bi = bf16_to_f32(B[uint64_t(gn) * n_groups + g]);
            uint2 p = *(device const uint2*)(W + uint64_t(gn) * w_stride + ((k0 + b_k) >> 2));
            uchar4 c0 = as_type<uchar4>(p.x);
            uchar4 c1 = as_type<uchar4>(p.y);
            Bs[(b_k + 0u) * 32u + b_n] = half(fma(float(c0.x), sc, bi));
            Bs[(b_k + 1u) * 32u + b_n] = half(fma(float(c0.y), sc, bi));
            Bs[(b_k + 2u) * 32u + b_n] = half(fma(float(c0.z), sc, bi));
            Bs[(b_k + 3u) * 32u + b_n] = half(fma(float(c0.w), sc, bi));
            Bs[(b_k + 4u) * 32u + b_n] = half(fma(float(c1.x), sc, bi));
            Bs[(b_k + 5u) * 32u + b_n] = half(fma(float(c1.y), sc, bi));
            Bs[(b_k + 6u) * 32u + b_n] = half(fma(float(c1.z), sc, bi));
            Bs[(b_k + 7u) * 32u + b_n] = half(fma(float(c1.w), sc, bi));
        } else {
            for (uint u = 0; u < 8u; ++u) Bs[(b_k + u) * 32u + b_n] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + ks * 32u + (sg_n + 0u), 32);
            simdgroup_load(b1, Bs + ks * 32u + (sg_n + 8u), 32);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32 * 32];
    simdgroup_store(acc[0][0], Cs + (sg_m + 0u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[0][1], Cs + (sg_m + 0u) * 32u + (sg_n + 8u), 32);
    simdgroup_store(acc[1][0], Cs + (sg_m + 8u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[1][1], Cs + (sg_m + 8u) * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint c = i & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < M && gn < N) {
            if (add_mode) Y[uint64_t(gm) * N + gn] += Cs[i];
            else          Y[uint64_t(gm) * N + gn]  = Cs[i];
        }
    }
}

// Loop boundary (exact flash_loop.py:103-121):
// On first visit (is_first=1):
//   write_buf[t, d] = proj_out[t, d] * scale[d]   (proj_out = hidden @ P^T already computed)
//   state = initial_state[start_pos + t, d]
// On later visits (is_first=0):
//   state = hidden[t, d]
// Every visit:
//   retained = state * decay[d]
//   coeff = dot(retained, write) / (dot(write, write) + ortho_eps)
//   hidden[t, d] = (retained - coeff * write) + write
kernel void ace_loop_boundary(
    device float*        hidden        [[buffer(0)]], // [T, D] in/out
    device const float*  proj_out      [[buffer(1)]], // [T, D] (only read when is_first=1)
    device float*        write_buf     [[buffer(2)]], // [T, D] written when is_first=1, read on all visits
    device const ushort* initial_state [[buffer(3)]], // BF16 [24576, D]
    device const float*  scale         [[buffer(4)]], // F32 [D]
    device const float*  decay         [[buffer(5)]], // F32 [D]
    constant uint&       D             [[buffer(6)]],
    constant uint&       start_pos     [[buffer(7)]],
    constant uint&       is_first      [[buffer(8)]],
    constant float&      ortho_eps     [[buffer(9)]],
    uint t                             [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lid                           [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(t) * D;
    uint pos = min(start_pos + t, 24575u);
    uint64_t init_base = uint64_t(pos) * D;

    float d_va = 0.0f;
    float d_aa = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float w;
        float st;
        if (is_first) {
            w = proj_out[base + d] * scale[d];
            write_buf[base + d] = w;
            st = bf16_to_f32(initial_state[init_base + d]);
        } else {
            w = write_buf[base + d];
            st = hidden[base + d];
        }
        float ret = st * decay[d];
        d_va = fma(ret, w, d_va);
        d_aa = fma(w, w, d_aa);
    }
    d_va = simd_sum(d_va);
    d_aa = simd_sum(d_aa);
    threadgroup float s_va[8], s_aa[8];
    if (lid == 0) { s_va[sg_id] = d_va; s_aa[sg_id] = d_aa; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot_va = simd_sum((lid < 8u) ? s_va[lid] : 0.0f);
        float tot_aa = simd_sum((lid < 8u) ? s_aa[lid] : 0.0f);
        if (lid == 0) s_va[0] = tot_va / (tot_aa + ortho_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float coeff = s_va[0];

    for (uint d = tid; d < D; d += 256u) {
        float w = write_buf[base + d];
        float st = is_first ? bf16_to_f32(initial_state[init_base + d]) : hidden[base + d];
        float ret = st * decay[d];
        hidden[base + d] = (ret - coeff * w) + w;
    }
}

// ============================================================================
// C. QWEN3.5 GDN KERNELS (UNIFIED FOR LM DECODE/PREFILL + DIT BIDIRECTIONAL)
// ============================================================================

// Single-token LM GDN decode: conv1d + SiLU + L2-norm + recurrence + RMSNorm * SiLU(z)
// Grid: 16 TGs (1 per head) x 128 threads (4 SGs, each SG owns 32 dv rows)
kernel void ace_gdn_decode_conv(
    device const float*  qkv_raw    [[buffer(0)]], // [6144]
    device float*        conv_state [[buffer(1)]], // [6144, 3]
    device const ushort* conv_w     [[buffer(2)]], // BF16 [6144, 4]
    device float*        conv_out   [[buffer(3)]], // [6144]
    uint ch                         [[thread_position_in_grid]])
{
    if (ch >= 6144u) return;
    uint st_off = ch * 3u;
    uint w_off  = ch * 4u;
    float s0 = conv_state[st_off + 0u];
    float s1 = conv_state[st_off + 1u];
    float s2 = conv_state[st_off + 2u];
    float s3 = qkv_raw[ch];
    conv_state[st_off + 0u] = s1;
    conv_state[st_off + 1u] = s2;
    conv_state[st_off + 2u] = s3;
    float acc = s0 * bf16_to_f32(conv_w[w_off + 0u])
              + s1 * bf16_to_f32(conv_w[w_off + 1u])
              + s2 * bf16_to_f32(conv_w[w_off + 2u])
              + s3 * bf16_to_f32(conv_w[w_off + 3u]);
    conv_out[ch] = fast_silu(acc);
}

kernel void ace_gdn_decode_step(
    device const float*  conv_out [[buffer(0)]], // [6144] = Q(2048) | K(2048) | V(2048)
    device const float*  a_in     [[buffer(1)]], // [16]
    device const float*  b_in     [[buffer(2)]], // [16]
    device const float*  z_in     [[buffer(3)]], // [2048]
    device const ushort* A_log    [[buffer(4)]], // BF16 [16]
    device const ushort* dt_bias  [[buffer(5)]], // BF16 [16]
    device const ushort* norm_w   [[buffer(6)]], // BF16 [128] (regular RMSNorm!)
    device float*        state    [[buffer(7)]], // F32 [16, 128, 128]
    device half*         y_out_h  [[buffer(8)]], // half [2048]
    constant float&      eps      [[buffer(9)]],
    uint h                        [[threadgroup_position_in_grid]], // 0..15
    uint tid                      [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    threadgroup float s_q[128], s_k[128], s_y[128], sg_tmp[4];
    float qv = conv_out[h * 128u + tid];
    float kv = conv_out[2048u + h * 128u + tid];

    float q2 = simd_sum(qv * qv);
    float k2 = simd_sum(kv * kv);
    if (lid == 0) { sg_tmp[sg_id] = q2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tq = simd_sum((lid < 4u) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) sg_tmp[0] = rsqrt(tq + 1e-6f) * 0.0883883476f; // rsqrt(128)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_scale = sg_tmp[0];

    if (lid == 0) { sg_tmp[sg_id] = k2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tk = simd_sum((lid < 4u) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) {
            sg_tmp[1] = rsqrt(tk + 1e-6f);
            float a_val = a_in[h] + bf16_to_f32(dt_bias[h]);
            float A = exp(bf16_to_f32(A_log[h]));
            sg_tmp[2] = exp(-A * fast_softplus(a_val));
            sg_tmp[3] = fast_sigmoid(b_in[h]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_q[tid] = qv * q_scale;
    s_k[tid] = kv * sg_tmp[1];
    float g = sg_tmp[2];
    float beta = sg_tmp[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 q4 = *(threadgroup const float4*)(s_q + lid * 4u);
    float4 k4 = *(threadgroup const float4*)(s_k + lid * 4u);
    device const float* v_head = conv_out + 4096u + h * 128u;
    device float* st_head = state + h * (128u * 128u);
    uint dv_start = sg_id * 32u;
    for (uint r = 0; r < 32u; ++r) {
        uint dv = dv_start + r;
        device float4* st_ptr = (device float4*)(st_head + dv * 128u + lid * 4u);
        float4 st = (*st_ptr) * g;
        float kv_mem = simd_sum(dot(st, k4));
        float delta = (v_head[dv] - kv_mem) * beta;
        st = fma(k4, delta, st);
        *st_ptr = st;
        float o = simd_sum(dot(st, q4));
        if (lid == 0) s_y[dv] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Regular RMSNorm * SiLU(z) (Qwen3.5!)
    float yv = s_y[tid];
    float y2 = simd_sum(yv * yv);
    if (lid == 0) sg_tmp[sg_id] = y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float ty = simd_sum((lid < 4u) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) sg_tmp[0] = rsqrt(ty / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float normed = yv * sg_tmp[0] * bf16_to_f32(norm_w[tid]);
    y_out_h[h * 128u + tid] = clamp_f16(normed * fast_silu(z_in[h * 128u + tid]));
}

// Multi-token GDN conv1d + SiLU (supports causal LM prefill with conv_state OR bidirectional DiT with reverse!)
// When reverse != 0: scans valid positions [0..valid_len-1] in reverse order; positions >= valid_len stay in place.
// Grid: (ceil(6144/256), T) TGs x 256 threads
kernel void ace_gdn_conv_silu_seq(
    device const float*  qkv_raw    [[buffer(0)]], // [T, 6144]
    device float*        conv_state [[buffer(1)]], // [6144, 3] (optional, only if use_state != 0)
    device const ushort* conv_w     [[buffer(2)]], // BF16 [6144, 4]
    device float*        conv_out   [[buffer(3)]], // [T, 6144] (stored in scan order!)
    device float*        refiner_q  [[buffer(4)]], // [T, 2048] (optional, stored in SONG order!)
    constant uint&       T          [[buffer(5)]],
    constant uint&       valid_len  [[buffer(6)]],
    constant uint&       use_state  [[buffer(7)]],
    constant uint&       is_reverse [[buffer(8)]],
    constant uint&       save_ref_q [[buffer(9)]],
    uint2 gid                       [[thread_position_in_grid]]) // x=ch, y=scan_t
{
    uint ch = gid.x;
    uint st = gid.y;
    if (ch >= 6144u || st >= T) return;

    // Map scan index st -> source sequence index
    auto map_pos = [&](int idx) -> int {
        if (!is_reverse) return idx;
        if (idx < int(valid_len)) return int(valid_len) - 1 - idx;
        return idx;
    };

    float acc = 0.0f;
    uint w_off = ch * 4u;
    for (int tap = 0; tap < 4; ++tap) {
        int src_st = int(st) - (3 - tap);
        float val = 0.0f;
        if (src_st >= 0) {
            int seq_pos = map_pos(src_st);
            val = qkv_raw[uint64_t(seq_pos) * 6144u + ch];
        } else if (use_state) {
            // src_st in {-3, -2, -1} -> conv_state[ch, 0..2]
            val = conv_state[ch * 3u + uint(src_st + 3)];
        }
        acc = fma(val, bf16_to_f32(conv_w[w_off + uint(tap)]), acc);
    }
    float out_v = fast_silu(acc);
    conv_out[uint64_t(st) * 6144u + ch] = out_v;
    if (save_ref_q && ch < 2048u) {
        int song_pos = map_pos(int(st));
        refiner_q[uint64_t(song_pos) * 2048u + ch] = out_v;
    }
}

// Save final 3 raw qkv frames into conv_state after LM prefill
kernel void ace_gdn_save_conv_state(
    device const float* qkv_raw    [[buffer(0)]], // [T, 6144]
    device float*       conv_state [[buffer(1)]], // [6144, 3]
    constant uint&      T          [[buffer(2)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= 6144u) return;
    float old0 = conv_state[ch * 3u + 0u];
    float old1 = conv_state[ch * 3u + 1u];
    float old2 = conv_state[ch * 3u + 2u];
    for (int k = 0; k < 3; ++k) {
        int idx = int(T) - 3 + k;
        float v = 0.0f;
        if (idx >= 0) {
            v = qkv_raw[uint64_t(idx) * 6144u + ch];
        } else {
            int o = idx + 3; // 0, 1, or 2
            v = (o == 0) ? old0 : ((o == 1) ? old1 : old2);
        }
        conv_state[ch * 3u + uint(k)] = v;
    }
}

// Precompute L2-normalized Q (scaled by 1/sqrt(128)), L2-normalized K, and per-head (g, beta) in scan order
// Grid: (16, T) TGs x 128 threads
kernel void ace_gdn_prep_scan(
    device const float*  conv_out   [[buffer(0)]], // [T, 6144] in scan order
    device const float*  a_in       [[buffer(1)]], // [T, 16] in SONG order
    device const float*  b_in       [[buffer(2)]], // [T, 16] in SONG order
    device const ushort* A_log      [[buffer(3)]], // BF16 [16]
    device const ushort* dt_bias    [[buffer(4)]], // BF16 [16]
    device float*        q_norm_out [[buffer(5)]], // [T, 2048] scan order
    device float*        k_norm_out [[buffer(6)]], // [T, 2048] scan order
    device float*        gb_out     [[buffer(7)]], // [T, 16, 2] scan order: (g, beta)
    constant uint&       valid_len  [[buffer(8)]],
    constant uint&       is_reverse [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]], // x=h, y=st
    uint tid                        [[thread_index_in_threadgroup]], // 0..127
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint h = tgid.x;
    uint st = tgid.y;
    uint song_pos = (is_reverse && st < valid_len) ? (valid_len - 1u - st) : st;

    uint64_t base = uint64_t(st) * 6144u;
    float qv = conv_out[base + h * 128u + tid];
    float kv = conv_out[base + 2048u + h * 128u + tid];

    threadgroup float sg_tmp[4];
    float q2 = simd_sum(qv * qv);
    if (lid == 0) sg_tmp[sg_id] = q2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tq = simd_sum((lid < 4u) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) sg_tmp[0] = rsqrt(tq + 1e-6f) * 0.0883883476f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_norm_out[uint64_t(st) * 2048u + h * 128u + tid] = qv * sg_tmp[0];

    float k2 = simd_sum(kv * kv);
    if (lid == 0) sg_tmp[sg_id] = k2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tk = simd_sum((lid < 4u) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) sg_tmp[1] = rsqrt(tk + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k_norm_out[uint64_t(st) * 2048u + h * 128u + tid] = kv * sg_tmp[1];

    if (tid == 0) {
        float a_val = a_in[uint64_t(song_pos) * 16u + h] + bf16_to_f32(dt_bias[h]);
        float A = exp(bf16_to_f32(A_log[h]));
        float g = exp(-A * fast_softplus(a_val));
        float beta = fast_sigmoid(b_in[uint64_t(song_pos) * 16u + h]);
        gb_out[(uint64_t(st) * 16u + h) * 2u + 0u] = g;
        gb_out[(uint64_t(st) * 16u + h) * 2u + 1u] = beta;
    }
}

// 64-TG Register-Resident GDN Sequence Scan (ZERO state memory traffic during T-step loop!)
// Grid: (16 heads, 4 dv-chunks) = 64 TGs x 256 threads (8 SGs x 32 lanes)
// Each SG owns 4 dv rows (4 float4 registers = 16 floats/thread -> ZERO register spills!)
kernel void ace_gdn_scan_seq(
    device const float* q_norm     [[buffer(0)]], // [T, 2048] scan order
    device const float* k_norm     [[buffer(1)]], // [T, 2048] scan order
    device const float* conv_out   [[buffer(2)]], // [T, 6144] scan order (V at +4096)
    device const float* gb_in      [[buffer(3)]], // [T, 16, 2] scan order
    device float*       state      [[buffer(4)]], // [16, 128, 128] (optional if init_zero && !save_state)
    device float*       y_raw_out  [[buffer(5)]], // [T, 2048] written in SONG order!
    constant uint&      T          [[buffer(6)]],
    constant uint&      valid_len  [[buffer(7)]],
    constant uint&      init_zero  [[buffer(8)]],
    constant uint&      save_state [[buffer(9)]],
    constant uint&      is_reverse [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]], // x=h (0..15), y=chunk (0..3)
    uint sg_id                     [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                       [[thread_index_in_simdgroup]])      // 0..31
{
    uint h = tgid.x;
    uint dv0 = tgid.y * 32u + sg_id * 4u; // 4 consecutive dv rows owned by this SG

    float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
    device float* st_head = state + h * (128u * 128u);
    if (!init_zero) {
        s0 = *(device const float4*)(st_head + (dv0 + 0u) * 128u + lid * 4u);
        s1 = *(device const float4*)(st_head + (dv0 + 1u) * 128u + lid * 4u);
        s2 = *(device const float4*)(st_head + (dv0 + 2u) * 128u + lid * 4u);
        s3 = *(device const float4*)(st_head + (dv0 + 3u) * 128u + lid * 4u);
    }

    for (uint st = 0; st < T; ++st) {
        float4 q4 = *(device const float4*)(q_norm + uint64_t(st) * 2048u + h * 128u + lid * 4u);
        float4 k4 = *(device const float4*)(k_norm + uint64_t(st) * 2048u + h * 128u + lid * 4u);
        device const float* v_head = conv_out + uint64_t(st) * 6144u + 4096u + h * 128u;
        float g    = gb_in[(uint64_t(st) * 16u + h) * 2u + 0u];
        float beta = gb_in[(uint64_t(st) * 16u + h) * 2u + 1u];

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        float d0 = (v_head[dv0 + 0u] - simd_sum(dot(s0, k4))) * beta;
        float d1 = (v_head[dv0 + 1u] - simd_sum(dot(s1, k4))) * beta;
        float d2 = (v_head[dv0 + 2u] - simd_sum(dot(s2, k4))) * beta;
        float d3 = (v_head[dv0 + 3u] - simd_sum(dot(s3, k4))) * beta;
        s0 = fma(k4, d0, s0);
        s1 = fma(k4, d1, s1);
        s2 = fma(k4, d2, s2);
        s3 = fma(k4, d3, s3);

        float o0 = simd_sum(dot(s0, q4));
        float o1 = simd_sum(dot(s1, q4));
        float o2 = simd_sum(dot(s2, q4));
        float o3 = simd_sum(dot(s3, q4));

        if (lid == 0) {
            uint song_pos = (is_reverse && st < valid_len) ? (valid_len - 1u - st) : st;
            device float* dst = y_raw_out + uint64_t(song_pos) * 2048u + h * 128u;
            dst[dv0 + 0u] = o0;
            dst[dv0 + 1u] = o1;
            dst[dv0 + 2u] = o2;
            dst[dv0 + 3u] = o3;
        }
    }

    if (save_state) {
        *(device float4*)(st_head + (dv0 + 0u) * 128u + lid * 4u) = s0;
        *(device float4*)(st_head + (dv0 + 1u) * 128u + lid * 4u) = s1;
        *(device float4*)(st_head + (dv0 + 2u) * 128u + lid * 4u) = s2;
        *(device float4*)(st_head + (dv0 + 3u) * 128u + lid * 4u) = s3;
    }
}

// Per-head regular RMSNorm * SiLU(z) -> half [T, 2048]
// Grid: (16, T) TGs x 128 threads
kernel void ace_gdn_norm_gate_seq(
    device const float*  y_raw   [[buffer(0)]], // [T, 2048] song order
    device const float*  z_in    [[buffer(1)]], // [T, 2048] song order
    device const ushort* norm_w  [[buffer(2)]], // BF16 [128]
    device half*         y_out_h [[buffer(3)]], // half [T, 2048]
    constant float&      eps     [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=h, y=t
    uint tid                     [[thread_index_in_threadgroup]], // 0..127
    uint sg_id                   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                     [[thread_index_in_simdgroup]])      // 0..31
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint64_t idx = uint64_t(t) * 2048u + h * 128u + tid;
    float yv = y_raw[idx];
    threadgroup float sg_tmp[4];
    float y2 = simd_sum(yv * yv);
    if (lid == 0) sg_tmp[sg_id] = y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float ty = simd_sum((lid < 4u) ? sg_tmp[lid] : 0.0f);
        if (lid == 0) sg_tmp[0] = rsqrt(ty / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float normed = yv * sg_tmp[0] * bf16_to_f32(norm_w[tid]);
    y_out_h[idx] = clamp_f16(normed * fast_silu(z_in[idx]));
}

// ============================================================================
// D. QWEN3.5 GATED GQA ATTENTION KERNELS (H=8, KV=2, D=256, ROPE=64)
// ============================================================================

// Prep Q (split q+gate, OffsetRMSNorm 1+w, partial NeoX RoPE 64) and K/V (OffsetRMSNorm + RoPE + cache store)
// Grid: (10, T) TGs x 256 threads (tg_x 0..7 = Q heads, 8..9 = KV heads)
kernel void ace_attn_prep_seq(
    device const float*  q_raw     [[buffer(0)]], // [T, 4096] (8 * 512)
    device const float*  k_raw     [[buffer(1)]], // [T, 512]  (2 * 256)
    device const float*  v_raw     [[buffer(2)]], // [T, 512]  (2 * 256)
    device const ushort* q_norm    [[buffer(3)]], // BF16 [256] (1+w!)
    device const ushort* k_norm    [[buffer(4)]], // BF16 [256] (1+w!)
    device float*        q_out     [[buffer(5)]], // [T, 2048] (8 * 256)
    device float*        gate_out  [[buffer(6)]], // [T, 2048] (8 * 256)
    device half*         k_cache   [[buffer(7)]], // [2, max_seq, 256]
    device half*         v_cache   [[buffer(8)]], // [2, max_seq, 256]
    constant uint&       start_pos   [[buffer(9)]],
    constant uint&       max_seq     [[buffer(10)]],
    constant float&      theta       [[buffer(11)]],
    constant float&      eps         [[buffer(12)]],
    constant float&      norm_offset [[buffer(13)]],
    uint2 tgid                       [[threadgroup_position_in_grid]], // x=0..9, y=t
    uint tid                         [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                       [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                         [[thread_index_in_simdgroup]])      // 0..31
{
    uint t = tgid.y;
    uint pos = start_pos + t;
    threadgroup float sg_buf[8];
    threadgroup float s_buf[256];

    if (tgid.x < 8u) {
        uint h = tgid.x;
        float qv = q_raw[uint64_t(t) * 4096u + h * 512u + tid];
        gate_out[uint64_t(t) * 2048u + h * 256u + tid] = q_raw[uint64_t(t) * 4096u + h * 512u + 256u + tid];

        float ss = simd_sum(qv * qv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8u) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = qv * sg_buf[0] * (norm_offset + bf16_to_f32(q_norm[tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ov = s_buf[tid];
        if (tid < 32u) {
            float ang = float(pos) / pow(theta, float(2u * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32u] * sin(ang);
        } else if (tid < 64u) {
            uint i = tid - 32u;
            float ang = float(pos) / pow(theta, float(2u * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        q_out[uint64_t(t) * 2048u + h * 256u + tid] = ov;
    } else {
        uint h = tgid.x - 8u;
        float kv = k_raw[uint64_t(t) * 512u + h * 256u + tid];
        float ss = simd_sum(kv * kv);
        if (lid == 0) sg_buf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8u) ? sg_buf[lid] : 0.0f);
            if (lid == 0) sg_buf[0] = rsqrt(tot / 256.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = kv * sg_buf[0] * (norm_offset + bf16_to_f32(k_norm[tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ov = s_buf[tid];
        if (tid < 32u) {
            float ang = float(pos) / pow(theta, float(2u * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32u] * sin(ang);
        } else if (tid < 64u) {
            uint i = tid - 32u;
            float ang = float(pos) / pow(theta, float(2u * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        uint64_t dst = (uint64_t(h) * max_seq + pos) * 256u + tid;
        k_cache[dst] = clamp_f16(ov);
        v_cache[dst] = clamp_f16(v_raw[uint64_t(t) * 512u + h * 256u + tid]);
    }
}

// Online-softmax GQA 8:2 SDPA + sigmoid(gate) -> half [T_q, 2048]
// Works for LM decode (T_q=1, causal), LM prefill (T_q>1, causal), Text Encoders (causal), and DiT (unmasked valid_len)!
// Grid: (8 heads, T_q) TGs x 256 threads (8 SGs x 32 lanes)
kernel void ace_gqa_sdpa_gated(
    device const float* q_in      [[buffer(0)]], // [T_q, 2048]
    device const float* gate_in   [[buffer(1)]], // [T_q, 2048]
    device const half*  k_cache   [[buffer(2)]], // [2, max_seq, 256]
    device const half*  v_cache   [[buffer(3)]], // [2, max_seq, 256]
    device half*        out_h     [[buffer(4)]], // [T_q, 2048]
    constant uint&      start_pos [[buffer(5)]], // global pos of q[0] (0 for DiT/text enc)
    constant uint&      kv_len    [[buffer(6)]], // valid key length (for unmasked) or max key len
    constant uint&      max_seq   [[buffer(7)]],
    constant uint&      is_causal [[buffer(8)]], // 1=causal (k <= start_pos+tq), 0=unmasked (k < kv_len)
    uint2 tgid                    [[threadgroup_position_in_grid]], // x=h (0..7), y=tq
    uint tid                      [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint h = tgid.x;
    uint tq = tgid.y;
    uint kvh = h >> 2; // 8 heads / 2 kv_heads = 4
    uint q_pos = start_pos + tq;
    uint k_end = is_causal ? min(q_pos + 1u, kv_len) : kv_len;

    const float scale = 0.0625f; // 1 / sqrt(256)
    float qv = q_in[uint64_t(tq) * 2048u + h * 256u + tid];

    // Each thread holds 1 dim of Q (tid = 0..255), accumulates 1 dim of O!
    // Dot product across 256 dims via 8-SG threadgroup reduction, tiling 8 keys per barrier?
    // Even faster: each SG processes keys strided by 8, holds full 8-float q_vec per lane (32*8=256)!
    // Wait: let's do 8-way key parallelism across the 8 SGs (zero barrier inside key loop, 1 merge at end)!
    float q8[8];
    device const float* q_ptr = q_in + uint64_t(tq) * 2048u + h * 256u;
    for (uint u = 0; u < 8u; ++u) q8[u] = q_ptr[lid * 8u + u];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    device const half* k_base = k_cache + uint64_t(kvh) * max_seq * 256u;
    device const half* v_base = v_cache + uint64_t(kvh) * max_seq * 256u;

    for (uint k = sg_id; k < k_end; k += 8u) {
        device const half4* kp = (device const half4*)(k_base + uint64_t(k) * 256u + lid * 8u);
        half4 k0 = kp[0], k1 = kp[1];
        float dp = q8[0]*float(k0.x) + q8[1]*float(k0.y) + q8[2]*float(k0.z) + q8[3]*float(k0.w)
                 + q8[4]*float(k1.x) + q8[5]*float(k1.y) + q8[6]*float(k1.z) + q8[7]*float(k1.w);
        float score = simd_sum(dp) * scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        device const half4* vp = (device const half4*)(v_base + uint64_t(k) * 256u + lid * 8u);
        half4 v0 = vp[0], v1 = vp[1];
        o8[0] = fma(p, float(v0.x), o8[0] * alpha);
        o8[1] = fma(p, float(v0.y), o8[1] * alpha);
        o8[2] = fma(p, float(v0.z), o8[2] * alpha);
        o8[3] = fma(p, float(v0.w), o8[3] * alpha);
        o8[4] = fma(p, float(v1.x), o8[4] * alpha);
        o8[5] = fma(p, float(v1.y), o8[5] * alpha);
        o8[6] = fma(p, float(v1.z), o8[6] * alpha);
        o8[7] = fma(p, float(v1.w), o8[7] * alpha);
    }

    // Merge 8 SGs via threadgroup memory
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 256];
    if (lid == 0) {
        tg_m[sg_id] = m_i;
        tg_l[sg_id] = l_i;
    }
    for (uint u = 0; u < 8u; ++u) tg_o[sg_id * 256u + lid * 8u + u] = o8[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Every thread tid=0..255 reduces its own single output dimension across the 8 SGs!
    float g_m = -1e30f;
    for (uint s = 0; s < 8u; ++s) g_m = max(g_m, tg_m[s]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (uint s = 0; s < 8u; ++s) {
        if (tg_l[s] > 0.0f) {
            float w = exp(tg_m[s] - g_m);
            g_l += tg_l[s] * w;
            g_o += tg_o[s * 256u + tid] * w;
        }
    }
    float val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    float gate = fast_sigmoid(gate_in[uint64_t(tq) * 2048u + h * 256u + tid]);
    out_h[uint64_t(tq) * 2048u + h * 256u + tid] = clamp_f16(val * gate);
    (void)qv;
}

// ============================================================================
// E. DIT & TEXT ENCODER KERNELS (BF16 HARDWARE AMX + 16-SLOT AUDIO REFINER)
// ============================================================================

// BF16 Hardware AMX GEMM: Y[M, N] = (X_h[M, K] @ W_bf16[N, K]^T) * out_scale + optional bias_bf16[N]
// Grid: (ceil(N/32), ceil(M/32)) TGs x 128 threads
kernel void ace_gemm_bf16_amx(
    device const half*   X_h       [[buffer(0)]],
    device const ushort* W_bf16    [[buffer(1)]],
    device const ushort* bias_bf16 [[buffer(2)]], // optional (ignored if has_bias == 0)
    device float*        Y         [[buffer(3)]],
    constant uint&       M         [[buffer(4)]],
    constant uint&       N         [[buffer(5)]],
    constant uint&       K         [[buffer(6)]],
    constant uint&       has_bias  [[buffer(7)]],
    constant uint&       add_mode  [[buffer(8)]], // 0=write, 1=add
    constant float&      out_scale [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    if (n0 >= N || m0 >= M) return;

    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;        // 0..31
    uint c_idx = (tid & 3u) * 8u; // 0, 8, 16, 24

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        uint gm = m0 + r_idx;
        if (gm < M) {
            device const half4* xp = (device const half4*)(X_h + uint64_t(gm) * K + k0 + c_idx);
            *(threadgroup half4*)(As + r_idx * 32u + c_idx)      = xp[0];
            *(threadgroup half4*)(As + r_idx * 32u + c_idx + 4u) = xp[1];
        } else {
            *(threadgroup half4*)(As + r_idx * 32u + c_idx)      = half4(0.0h);
            *(threadgroup half4*)(As + r_idx * 32u + c_idx + 4u) = half4(0.0h);
        }

        uint gn = n0 + r_idx;
        if (gn < N) {
            device const ushort4* wp = (device const ushort4*)(W_bf16 + uint64_t(gn) * K + k0 + c_idx);
            ushort4 w0 = wp[0], w1 = wp[1];
            Bs[(c_idx + 0u) * 32u + r_idx] = half(bf16_to_f32(w0.x));
            Bs[(c_idx + 1u) * 32u + r_idx] = half(bf16_to_f32(w0.y));
            Bs[(c_idx + 2u) * 32u + r_idx] = half(bf16_to_f32(w0.z));
            Bs[(c_idx + 3u) * 32u + r_idx] = half(bf16_to_f32(w0.w));
            Bs[(c_idx + 4u) * 32u + r_idx] = half(bf16_to_f32(w1.x));
            Bs[(c_idx + 5u) * 32u + r_idx] = half(bf16_to_f32(w1.y));
            Bs[(c_idx + 6u) * 32u + r_idx] = half(bf16_to_f32(w1.z));
            Bs[(c_idx + 7u) * 32u + r_idx] = half(bf16_to_f32(w1.w));
        } else {
            for (uint u = 0; u < 8u; ++u) Bs[(c_idx + u) * 32u + r_idx] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + ks * 32u + (sg_n + 0u), 32);
            simdgroup_load(b1, Bs + ks * 32u + (sg_n + 8u), 32);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32 * 32];
    simdgroup_store(acc[0][0], Cs + (sg_m + 0u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[0][1], Cs + (sg_m + 0u) * 32u + (sg_n + 8u), 32);
    simdgroup_store(acc[1][0], Cs + (sg_m + 8u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[1][1], Cs + (sg_m + 8u) * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint c = i & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < M && gn < N) {
            float val = Cs[i] * out_scale;
            if (has_bias) val += bf16_to_f32(bias_bf16[gn]);
            if (add_mode) Y[uint64_t(gm) * N + gn] += val;
            else          Y[uint64_t(gm) * N + gn]  = val;
        }
    }
}

// BF16 embedding table lookup -> F32 [T, D] (or half if out_h != null)
kernel void ace_embed_bf16(
    device const ushort* table   [[buffer(0)]],
    device const int*    ids     [[buffer(1)]],
    device float*        out_f32 [[buffer(2)]],
    device half*         out_h   [[buffer(3)]],
    constant uint&       T       [[buffer(4)]],
    constant uint&       D       [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]]) // x=d, y=t
{
    if (gid.x >= D || gid.y >= T) return;
    uint id = uint(ids[gid.y]);
    float v = bf16_to_f32(table[uint64_t(id) * D + gid.x]);
    if (out_f32) out_f32[uint64_t(gid.y) * D + gid.x] = v;
    if (out_h)   out_h[uint64_t(gid.y) * D + gid.x]   = clamp_f16(v);
}

// Assemble DiT [model_frames, 8192] half input = [target(2048) | src(2048) | mask_emb(2048) | time_emb(2048)]
kernel void ace_dit_pack_audio_8192(
    device const float*  target_f32 [[buffer(0)]], // [F, 2048]
    device const float*  src_f32    [[buffer(1)]], // [F, 2048]
    device const ushort* mask_emb   [[buffer(2)]], // BF16 [2, 2048]
    device const ushort* time_emb   [[buffer(3)]], // BF16 [4096, 2048]
    device const int*    masks      [[buffer(4)]], // [F]
    device const int*    marks      [[buffer(5)]], // [F]
    device half*         out_8192   [[buffer(6)]], // half [F, 8192]
    constant uint&       frames     [[buffer(7)]],
    uint2 gid                       [[thread_position_in_grid]]) // x=d (0..2047), y=f
{
    uint d = gid.x;
    uint f = gid.y;
    if (d >= 2048u || f >= frames) return;
    uint64_t dst = uint64_t(f) * 8192u;
    out_8192[dst + 0u    + d] = clamp_f16(target_f32[uint64_t(f) * 2048u + d]);
    out_8192[dst + 2048u + d] = clamp_f16(src_f32[uint64_t(f) * 2048u + d]);
    uint m_id = uint(masks[f]);
    uint t_id = uint(marks[f]);
    out_8192[dst + 4096u + d] = clamp_f16(bf16_to_f32(mask_emb[uint64_t(m_id) * 2048u + d]));
    out_8192[dst + 6144u + d] = clamp_f16(bf16_to_f32(time_emb[uint64_t(t_id) * 2048u + d]));
}

// 16-Slot Audio Refiner SDPA (exact dit.py:107-120 & cpp_dit.h:369-381)
// Operates ONLY on valid audio positions [audio_start .. valid_end - 1].
// Grid: (heads, valid_audio_frames) TGs x 128 threads (or 256 threads for head_dim=256)
// Launch with threadgroup size = head_dim (128 for GDN layers 18,20,21,22; 256 for Attn layers 19,23)!
kernel void ace_dit_refiner(
    device const float* query      [[buffer(0)]], // [total, 2048]
    device const float* ref_key    [[buffer(1)]], // F32 [heads, 16, head_dim]
    device const float* ref_val    [[buffer(2)]], // F32 [heads, 16, head_dim]
    device float*       update     [[buffer(3)]], // [total, 2048] in-place add!
    constant uint&      audio_start [[buffer(4)]],
    constant uint&      head_dim    [[buffer(5)]],
    constant float&     ref_scale   [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]], // x=h, y=audio_idx
    uint tid                        [[thread_index_in_threadgroup]], // 0..head_dim-1
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint pos = audio_start + tgid.y;
    uint n_sg = head_dim >> 5; // 4 for 128, 8 for 256

    float qv = query[uint64_t(pos) * 2048u + h * head_dim + tid];
    float inv_sqrt_d = rsqrt(float(head_dim));

    threadgroup float sg_buf[8];
    threadgroup float scores[16];

    device const float* kh = ref_key + uint64_t(h) * 16u * head_dim;
    for (uint s = 0; s < 16u; ++s) {
        float dp = simd_sum(qv * kh[s * head_dim + tid]);
        if (lid == 0) sg_buf[sg_id] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < n_sg) ? sg_buf[lid] : 0.0f);
            if (lid == 0) scores[s] = tot * inv_sqrt_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Softmax over 16 slots (computed cleanly in lane 0..15 of sg 0)
    if (sg_id == 0 && lid < 16u) {
        float sc = scores[lid];
        float mx = sc;
        for (uint off = 8u; off > 0u; off >>= 1u) mx = max(mx, simd_shuffle_xor(mx, off));
        float ex = exp(sc - mx);
        float sum = ex;
        for (uint off = 8u; off > 0u; off >>= 1u) sum += simd_shuffle_xor(sum, off);
        scores[lid] = ex / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* vh = ref_val + uint64_t(h) * 16u * head_dim;
    float acc = 0.0f;
    for (uint s = 0; s < 16u; ++s) {
        acc = fma(scores[s], vh[s * head_dim + tid], acc);
    }
    update[uint64_t(pos) * 2048u + h * head_dim + tid] += acc * ref_scale;
}

// ============================================================================
// F. SPECTRAL AUDIO DECODER KERNELS (FP16 AMX IMPLICIT-IM2COL)
// ============================================================================

kernel void ace_dec_snake_1d_f32_to_f16(
    device const float* src      [[buffer(0)]],
    device const float* alpha    [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device half*        dst_h    [[buffer(3)]],
    constant uint&      T        [[buffer(4)]],
    constant uint&      C        [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]]) // x=c, y=t
{
    if (gid.x >= C || gid.y >= T) return;
    uint64_t idx = uint64_t(gid.y) * C + gid.x;
    float x = src[idx];
    float s = sin(x * alpha[gid.x]);
    dst_h[idx] = clamp_f16(fma(inv_beta[gid.x] * s, s, x));
}

kernel void ace_dec_snake_2d_f16(
    device const half*  src      [[buffer(0)]],
    device const float* alpha    [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device half*        dst      [[buffer(3)]],
    constant uint&      total    [[buffer(4)]], // T * F * C
    constant uint&      F        [[buffer(5)]],
    constant uint&      C        [[buffer(6)]],
    uint idx                     [[thread_position_in_grid]])
{
    if (idx >= total) return;
    uint f = (idx / C) % F;
    float x = float(src[idx]);
    float s = sin(x * alpha[f]);
    dst[idx] = clamp_f16(fma(inv_beta[f] * s, s, x));
}

// Reshape bottleneck [T, 8192] (stored as [T, 1024 ch, 8 freq]) -> [T, 8 freq, 1024 ch] FP16
kernel void ace_dec_bottleneck_reshape(
    device const float* src_f32 [[buffer(0)]], // [T, 8192]
    device half*        dst_h   [[buffer(1)]], // [T, 8, 1024]
    constant uint&      T       [[buffer(2)]],
    uint3 gid                   [[thread_position_in_grid]]) // x=c(0..1023), y=f(0..7), z=t
{
    if (gid.x >= 1024u || gid.y >= 8u || gid.z >= T) return;
    float v = src_f32[uint64_t(gid.z) * 8192u + gid.x * 8u + gid.y];
    dst_h[(uint64_t(gid.z) * 8u + gid.y) * 1024u + gid.x] = clamp_f16(v);
}

// Split pre_split output [T, 8, 2048] -> side (0=left [0..1023], 1=right [1024..2047]) [T, 8, 1024]
kernel void ace_dec_split_side(
    device const half* src   [[buffer(0)]],
    device half*       dst   [[buffer(1)]],
    constant uint&     TF    [[buffer(2)]], // T * 8
    constant uint&     side  [[buffer(3)]], // 0 or 1
    uint2 gid                [[thread_position_in_grid]]) // x=c(0..1023), y=tf
{
    if (gid.x >= 1024u || gid.y >= TF) return;
    dst[uint64_t(gid.y) * 1024u + gid.x] = src[uint64_t(gid.y) * 2048u + side * 1024u + gid.x];
}

// FP16 AMX GEMM: Y[M, N] = X_h[M, K] @ W_h[N, K]^T + bias_f32[N] (+ optional residual_f32)
// Writes either Y_f32 (if write_f32 != 0) or Y_h (if write_f32 == 0).
kernel void ace_dec_gemm_f16_amx(
    device const half*  X_h      [[buffer(0)]],
    device const half*  W_h      [[buffer(1)]],
    device const float* bias_f32 [[buffer(2)]],
    device float*       Y_f32    [[buffer(3)]],
    device half*        Y_h      [[buffer(4)]],
    constant uint&      M        [[buffer(5)]],
    constant uint&      N        [[buffer(6)]],
    constant uint&      K        [[buffer(7)]],
    constant uint&      write_f32 [[buffer(8)]],
    constant uint&      add_mode  [[buffer(9)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    if (n0 >= N || m0 >= M) return;

    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;
    uint c_idx = (tid & 3u) * 8u;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        uint gm = m0 + r_idx;
        if (gm < M) {
            device const half4* xp = (device const half4*)(X_h + uint64_t(gm) * K + k0 + c_idx);
            *(threadgroup half4*)(As + r_idx * 32u + c_idx)      = xp[0];
            *(threadgroup half4*)(As + r_idx * 32u + c_idx + 4u) = xp[1];
        } else {
            *(threadgroup half4*)(As + r_idx * 32u + c_idx)      = half4(0.0h);
            *(threadgroup half4*)(As + r_idx * 32u + c_idx + 4u) = half4(0.0h);
        }

        uint gn = n0 + r_idx;
        if (gn < N) {
            device const half4* wp = (device const half4*)(W_h + uint64_t(gn) * K + k0 + c_idx);
            half4 w0 = wp[0], w1 = wp[1];
            Bs[(c_idx + 0u) * 32u + r_idx] = w0.x;
            Bs[(c_idx + 1u) * 32u + r_idx] = w0.y;
            Bs[(c_idx + 2u) * 32u + r_idx] = w0.z;
            Bs[(c_idx + 3u) * 32u + r_idx] = w0.w;
            Bs[(c_idx + 4u) * 32u + r_idx] = w1.x;
            Bs[(c_idx + 5u) * 32u + r_idx] = w1.y;
            Bs[(c_idx + 6u) * 32u + r_idx] = w1.z;
            Bs[(c_idx + 7u) * 32u + r_idx] = w1.w;
        } else {
            for (uint u = 0; u < 8u; ++u) Bs[(c_idx + u) * 32u + r_idx] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + ks * 32u + (sg_n + 0u), 32);
            simdgroup_load(b1, Bs + ks * 32u + (sg_n + 8u), 32);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32 * 32];
    simdgroup_store(acc[0][0], Cs + (sg_m + 0u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[0][1], Cs + (sg_m + 0u) * 32u + (sg_n + 8u), 32);
    simdgroup_store(acc[1][0], Cs + (sg_m + 8u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[1][1], Cs + (sg_m + 8u) * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint c = i & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < M && gn < N) {
            float v = Cs[i] + bias_f32[gn];
            if (write_f32) {
                if (add_mode) Y_f32[uint64_t(gm) * N + gn] += v;
                else          Y_f32[uint64_t(gm) * N + gn]  = v;
            } else {
                if (add_mode) Y_h[uint64_t(gm) * N + gn] = clamp_f16(float(Y_h[uint64_t(gm) * N + gn]) + v);
                else          Y_h[uint64_t(gm) * N + gn] = clamp_f16(v);
            }
        }
    }
}

struct Conv2dParams {
    uint T_in;
    uint F_in;
    uint C_in;
    uint C_out;     // channels per phase (or total out_c for conv1)
    uint N_total;   // n_tp * n_fp * C_out (for conv1: C_out)
    uint KT;
    uint KF;
    uint pad_t;
    uint pad_f;
    uint stride_t;  // output upsample stride_t (1 for conv1)
    uint stride_f;  // output upsample stride_f (1 for conv1)
    uint n_tp;
    uint n_fp;
    uint mode;      // 0 = conv1 (+bias +fused Snake2D), 1 = phase upsample scatter (+shortcut)
    uint t_phases[4];
    uint f_phases[4];
};

// Implicit-im2col FP16 Hardware AMX 2D Convolution!
// Handles BOTH conv1 (with fused bias + Snake2D!) AND phase-decomposed transposed_conv (with fused scatter + shortcut add!)
// Grid: (ceil(N_total/32), ceil((T_in*F_in)/32)) TGs x 128 threads
kernel void ace_dec_conv2d_amx(
    device const half*      X_h       [[buffer(0)]], // [T_in, F_in, C_in]
    device const half*      W_h       [[buffer(1)]], // [N_total, KT*KF*C_in]
    device const float*     bias_f32  [[buffer(2)]], // mode 0: conv1_b [C_out]
    device const float*     alpha     [[buffer(3)]], // mode 0: snake alpha [F_in]
    device const float*     inv_beta  [[buffer(4)]], // mode 0: snake inv_beta [F_in]
    device const half*      shortcut  [[buffer(5)]], // mode 1: [T_in, F_in, C_out]
    device half*            Y_h       [[buffer(6)]], // mode 0: [T_in, F_in, C_out]; mode 1: [T_in*st, F_in*sf, C_out]
    constant Conv2dParams&  p         [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    uint M = p.T_in * p.F_in;
    if (n0 >= p.N_total || m0 >= M) return;

    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = tid >> 2;        // 0..31
    uint c_idx = (tid & 3u) * 8u; // 0, 8, 16, 24
    uint K_total = p.KT * p.KF * p.C_in;

    // Precompute (t_out, f_out) for this thread's A-row
    uint gm = m0 + r_idx;
    int t_base = int(gm / p.F_in) - int(p.pad_t);
    int f_base = int(gm % p.F_in) - int(p.pad_f);
    uint gn = n0 + r_idx;

    for (uint dt = 0; dt < p.KT; ++dt) {
        int ti = t_base + int(dt);
        bool t_ok = (gm < M) && (ti >= 0) && (ti < int(p.T_in));
        for (uint df = 0; df < p.KF; ++df) {
            int fi = f_base + int(df);
            bool in_ok = t_ok && (fi >= 0) && (fi < int(p.F_in));
            uint64_t x_pix_off = in_ok ? ((uint64_t(ti) * p.F_in + uint(fi)) * p.C_in) : 0u;
            uint k_tap_off = (dt * p.KF + df) * p.C_in;

            for (uint ic0 = 0; ic0 < p.C_in; ic0 += 32u) {
                if (in_ok) {
                    device const half4* xp = (device const half4*)(X_h + x_pix_off + ic0 + c_idx);
                    *(threadgroup half4*)(As + r_idx * 32u + c_idx)      = xp[0];
                    *(threadgroup half4*)(As + r_idx * 32u + c_idx + 4u) = xp[1];
                } else {
                    *(threadgroup half4*)(As + r_idx * 32u + c_idx)      = half4(0.0h);
                    *(threadgroup half4*)(As + r_idx * 32u + c_idx + 4u) = half4(0.0h);
                }

                if (gn < p.N_total) {
                    device const half4* wp = (device const half4*)(W_h + uint64_t(gn) * K_total + k_tap_off + ic0 + c_idx);
                    half4 w0 = wp[0], w1 = wp[1];
                    Bs[(c_idx + 0u) * 32u + r_idx] = w0.x;
                    Bs[(c_idx + 1u) * 32u + r_idx] = w0.y;
                    Bs[(c_idx + 2u) * 32u + r_idx] = w0.z;
                    Bs[(c_idx + 3u) * 32u + r_idx] = w0.w;
                    Bs[(c_idx + 4u) * 32u + r_idx] = w1.x;
                    Bs[(c_idx + 5u) * 32u + r_idx] = w1.y;
                    Bs[(c_idx + 6u) * 32u + r_idx] = w1.z;
                    Bs[(c_idx + 7u) * 32u + r_idx] = w1.w;
                } else {
                    for (uint u = 0; u < 8u; ++u) Bs[(c_idx + u) * 32u + r_idx] = half(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint ks = 0; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
                    simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
                    simdgroup_load(b0, Bs + ks * 32u + (sg_n + 0u), 32);
                    simdgroup_load(b1, Bs + ks * 32u + (sg_n + 8u), 32);
                    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup float Cs[32 * 32];
    simdgroup_store(acc[0][0], Cs + (sg_m + 0u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[0][1], Cs + (sg_m + 0u) * 32u + (sg_n + 8u), 32);
    simdgroup_store(acc[1][0], Cs + (sg_m + 8u) * 32u + (sg_n + 0u), 32);
    simdgroup_store(acc[1][1], Cs + (sg_m + 8u) * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint F_out = p.F_in * p.stride_f;
    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint c = i & 31u;
        uint out_m = m0 + r;
        uint out_n = n0 + c;
        if (out_m >= M || out_n >= p.N_total) continue;

        uint t_in = out_m / p.F_in;
        uint f_in = out_m % p.F_in;
        float v = Cs[i];

        if (p.mode == 0u) {
            // conv1 + bias + fused Snake2D!
            v += bias_f32[out_n];
            float s = sin(v * alpha[f_in]);
            v = fma(inv_beta[f_in] * s, s, v);
            Y_h[uint64_t(out_m) * p.C_out + out_n] = clamp_f16(v);
        } else {
            // Phase upsample scatter + shortcut add (shortcut already includes proj_bias + tconv_bias!)
            uint oc = out_n % p.C_out;
            uint phase_idx = out_n / p.C_out;
            uint fi_p = phase_idx % p.n_fp;
            uint ti_p = phase_idx / p.n_fp;
            uint t_out = t_in * p.stride_t + p.t_phases[ti_p];
            uint f_out = f_in * p.stride_f + p.f_phases[fi_p];
            float sc = float(shortcut[uint64_t(out_m) * p.C_out + oc]);
            Y_h[(uint64_t(t_out) * F_out + f_out) * p.C_out + oc] = clamp_f16(v + sc);
        }
    }
}

// Output 7x7 conv: X_h [T, 2048, 128] * W_h [2, 49*128] + bias_f32 [2] -> spec_f32 [T, 2048, 2]
// Grid: (2048, T) TGs x 32 threads (1 SG per pixel computes BOTH real & imag in parallel!)
kernel void ace_dec_output_conv7x7(
    device const half*  X_h      [[buffer(0)]], // [T, 2048, 128]
    device const half*  W_h      [[buffer(1)]], // [2, 49 * 128]
    device const float* bias_f32 [[buffer(2)]], // [2]
    device float*       spec_f32 [[buffer(3)]], // [T, 2048, 2]
    constant uint&      T        [[buffer(4)]],
    constant uint&      F        [[buffer(5)]], // 2048
    uint2 tgid                   [[threadgroup_position_in_grid]], // x=f, y=t
    uint lid                     [[thread_index_in_simdgroup]])    // 0..31 (4 channels per lane)
{
    uint f = tgid.x;
    uint t = tgid.y;
    if (f >= F || t >= T) return;

    float a0 = 0.0f, a1 = 0.0f;
    uint c_off = lid * 4u;
    for (int dt = -3; dt <= 3; ++dt) {
        int ti = int(t) + dt;
        if (ti < 0 || ti >= int(T)) continue;
        for (int df = -3; df <= 3; ++df) {
            int fi = int(f) + df;
            if (fi < 0 || fi >= int(F)) continue;
            uint tap = uint((dt + 3) * 7 + (df + 3));
            half4 x4 = *(device const half4*)(X_h + (uint64_t(ti) * F + uint(fi)) * 128u + c_off);
            half4 w0 = *(device const half4*)(W_h + (uint64_t(0) * 49u + tap) * 128u + c_off);
            half4 w1 = *(device const half4*)(W_h + (uint64_t(1) * 49u + tap) * 128u + c_off);
            a0 += dot(float4(x4), float4(w0));
            a1 += dot(float4(x4), float4(w1));
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lid == 0) {
        uint64_t dst = (uint64_t(t) * F + f) * 2u;
        spec_f32[dst + 0u] = a0 + bias_f32[0];
        spec_f32[dst + 1u] = a1 + bias_f32[1];
    }
}
