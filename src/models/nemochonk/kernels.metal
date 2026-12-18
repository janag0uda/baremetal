#include <metal_stdlib>
using namespace metal;

// ============================================================================
// NemoChonk (Mistral 5 Nano 95B-A7B) Bare-Metal Apple7/M1 Ultra Metal 3.0 Kernels
//   * Native OCP MXFP4 (E2M1 + UE8M0, group_size=32) Switch-MLP MoE kernels
//   * Zero-shared-memory Register-AMX Q8 affine (group_size=64) GEMM/GEMV
//   * 3-stream WideResidual read/write + fused RMSNorm
//   * Gated DeltaProduct (GDP) 3-Householder linear attention + zero-copy MTP snapshots
//   * NoPE 16:1 MQA + DSA Lightning Indexer (topk=2048)
//   * Latent MoE (512 experts, top-10, 768-d latent, clamped squared-ReLU)
// ============================================================================

constant half E2M1_LUT[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

static inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline float ue8m0_to_f32(uchar e) {
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23);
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

static inline float clamped_sq_relu(float x, float limit) {
    if (limit > 0.0f) {
        x = limit * tanh(x * (1.0f / limit));
    }
    x = max(x, 0.0f);
    return x * x;
}

// Dot product of 32 OCP MXFP4 weights (packed in uint4) with 32 half activations (FP32 accumulation for high-magnitude squared-ReLU inputs!)
static inline float dot_mxfp4_32(uint4 p, device const half4* xp) {
    float4 acc = float4(0.0f);
    #define MX4_W8(word, idx) { \
        float4 x0 = float4(xp[(idx) * 2]); \
        float4 x1 = float4(xp[(idx) * 2 + 1]); \
        float4 w0 = float4(E2M1_LUT[(word) & 15u], E2M1_LUT[((word) >> 4) & 15u], \
                           E2M1_LUT[((word) >> 8) & 15u], E2M1_LUT[((word) >> 12) & 15u]); \
        float4 w1 = float4(E2M1_LUT[((word) >> 16) & 15u], E2M1_LUT[((word) >> 20) & 15u], \
                           E2M1_LUT[((word) >> 24) & 15u], E2M1_LUT[((word) >> 28) & 15u]); \
        acc = fma(x0, w0, fma(x1, w1, acc)); \
    }
    MX4_W8(p.x, 0);
    MX4_W8(p.y, 1);
    MX4_W8(p.z, 2);
    MX4_W8(p.w, 3);
    #undef MX4_W8
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// Apple7/8 (M1/M2) register-matrix MMA helpers (zero smem, zero K-loop barriers!)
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

// ============================================================================
// 1. Embeddings: Q8 affine lookup -> broadcast into 3-stream WideResidual [M, 3, D]
//    and single-stream lookup (for MTP embed)
// ============================================================================
kernel void nc_embed_wide_batch_q8(
    device const uint*    W        [[buffer(0)]],
    device const ushort*  S        [[buffer(1)]],
    device const ushort*  B        [[buffer(2)]],
    device const int*     tok_ids  [[buffer(3)]], // [M]
    device float*         streams  [[buffer(4)]], // [M, 3, D]
    constant uint&        D        [[buffer(5)]],
    constant uint&        M        [[buffer(6)]],
    uint2 gid                      [[thread_position_in_grid]]) // (D, M)
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    uint64_t tok = uint64_t(tok_ids[m]);
    uint g = d >> 6;
    uint packed = W[tok * (D >> 2) + (d >> 2)];
    float sc = bf16_to_f32(S[tok * (D >> 6) + g]);
    float bi = bf16_to_f32(B[tok * (D >> 6) + g]);
    float val = float((packed >> (8 * (d & 3))) & 0xFFu) * sc + bi;
    uint64_t base = uint64_t(m) * (3 * D);
    streams[base + 0 * D + d] = val;
    streams[base + 1 * D + d] = val;
    streams[base + 2 * D + d] = val;
}

kernel void nc_embed_single_q8(
    device const uint*    W        [[buffer(0)]],
    device const ushort*  S        [[buffer(1)]],
    device const ushort*  B        [[buffer(2)]],
    device const int*     tok_ids  [[buffer(3)]], // [M]
    device float*         out_f    [[buffer(4)]], // [M, D]
    constant uint&        D        [[buffer(5)]],
    constant uint&        M        [[buffer(6)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    uint64_t tok = uint64_t(tok_ids[m]);
    uint g = d >> 6;
    uint packed = W[tok * (D >> 2) + (d >> 2)];
    float sc = bf16_to_f32(S[tok * (D >> 6) + g]);
    float bi = bf16_to_f32(B[tok * (D >> 6) + g]);
    out_f[uint64_t(m) * D + d] = float((packed >> (8 * (d & 3))) & 0xFFu) * sc + bi;
}

// ============================================================================
// 2. WideResidual Read + RMSNorm & Write (3 streams, scalar weights)
// ============================================================================
// Grid: M TGs x 256 threads (D=3072 -> 768 float4s -> 3 float4s per thread, register-resident!)
kernel void nc_wide_read_rms_norm(
    device const float*   streams  [[buffer(0)]], // [M, 3, D]
    device const ushort*  norm_w   [[buffer(1)]], // [D] bf16
    device half*          out_h    [[buffer(2)]], // [M, D] half
    device float*         out_f    [[buffer(3)]], // [M, D] float (optional, same or distinct)
    constant float4&      read_w   [[buffer(4)]], // (w0, w1, w2, 0)
    constant uint&        D        [[buffer(5)]],
    constant float&       eps      [[buffer(6)]],
    constant uint&        write_f  [[buffer(7)]],
    uint m                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * (3 * D);
    uint n4 = D >> 2; // 768 for D=3072
    float ss = 0.0f;
    float4 vals[4];
    uint k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        uint off = i << 2;
        float4 v0 = *(device const float4*)(streams + base + 0 * D + off);
        float4 v1 = *(device const float4*)(streams + base + 1 * D + off);
        float4 v2 = *(device const float4*)(streams + base + 2 * D + off);
        float4 v = fma(v0, read_w.x, fma(v1, read_w.y, v2 * read_w.z));
        vals[k] = v;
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

    uint64_t ob = uint64_t(m) * D;
    k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        uint off = i << 2;
        ushort4 nw = *(device const ushort4*)(norm_w + off);
        float4 nv = vals[k] * inv_rms * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y),
                                               bf16_to_f32(nw.z), bf16_to_f32(nw.w));
        *(device half4*)(out_h + ob + off) = half4(nv);
        if (write_f) *(device float4*)(out_f + ob + off) = nv;
    }
}

// Update 3-stream WideResidual: streams[s] = streams[s] * retain[s] + update * write[s]
// Grid: (D/4, M)
kernel void nc_wide_write(
    device float*         streams   [[buffer(0)]], // [M, 3, D]
    device const float*   update    [[buffer(1)]], // [M, D]
    constant float4&      retain_w  [[buffer(2)]],
    constant float4&      write_w   [[buffer(3)]],
    constant uint&        D         [[buffer(4)]],
    constant uint&        M         [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint i = gid.x, m = gid.y;
    uint n4 = D >> 2;
    if (i >= n4 || m >= M) return;
    uint off = i << 2;
    float4 u = *(device const float4*)(update + uint64_t(m) * D + off);
    uint64_t base = uint64_t(m) * (3 * D);
    device float4* s0 = (device float4*)(streams + base + 0 * D + off);
    device float4* s1 = (device float4*)(streams + base + 1 * D + off);
    device float4* s2 = (device float4*)(streams + base + 2 * D + off);
    *s0 = fma(*s0, retain_w.x, u * write_w.x);
    *s1 = fma(*s1, retain_w.y, u * write_w.y);
    *s2 = fma(*s2, retain_w.z, u * write_w.z);
}

// Generic RMSNorm: in_f [M, D] -> out_h [M, D] (and optionally out_f [M, D])
// Grid: M TGs x 256 threads
kernel void nc_rms_norm(
    device const float*   in_f    [[buffer(0)]],
    device const ushort*  norm_w  [[buffer(1)]],
    device half*          out_h   [[buffer(2)]],
    device float*         out_f   [[buffer(3)]],
    constant uint&        D       [[buffer(4)]],
    constant float&       eps     [[buffer(5)]],
    constant uint&        write_f [[buffer(6)]],
    uint m                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * D;
    uint n4 = D >> 2;
    float ss = 0.0f;
    float4 vals[4];
    uint k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        float4 v = *(device const float4*)(in_f + base + (i << 2));
        vals[k] = v;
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

    k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        uint off = i << 2;
        ushort4 nw = *(device const ushort4*)(norm_w + off);
        float4 nv = vals[k] * inv_rms * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y),
                                               bf16_to_f32(nw.z), bf16_to_f32(nw.w));
        *(device half4*)(out_h + base + off) = half4(nv);
        if (write_f) *(device float4*)(out_f + base + off) = nv;
    }
}

// Generic LayerNorm (for DSA LightningIndexer q_input_norm & k_norm):
// in_h/in_f -> out_h (with mean subtraction!)
// Grid: M TGs x 256 threads (works for D=3072 and D=128)
kernel void nc_layer_norm(
    device const float*   in_f     [[buffer(0)]],
    device const ushort*  w_bf16   [[buffer(1)]],
    device const ushort*  b_bf16   [[buffer(2)]],
    device half*          out_h    [[buffer(3)]],
    constant uint&        D        [[buffer(4)]],
    constant float&       eps      [[buffer(5)]],
    constant uint&        in_is_h  [[buffer(6)]],
    uint m                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint64_t base = uint64_t(m) * D;
    uint n4 = D >> 2;
    float sum = 0.0f;
    float4 vals[4];
    uint k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        uint off = i << 2;
        float4 v = in_is_h ? float4(*(device const half4*)(((device const half*)in_f) + base + off))
                           : *(device const float4*)(in_f + base + off);
        vals[k] = v;
        sum += (v.x + v.y) + (v.z + v.w);
    }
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        float4 d = vals[k] - mean;
        vals[k] = d;
        var += dot(d, d);
    }
    var = simd_sum(var);
    if (lid == 0) sg_buf[sg_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
        if (lid == 0) sg_buf[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sg_buf[0];

    k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        uint off = i << 2;
        ushort4 wb = *(device const ushort4*)(w_bf16 + off);
        ushort4 bb = *(device const ushort4*)(b_bf16 + off);
        float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        float4 bf = float4(bf16_to_f32(bb.x), bf16_to_f32(bb.y), bf16_to_f32(bb.z), bf16_to_f32(bb.w));
        *(device half4*)(out_h + base + off) = half4(fma(vals[k] * inv_std, wf, bf));
    }
}

// ============================================================================
// 3. Peak-BW M1 Ultra Q8 Affine GEMV (M=1) & Zero-Smem Register-AMX GEMM (M>=1)
// ============================================================================
// op_mode: 0 -> float out = v
//          1 -> half  out = half(v)
//          2 -> float out += v
//          3 -> half  out = half(clamped_sq_relu(v, 16.0f))
//          4 -> write directly into 3-stream WideResidual (aux = float4[2] {retain_w, write_w})
kernel void nc_qgemv_q8_g64(
    device const half*   x_h      [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    constant uint&       N        [[buffer(5)]],
    constant uint&       K        [[buffer(6)]],
    constant uint&       op_mode  [[buffer(7)]],
    constant float&      clamp_l  [[buffer(8)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint row0 = (tg_id * 2 + sg_id) * 2;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1, N - 1);

    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_sub = lid >> 2; // 0..7
    uint w_sub = lid & 3;  // 0..3

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub; g < ng; g += 8) {
        uint kb = g * 64 + w_sub * 16;
        device const half4* xp = (device const half4*)(x_h + kb);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint wc = kb >> 2;

        uint4 p0 = *(device const uint4*)(W + uint64_t(row0) * ku + wc);
        float4 m0 = fma(x0, float4(as_type<uchar4>(p0.x)),
                    fma(x1, float4(as_type<uchar4>(p0.y)),
                    fma(x2, float4(as_type<uchar4>(p0.z)),
                        x3 * float4(as_type<uchar4>(p0.w)))));
        a0 = fma(bf16_to_f32(S[uint64_t(row0) * ng + g]), (m0.x + m0.y) + (m0.z + m0.w),
             fma(bf16_to_f32(B[uint64_t(row0) * ng + g]), sx, a0));

        uint4 p1 = *(device const uint4*)(W + uint64_t(row1) * ku + wc);
        float4 m1 = fma(x0, float4(as_type<uchar4>(p1.x)),
                    fma(x1, float4(as_type<uchar4>(p1.y)),
                    fma(x2, float4(as_type<uchar4>(p1.z)),
                        x3 * float4(as_type<uchar4>(p1.w)))));
        a1 = fma(bf16_to_f32(S[uint64_t(row1) * ng + g]), (m1.x + m1.y) + (m1.z + m1.w),
             fma(bf16_to_f32(B[uint64_t(row1) * ng + g]), sx, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lid == 0) {
        if (op_mode == 0) {
            out[row0] = a0;
            if (row0 + 1 < N) out[row1] = a1;
        } else if (op_mode == 1) {
            ((device half*)out)[row0] = half(a0);
            if (row0 + 1 < N) ((device half*)out)[row1] = half(a1);
        } else if (op_mode == 2) {
            out[row0] += a0;
            if (row0 + 1 < N) out[row1] += a1;
        } else if (op_mode == 3) {
            ((device half*)out)[row0] = half(clamped_sq_relu(a0, clamp_l));
            if (row0 + 1 < N) ((device half*)out)[row1] = half(clamped_sq_relu(a1, clamp_l));
        }
    }
}

// Batched Register-AMX SplitK4 Q8 GEMM for arbitrary M (tiles M in blocks of 8!)
// Grid: (ceil(N / 8), ceil(M / 8), 1) x 128 threads (4 SGs split K into 4 quarters)
kernel void nc_qgemm_q8_amx(
    device const half*   x_h      [[buffer(0)]], // [M, K]
    device const uint*   W        [[buffer(1)]], // [N, K/4]
    device const ushort* S        [[buffer(2)]], // [N, K/64]
    device const ushort* B        [[buffer(3)]], // [N, K/64]
    device float*        out_f    [[buffer(4)]], // [M, N] float or half
    constant uint&       N        [[buffer(5)]],
    constant uint&       K        [[buffer(6)]],
    constant uint&       M        [[buffer(7)]],
    constant uint&       op_mode  [[buffer(8)]], // 0:f32, 1:f16, 2:f32+=, 3:f16 clamped_sq_relu
    constant float&      clamp_l  [[buffer(9)]],
    constant uint&       out_stride [[buffer(10)]], // N (or conv_dim when writing slice)
    constant uint&       out_col0   [[buffer(11)]], // 0 (or offset into conv_dim)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint n0 = tg_id.x * 8;
    uint m_base = tg_id.y * 8;
    uint m_rem = (m_base < M) ? min(8u, M - m_base) : 0u;
    if (m_rem == 0) return;

    uint ng = K >> 6;
    uint ku = K >> 2;
    uint g_per_sg = ng >> 2;
    uint g0 = sg_id * g_per_sg;
    uint g1 = (sg_id == 3) ? ng : (g0 + g_per_sg);

    uint fm = sg_lane_fm(lid);
    uint fn = sg_lane_fn(lid);
    uint g_row = n0 + fm;
    bool valid_r = (g_row < N);
    uint m0 = m_base + min(fn, m_rem - 1);
    uint m1 = m_base + min(fn + 1, m_rem - 1);

    float2 acc = float2(0.0f);
    for (uint g = g0; g < g1; ++g) {
        q8_reg_mma_group(x_h, W, S, B, g_row, valid_r, m0, m1, K, ku, ng, g, fm, fn, acc);
    }

    threadgroup float sOut[4][64];
    sOut[sg_id][fn * 8 + fm] = acc.x;
    sOut[sg_id][(fn + 1) * 8 + fm] = acc.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_rem * 8) {
        uint lm = tid >> 3;
        uint row = n0 + (tid & 7);
        if (row < N) {
            float v = (sOut[0][tid] + sOut[1][tid]) + (sOut[2][tid] + sOut[3][tid]);
            uint64_t dst = uint64_t(m_base + lm) * out_stride + out_col0 + row;
            if (op_mode == 0)      out_f[dst] = v;
            else if (op_mode == 1) ((device half*)out_f)[dst] = half(v);
            else if (op_mode == 2) out_f[dst] += v;
            else if (op_mode == 3) ((device half*)out_f)[dst] = half(clamped_sq_relu(v, clamp_l));
        }
    }
}

// ============================================================================
// 4. Tiny BF16 GEMV / GEMM (for decay_proj [24,3072], beta_proj [72,3072],
//    router gate [512,3072], indexer wk [128,3072] & weights_proj [4,3072])
//    Grid: (N, M, 1) x 64 threads (2 SGs/row, ZERO smem except 2-float reduce)
// ============================================================================
kernel void nc_bf16_gemm(
    device const half*   x_h       [[buffer(0)]], // [M, K]
    device const ushort* W         [[buffer(1)]], // [N, K] bf16
    device float*        out_f     [[buffer(2)]], // [M, N] float
    constant uint&       N         [[buffer(3)]],
    constant uint&       K         [[buffer(4)]],
    constant uint&       M         [[buffer(5)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]], // (N, M)
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint row = tg_id.x, m = tg_id.y;
    if (row >= N || m >= M) return;
    uint n4 = K >> 2;
    device const half4*   xp = (device const half4*)(x_h + uint64_t(m) * K);
    device const ushort4* wp = (device const ushort4*)(W + uint64_t(row) * K);
    float acc = 0.0f;
    for (uint i = tid; i < n4; i += 64) {
        float4 x = float4(xp[i]);
        ushort4 wb = wp[i];
        float4 w = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        acc += dot(x, w);
    }
    acc = simd_sum(acc);
    threadgroup float s[2];
    if (lid == 0) s[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lid == 0) {
        out_f[uint64_t(m) * N + row] = s[0] + s[1];
    }
}

// ============================================================================
// 5. GDP Linear Attention Kernels (H=24, Dk=128, Dv=64, R=3, conv_k=4)
//    conv_dim = 16896 = d_q(3072) + d_k(9216) + d_v(4608)
// ============================================================================
// 5a. Causal depthwise conv1d + SiLU (supports both live update and zero-copy verify snapshot!)
//     If mode == 0: updates conv_state_live in-place (for M=1 decode or prefill).
//     If mode == 1: reads conv_state_in, NEVER mutates it, writes conv_snaps[m] for m=0..M-1!
//     Grid: ceil(conv_dim / 256) TGs x 256 threads
kernel void nc_gdp_conv1d_silu(
    device const float*   qkv_raw        [[buffer(0)]], // [M, conv_dim]
    device const ushort*  conv_w         [[buffer(1)]], // [conv_dim, 4] bf16
    device float*         conv_state_in  [[buffer(2)]], // [3, conv_dim]
    device float*         conv_snaps     [[buffer(3)]], // [M, 3, conv_dim] (used when mode==1)
    device float*         mixed_out      [[buffer(4)]], // [M, conv_dim]
    constant uint&        conv_dim       [[buffer(5)]],
    constant uint&        M              [[buffer(6)]],
    constant uint&        snap_mode      [[buffer(7)]], // 0: update conv_state_in, 1: write conv_snaps
    uint c                               [[thread_position_in_grid]])
{
    if (c >= conv_dim) return;
    float s0 = conv_state_in[0 * conv_dim + c];
    float s1 = conv_state_in[1 * conv_dim + c];
    float s2 = conv_state_in[2 * conv_dim + c];
    ushort4 wb = *(device const ushort4*)(conv_w + uint64_t(c) * 4);
    float w0 = bf16_to_f32(wb.x), w1 = bf16_to_f32(wb.y),
          w2 = bf16_to_f32(wb.z), w3 = bf16_to_f32(wb.w);

    for (uint m = 0; m < M; ++m) {
        float x = qkv_raw[uint64_t(m) * conv_dim + c];
        float v = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
        mixed_out[uint64_t(m) * conv_dim + c] = fast_silu(v);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (snap_mode) {
            uint64_t sb = uint64_t(m) * (3 * conv_dim);
            conv_snaps[sb + 0 * conv_dim + c] = s0;
            conv_snaps[sb + 1 * conv_dim + c] = s1;
            conv_snaps[sb + 2 * conv_dim + c] = s2;
        }
    }
    if (!snap_mode) {
        conv_state_in[0 * conv_dim + c] = s0;
        conv_state_in[1 * conv_dim + c] = s1;
        conv_state_in[2 * conv_dim + c] = s2;
    }
}

// 5b. Normalize Q & K (exact L2Norm with eps=1e-6; Q additionally scaled by 1/sqrt(Dk))
//     + compute g_tok = exp(-exp(A_log) * softplus(decay + dt_bias)) & beta = sigmoid(beta_raw)
//     Grid: (4 * H, M, 1) x 32 threads (slot 0: Q, slots 1..3: K[r=0..2])
kernel void nc_gdp_prep_qkgb(
    device float*         mixed     [[buffer(0)]], // [M, 16896] (in-place normalize Q & K!)
    device const float*   decay_raw [[buffer(1)]], // [M, 24]
    device const float*   beta_raw  [[buffer(2)]], // [M, 72]
    device const float*   A_log     [[buffer(3)]], // [24] f32
    device const float*   dt_bias   [[buffer(4)]], // [24] f32
    device float*         g_tok     [[buffer(5)]], // [M, 24]
    device float*         beta_out  [[buffer(6)]], // [M, 72]
    constant uint&        H         [[buffer(7)]], // 24
    constant uint&        Dk        [[buffer(8)]], // 128
    constant uint&        conv_dim  [[buffer(9)]], // 16896
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (4*H, M)
    uint lid                        [[thread_index_in_simdgroup]])    // 0..31
{
    uint slot = tg_id.x; // 0..23 -> Q[h], 24..95 -> K[r, h]
    uint m = tg_id.y;
    uint64_t mb = uint64_t(m) * conv_dim;
    device float* vec = mixed + mb + uint64_t(slot) * Dk; // since d_q = H*Dk and k follows immediately!

    // Dk=128 -> 32 threads x 1 float4 each!
    float4 v = *(device const float4*)(vec + lid * 4);
    float ss = simd_sum(dot(v, v));
    float scale = rsqrt(ss + 1e-6f);
    if (slot < H) {
        scale *= rsqrt(float(Dk)); // Q gets extra 1/sqrt(Dk)
        if (lid == 0) {
            float a = decay_raw[uint64_t(m) * H + slot];
            float sp = fast_softplus(a + dt_bias[slot]);
            g_tok[uint64_t(m) * H + slot] = exp(-exp(A_log[slot]) * sp);
        }
    } else if (lid == 0) {
        uint idx = slot - H; // 0..71 = r*24 + h
        beta_out[uint64_t(m) * (3 * H) + idx] = fast_sigmoid(beta_raw[uint64_t(m) * (3 * H) + idx]);
    }
    *(device float4*)(vec + lid * 4) = v * scale;
}

// 5c. Fused 3-Householder GDP Recurrent Scan (zero-copy snapshot mode supported for MTP!)
//     State layout: [H=24, Dv=64, Dk=128] FP32
//     Grid: (Dv/4, H, 1) = (16, 24) = 384 TGs x (32, 4, 1) = 128 threads (4 Dv rows/TG)
kernel void nc_gdp_householder_scan(
    device const float*  mixed       [[buffer(0)]], // [M, 16896] (q[3072], k[9216], v[4608])
    device const float*  g_tok       [[buffer(1)]], // [M, 24]
    device const float*  beta_exp    [[buffer(2)]], // [M, 72]
    device float*        state_live  [[buffer(3)]], // [24, 64, 128] FP32
    device float*        state_snaps [[buffer(4)]], // [M, 24, 64, 128] FP32 (when snap_mode==1)
    device float*        y_out       [[buffer(5)]], // [M, 1536] FP32
    constant uint&       M           [[buffer(6)]],
    constant uint&       snap_mode   [[buffer(7)]], // 0: update state_live, 1: write state_snaps[m]
    uint2 tg_id                      [[threadgroup_position_in_grid]], // (Dv/4, H)
    uint2 tid2                       [[thread_position_in_threadgroup]]) // (0..31, 0..3)
{
    constexpr uint H = 24, Dk = 128, Dv = 64, R = 3;
    constexpr uint d_q = H * Dk;            // 3072
    constexpr uint d_k = R * H * Dk;        // 9216
    constexpr uint conv_dim = d_q + d_k + R * H * Dv; // 16896

    uint dk_t = tid2.x; // 0..31 (4 floats/thread)
    uint dv   = tg_id.x * 4 + tid2.y; // 0..63
    uint h    = tg_id.y;              // 0..23

    uint64_t state_off = (uint64_t(h) * Dv + dv) * Dk + dk_t * 4;
    float4 st = *(device const float4*)(state_live + state_off);

    for (uint m = 0; m < M; ++m) {
        uint64_t mb = uint64_t(m) * conv_dim;
        float g = g_tok[uint64_t(m) * H + h];
        st *= g;

        for (uint r = 0; r < R; ++r) {
            uint64_t koff = mb + d_q + (uint64_t(r) * H + h) * Dk + dk_t * 4;
            float4 kv = *(device const float4*)(mixed + koff);
            float kv_mem = simd_sum(dot(st, kv));
            float v_val  = mixed[mb + d_q + d_k + (uint64_t(r) * H + h) * Dv + dv];
            float b_val  = beta_exp[uint64_t(m) * (R * H) + r * H + h];
            float delta  = (v_val - kv_mem) * b_val;
            st = fma(kv, delta, st);
        }

        uint64_t qoff = mb + uint64_t(h) * Dk + dk_t * 4;
        float4 qv = *(device const float4*)(mixed + qoff);
        float out = simd_sum(dot(st, qv));
        if (dk_t == 0) {
            y_out[uint64_t(m) * (H * Dv) + h * Dv + dv] = out;
        }
        if (snap_mode) {
            uint64_t snap_base = uint64_t(m) * (H * Dv * Dk);
            *(device float4*)(state_snaps + snap_base + state_off) = st;
        }
    }
    if (!snap_mode) {
        *(device float4*)(state_live + state_off) = st;
    }
}

// 5d. GDP Output Gate + Per-Head RMSNorm + o_norm weight -> half [M, 1536]
//     Grid: (H=24, M, 1) x 32 threads (Dv=64 -> 2 floats/thread!)
kernel void nc_gdp_gate_norm(
    device const float*  y_in    [[buffer(0)]], // [M, 1536]
    device const float*  o_gate  [[buffer(1)]], // [M, 1536]
    device const ushort* o_norm  [[buffer(2)]], // [1536] bf16
    device half*         out_h   [[buffer(3)]], // [M, 1536] half
    constant float&      eps     [[buffer(4)]], // 1e-5
    uint2 tg_id                  [[threadgroup_position_in_grid]], // (24, M)
    uint lid                     [[thread_index_in_simdgroup]])    // 0..31
{
    uint h = tg_id.x, m = tg_id.y;
    uint base = uint(m) * 1536 + h * 64;
    uint d0 = lid * 2;
    float v0 = y_in[base + d0]     * fast_silu(o_gate[base + d0]);
    float v1 = y_in[base + d0 + 1] * fast_silu(o_gate[base + d0 + 1]);
    float ss = simd_sum(v0 * v0 + v1 * v1);
    float inv_rms = rsqrt(ss * (1.0f / 64.0f) + eps);
    float w0 = bf16_to_f32(o_norm[h * 64 + d0]);
    float w1 = bf16_to_f32(o_norm[h * 64 + d0 + 1]);
    out_h[base + d0]     = half(v0 * inv_rms * w0);
    out_h[base + d0 + 1] = half(v1 * inv_rms * w1);
}

// ============================================================================
// 6. DSA Sparse MQA (16 Q heads, 1 KV head, head_dim=256, NoPE!)
//    + Lightning Indexer (4 heads, dim=128, topk=2048)
// ============================================================================
// Write K, V (half [M, 256]) and Indexer K (half [M, 128]) into caches at [pos_base .. pos_base+M-1]
// Grid: (256, M)
kernel void nc_dsa_cache_write(
    device const half*  k_in      [[buffer(0)]], // [M, 256]
    device const half*  v_in      [[buffer(1)]], // [M, 256]
    device const half*  idx_k_in  [[buffer(2)]], // [M, 128]
    device half*        k_cache   [[buffer(3)]], // [max_seq, 256]
    device half*        v_cache   [[buffer(4)]], // [max_seq, 256]
    device half*        idx_cache [[buffer(5)]], // [max_seq, 128]
    constant uint&      pos_base  [[buffer(6)]],
    constant uint&      M         [[buffer(7)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= 256 || m >= M) return;
    uint pos = pos_base + m;
    k_cache[uint64_t(pos) * 256 + d] = k_in[uint64_t(m) * 256 + d];
    v_cache[uint64_t(pos) * 256 + d] = v_in[uint64_t(m) * 256 + d];
    if (d < 128) {
        idx_cache[uint64_t(pos) * 128 + d] = idx_k_in[uint64_t(m) * 128 + d];
    }
}

// 6a. Exact Dense MQA Attention (used when seq_len <= topk=2048, or for short/medium prompts)
//     Online Flash-Attention softmax over [0 .. pos_base + m]
//     Grid: (16, M, 1) x 256 threads (1 threadgroup per head/token, 8 SGs split K/V sequence!)
kernel void nc_dsa_attn_dense(
    device const half*  q_in      [[buffer(0)]], // [M, 16, 256]
    device const half*  k_cache   [[buffer(1)]], // [max_seq, 256]
    device const half*  v_cache   [[buffer(2)]], // [max_seq, 256]
    device half*        out_h     [[buffer(3)]], // [M, 16, 256]
    constant uint&      pos_base  [[buffer(4)]],
    constant uint&      M         [[buffer(5)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (16, M)
    uint tid                      [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint h = tg_id.x, m = tg_id.y;
    if (m >= M) return;
    uint kv_len = pos_base + m + 1;
    constexpr float scale = 0.0625f; // 1 / sqrt(256)

    device const half* qp = q_in + (uint64_t(m) * 16 + h) * 256;
    // Each thread in SG holds 8 dims (lid*8 .. lid*8+7) -> 32*8 = 256 dims!
    float4 q0 = float4(*(device const half4*)(qp + lid * 8));
    float4 q1 = float4(*(device const half4*)(qp + lid * 8 + 4));

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);

    for (uint t = sg_id; t < kv_len; t += 8) {
        device const half* kp = k_cache + uint64_t(t) * 256 + lid * 8;
        float4 k0 = float4(*(device const half4*)(kp));
        float4 k1 = float4(*(device const half4*)(kp + 4));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

        float new_max = max(max_s, score);
        float exp_old = exp(max_s - new_max);
        float exp_cur = exp(score - new_max);
        max_s = new_max;
        sum_e = sum_e * exp_old + exp_cur;

        device const half* vp = v_cache + uint64_t(t) * 256 + lid * 8;
        float4 v0 = float4(*(device const half4*)(vp));
        float4 v1 = float4(*(device const half4*)(vp + 4));
        acc0 = fma(acc0, exp_old, v0 * exp_cur);
        acc1 = fma(acc1, exp_old, v1 * exp_cur);
    }

    // Reduce across 8 SGs in threadgroup memory
    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float4 tg_acc0[8][32];
    threadgroup float4 tg_acc1[8][32];

    if (lid == 0) {
        tg_max[sg_id] = max_s;
        tg_sum[sg_id] = sum_e;
    }
    tg_acc0[sg_id][lid] = acc0;
    tg_acc1[sg_id][lid] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float gmax = tg_max[0];
        for (uint s = 1; s < 8; ++s) gmax = max(gmax, tg_max[s]);
        float gsum = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint s = 0; s < 8; ++s) {
            if (tg_sum[s] > 0.0f) {
                float w = exp(tg_max[s] - gmax);
                gsum += tg_sum[s] * w;
                o0 = fma(tg_acc0[s][lid], w, o0);
                o1 = fma(tg_acc1[s][lid], w, o1);
            }
        }
        float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        device half* op = out_h + (uint64_t(m) * 16 + h) * 256 + lid * 8;
        *(device half4*)(op)     = half4(o0 * inv);
        *(device half4*)(op + 4) = half4(o1 * inv);
    }
}

// 6b. Lightning Indexer Score Kernel (only dispatched when pos_base + M > 2048!)
//     Computes score[m, t] = sum_{h=0..3}(relu(dot(q_idx[m,h], k_idx[t])) * w_idx[m,h])
//     Grid: (ceil(kv_len / 64), M, 1) x 64 threads (2 SGs x 32t; each thread computes 1 t? No: 1 SG per 1 t -> fast!)
//     Actually: 1 SG computes 1 position t (32 threads x 4 dims = 128 dims!). Grid: (kv_len, M) -> or (ceil(kv_len/4), M) x 128t!
kernel void nc_dsa_indexer_scores(
    device const half*  q_idx     [[buffer(0)]], // [M, 4, 128]
    device const float* w_idx     [[buffer(1)]], // [M, 4] (raw weights_proj output)
    device const half*  idx_cache [[buffer(2)]], // [max_seq, 128]
    device float*       scores    [[buffer(3)]], // [M, max_kv_len]
    constant uint&      pos_base  [[buffer(4)]],
    constant uint&      kv_stride [[buffer(5)]],
    constant uint&      M         [[buffer(6)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (ceil(kv_stride/4), M)
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint t = tg_id.x * 4 + sg_id;
    uint m = tg_id.y;
    if (m >= M || t >= kv_stride) return;
    uint kv_len = pos_base + m + 1;
    if (t >= kv_len) {
        if (lid == 0) scores[uint64_t(m) * kv_stride + t] = -1e30f;
        return;
    }

    constexpr float w_scale = 0.0441941738f; // (4 * 128)^-0.5 = 1 / sqrt(512)
    float4 kv = float4(*(device const half4*)(idx_cache + uint64_t(t) * 128 + lid * 4));
    float total = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        float4 qv = float4(*(device const half4*)(q_idx + (uint64_t(m) * 4 + h) * 128 + lid * 4));
        float d = simd_sum(dot(qv, kv));
        float w = w_idx[uint64_t(m) * 4 + h] * w_scale;
        total += max(d, 0.0f) * w;
    }
    if (lid == 0) {
        scores[uint64_t(m) * kv_stride + t] = total;
    }
}

// 6c. Sparse MQA Attention over selected topk=2048 indices [M, topk]
//     Grid: (16, M, 1) x 256 threads
kernel void nc_dsa_attn_sparse(
    device const half*  q_in      [[buffer(0)]], // [M, 16, 256]
    device const half*  k_cache   [[buffer(1)]], // [max_seq, 256]
    device const half*  v_cache   [[buffer(2)]], // [max_seq, 256]
    device const uint*  topk_idx  [[buffer(3)]], // [M, topk]
    device half*        out_h     [[buffer(4)]], // [M, 16, 256]
    constant uint&      topk      [[buffer(5)]],
    constant uint&      M         [[buffer(6)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (16, M)
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint h = tg_id.x, m = tg_id.y;
    if (m >= M) return;
    constexpr float scale = 0.0625f;

    device const half* qp = q_in + (uint64_t(m) * 16 + h) * 256;
    float4 q0 = float4(*(device const half4*)(qp + lid * 8));
    float4 q1 = float4(*(device const half4*)(qp + lid * 8 + 4));
    device const uint* idx_row = topk_idx + uint64_t(m) * topk;

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);

    for (uint j = sg_id; j < topk; j += 8) {
        uint t = idx_row[j];
        device const half* kp = k_cache + uint64_t(t) * 256 + lid * 8;
        float4 k0 = float4(*(device const half4*)(kp));
        float4 k1 = float4(*(device const half4*)(kp + 4));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

        float new_max = max(max_s, score);
        float exp_old = exp(max_s - new_max);
        float exp_cur = exp(score - new_max);
        max_s = new_max;
        sum_e = sum_e * exp_old + exp_cur;

        device const half* vp = v_cache + uint64_t(t) * 256 + lid * 8;
        float4 v0 = float4(*(device const half4*)(vp));
        float4 v1 = float4(*(device const half4*)(vp + 4));
        acc0 = fma(acc0, exp_old, v0 * exp_cur);
        acc1 = fma(acc1, exp_old, v1 * exp_cur);
    }

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float4 tg_acc0[8][32];
    threadgroup float4 tg_acc1[8][32];
    if (lid == 0) {
        tg_max[sg_id] = max_s;
        tg_sum[sg_id] = sum_e;
    }
    tg_acc0[sg_id][lid] = acc0;
    tg_acc1[sg_id][lid] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float gmax = tg_max[0];
        for (uint s = 1; s < 8; ++s) gmax = max(gmax, tg_max[s]);
        float gsum = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint s = 0; s < 8; ++s) {
            if (tg_sum[s] > 0.0f) {
                float w = exp(tg_max[s] - gmax);
                gsum += tg_sum[s] * w;
                o0 = fma(tg_acc0[s][lid], w, o0);
                o1 = fma(tg_acc1[s][lid], w, o1);
            }
        }
        float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        device half* op = out_h + (uint64_t(m) * 16 + h) * 256 + lid * 8;
        *(device half4*)(op)     = half4(o0 * inv);
        *(device half4*)(op + 4) = half4(o1 * inv);
    }
}

// ============================================================================
// 7. Latent MoE Router (512 experts -> top-10, normalized sigmoid * routed_scale)
//    Grid: M TGs x 32 threads (1 SG per token -> 16 experts/lane!)
// ============================================================================
kernel void nc_moe_router_topk10(
    device const float*  logits        [[buffer(0)]], // [M, 512]
    device const float*  router_biases [[buffer(1)]], // [512] f32
    device uint*         out_idx       [[buffer(2)]], // [M, 10]
    device float*        out_scores    [[buffer(3)]], // [M, 10]
    constant float&      routed_scale  [[buffer(4)]], // 3.16f
    constant uint&       norm_weights  [[buffer(5)]], // 1
    constant uint&       bias_on_logit [[buffer(6)]], // 0
    uint m                             [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_simdgroup]])
{
    device const float* lr = logits + uint64_t(m) * 512;
    threadgroup float s_sel[512];
    threadgroup float s_prob[512];

    for (uint i = lid; i < 512; i += 32) {
        float lf = lr[i];
        float p  = fast_sigmoid(lf);
        s_prob[i] = p;
        s_sel[i]  = (bias_on_logit ? lf : p) + router_biases[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 10-pass exact SIMD argmax (super fast: 10 * 16 = 160 compares in smem!)
    threadgroup uint  top_i[10];
    threadgroup float top_p[10];
    float sum_p = 0.0f;

    for (uint k = 0; k < 10; ++k) {
        float best_v = -1e30f;
        uint  best_e = 0;
        for (uint i = lid; i < 512; i += 32) {
            float v = s_sel[i];
            if (v > best_v) { best_v = v; best_e = i; }
        }
        // SIMD reduction for max value + lowest index tie-break
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oe = simd_shuffle_down(best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lid == 0) {
            top_i[k] = best_e;
            float p = s_prob[best_e];
            top_p[k] = p;
            sum_p += p;
            s_sel[best_e] = -1e30f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    sum_p = simd_broadcast_first(sum_p);
    if (lid < 10) {
        out_idx[uint64_t(m) * 10 + lid] = top_i[lid];
        float sc = top_p[lid];
        if (norm_weights) sc = sc / (sum_p + 1e-20f);
        out_scores[uint64_t(m) * 10 + lid] = sc * routed_scale;
    }
}

// ============================================================================
// 8. Native OCP MXFP4 Switch-MLP Kernels (E=512, topk=10, latent=768, hidden=4096)
// ============================================================================
// 8a. MXFP4 w1 + clamped_squared_relu:
//     latent [M, 768] half -> mid [M, 10, 4096] half
//     w1: W [512, 4096, 96] uint32, S [512, 4096, 24] uchar
//     ZERO-LOOP on K=768 (24 MXFP4 groups -> lanes 0..23 do 1 group each in 1 pass!)
//     Grid: (4096 / 2, 10, M) x 64 threads (2 SGs/TG = 2 rows/TG)
kernel void nc_moe_mxfp4_w1_act(
    device const half*   latent     [[buffer(0)]], // [M, 768]
    device const uint*   W          [[buffer(1)]], // [512, 4096, 96]
    device const uchar*  S          [[buffer(2)]], // [512, 4096, 24]
    device const uint*   exp_idx    [[buffer(3)]], // [M, 10]
    device half*         mid_out    [[buffer(4)]], // [M, 10, 4096]
    constant uint&       N          [[buffer(5)]], // 4096
    constant uint&       K          [[buffer(6)]], // 768
    constant float&      clamp_l    [[buffer(7)]], // 16.0f
    uint3 tg_id                     [[threadgroup_position_in_grid]], // (N/2, 10, M)
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint row = tg_id.x * 2 + sg_id;
    uint k_slot = tg_id.y;
    uint m = tg_id.z;
    if (row >= N) return;

    uint eid = exp_idx[uint64_t(m) * 10 + k_slot];
    uint ng = K >> 5; // 24 for K=768
    uint ku = K >> 3; // 96 for K=768

    uint64_t w_row = (uint64_t(eid) * N + row) * ku;
    uint64_t s_row = (uint64_t(eid) * N + row) * ng;

    float acc = 0.0f;
    for (uint g = lid; g < ng; g += 32) {
        uint4 p = *(device const uint4*)(W + w_row + g * 4);
        device const half4* xp = (device const half4*)(latent + uint64_t(m) * K + g * 32);
        acc = fma(dot_mxfp4_32(p, xp), ue8m0_to_f32(S[s_row + g]), acc);
    }
    acc = simd_sum(acc);
    if (lid == 0) {
        mid_out[(uint64_t(m) * 10 + k_slot) * N + row] = half(clamped_sq_relu(acc, clamp_l));
    }
}

// 8b. MXFP4 w2 + weighted sum over all 10 active experts -> routed_lat [M, 768] float
//     w2: W [512, 768, 512] uint32, S [512, 768, 128] uchar
//     Grid: (768 / 2, M, 1) x 64 threads (2 SGs/TG = 2 rows/TG; ZERO atomics!)
kernel void nc_moe_mxfp4_w2_reduce(
    device const half*   mid_in     [[buffer(0)]], // [M, 10, 4096]
    device const uint*   W          [[buffer(1)]], // [512, 768, 512]
    device const uchar*  S          [[buffer(2)]], // [512, 768, 128]
    device const uint*   exp_idx    [[buffer(3)]], // [M, 10]
    device const float*  exp_scores [[buffer(4)]], // [M, 10]
    device float*        out_lat    [[buffer(5)]], // [M, 768]
    constant uint&       N          [[buffer(6)]], // 768
    constant uint&       K          [[buffer(7)]], // 4096
    uint2 tg_id                     [[threadgroup_position_in_grid]], // (N/2, M)
    uint sg_id                      [[simdgroup_index_in_threadgroup]], // 0..1
    uint lid                        [[thread_index_in_simdgroup]])      // 0..31
{
    uint row = tg_id.x * 2 + sg_id;
    uint m = tg_id.y;
    if (row >= N) return;

    uint ng = K >> 5; // 128 for K=4096
    uint ku = K >> 3; // 512 for K=4096

    float total = 0.0f;
    for (uint k_slot = 0; k_slot < 10; ++k_slot) {
        uint eid = exp_idx[uint64_t(m) * 10 + k_slot];
        float sc = exp_scores[uint64_t(m) * 10 + k_slot];
        uint64_t w_row = (uint64_t(eid) * N + row) * ku;
        uint64_t s_row = (uint64_t(eid) * N + row) * ng;
        device const half* xp_base = mid_in + (uint64_t(m) * 10 + k_slot) * K;

        float acc = 0.0f;
        for (uint g = lid; g < ng; g += 32) {
            uint4 p = *(device const uint4*)(W + w_row + g * 4);
            device const half4* xp = (device const half4*)(xp_base + g * 32);
            acc = fma(dot_mxfp4_32(p, xp), ue8m0_to_f32(S[s_row + g]), acc);
        }
        total = fma(simd_sum(acc), sc, total);
    }
    if (lid == 0) {
        out_lat[uint64_t(m) * N + row] = total;
    }
}

// ============================================================================
// 9. MTP Helpers: Concat(RMSNorm(embed, norm_e), RMSNorm(h, norm_h)) -> half [M, 6144]
//    and single-stream residual add: dst[M, D] += src[M, D]
// ============================================================================
// Grid: (2, M) x 256 threads (tg_id.x == 0 -> norm_e into [0..D-1], tg_id.x == 1 -> norm_h into [D..2D-1])
kernel void nc_mtp_concat_norm(
    device const float*   emb_f   [[buffer(0)]], // [M, D]
    device const float*   hid_f   [[buffer(1)]], // [M, D]
    device const ushort*  norm_e  [[buffer(2)]], // [D] bf16
    device const ushort*  norm_h  [[buffer(3)]], // [D] bf16
    device half*          out_h   [[buffer(4)]], // [M, 2*D] half
    constant uint&        D       [[buffer(5)]],
    constant float&       eps     [[buffer(6)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (2, M)
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint half_idx = tg_id.x; // 0: embed, 1: hidden
    uint m = tg_id.y;
    device const float*  in_p = (half_idx == 0) ? (emb_f + uint64_t(m) * D) : (hid_f + uint64_t(m) * D);
    device const ushort* nw_p = (half_idx == 0) ? norm_e : norm_h;

    uint n4 = D >> 2;
    float ss = 0.0f;
    float4 vals[4];
    uint k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        float4 v = *(device const float4*)(in_p + (i << 2));
        vals[k] = v;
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

    uint64_t dst_base = uint64_t(m) * (2 * D) + uint64_t(half_idx) * D;
    k = 0;
    for (uint i = tid; i < n4; i += 256, ++k) {
        uint off = i << 2;
        ushort4 nw = *(device const ushort4*)(nw_p + off);
        float4 nv = vals[k] * inv_rms * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y),
                                               bf16_to_f32(nw.z), bf16_to_f32(nw.w));
        *(device half4*)(out_h + dst_base + off) = half4(nv);
    }
}

kernel void nc_vec_add(
    device float*        dst [[buffer(0)]],
    device const float*  src [[buffer(1)]],
    constant uint&       N   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    uint off = gid << 2;
    if (off >= N) return;
    *(device float4*)(dst + off) += *(device const float4*)(src + off);
}

// ============================================================================
// 10. Fast GPU Argmax over FP32 Logits [M, V] (V = 262144 -> 256 chunks x 1024)
//     Stage 1: Grid (256, M) x 256 threads -> partial max/idx [M, 256]
//     Stage 2: Grid (1, M) x 256 threads -> final argmax [M]
// ============================================================================
kernel void nc_argmax_stage1(
    device const float*  logits   [[buffer(0)]], // [M, V]
    device float*        part_v   [[buffer(1)]], // [M, 256]
    device int*          part_i   [[buffer(2)]], // [M, 256]
    constant uint&       V        [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]], // (256, M)
    uint tid                      [[thread_index_in_threadgroup]], // 0..255
    uint sg_id                    [[simdgroup_index_in_threadgroup]], // 0..7
    uint lid                      [[thread_index_in_simdgroup]])      // 0..31
{
    uint chunk = tg_id.x, m = tg_id.y;
    uint start = chunk * 1024;
    uint end   = min(start + 1024, V);
    device const float* row = logits + uint64_t(m) * V;

    float best_v = -1e30f;
    int   best_i = 0;
    for (uint idx = start + tid; idx < end; idx += 256) {
        float v = row[idx];
        if (v > best_v) { best_v = v; best_i = int(idx); }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lid == 0) { sv[sg_id] = best_v; si[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lid < 8) ? sv[lid] : -1e30f;
        int   i = (lid < 8) ? si[lid] : 0;
        for (uint off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int   oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lid == 0) {
            part_v[uint64_t(m) * 256 + chunk] = v;
            part_i[uint64_t(m) * 256 + chunk] = i;
        }
    }
}

kernel void nc_argmax_stage2(
    device const float*  part_v   [[buffer(0)]], // [M, 256]
    device const int*    part_i   [[buffer(1)]], // [M, 256]
    device int*          out_tok  [[buffer(2)]], // [M]
    uint m                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    float best_v = part_v[uint64_t(m) * 256 + tid];
    int   best_i = part_i[uint64_t(m) * 256 + tid];
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lid == 0) { sv[sg_id] = best_v; si[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lid < 8) ? sv[lid] : -1e30f;
        int   i = (lid < 8) ? si[lid] : 0;
        for (uint off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int   oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lid == 0) out_tok[m] = i;
    }
}
