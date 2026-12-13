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

// ============================================================================
// 1. Embedding lookup + tile into 4-stream HC state [4 * 2560]
// ============================================================================
kernel void embed_tile_hc_q4(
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
    uint word_idx = tid >> 3;
    uint nib = tid & 7;
    uint packed = W[uint64_t(tok_id) * (D >> 3) + word_idx];
    float sc = bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g]);
    float bi = bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    float val = float((packed >> (4 * nib)) & 0xFu) * sc + bi;
    for (uint s = 0; s < hc_cnt; ++s) hc_out[s * D + tid] = val;
}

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
// 1b. MTP Helpers: single-stream RMSNorm, stream-copy/add
// ============================================================================
kernel void rms_norm_single(
    device const float*  x       [[buffer(0)]],
    device const ushort* norm_w  [[buffer(1)]],
    device float*        out     [[buffer(2)]],
    constant uint&       D       [[buffer(3)]],
    constant float&      eps     [[buffer(4)]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    float ss = 0.0f;
    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        float4 v = ((device const float4*)x)[v4];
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
    float inv = sg_buf[0];
    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        uint idx = v4 << 2;
        float4 v = *(device const float4*)(x + idx);
        ushort4 nw = *(device const ushort4*)(norm_w + idx);
        *(device float4*)(out + idx) = v * inv * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w));
    }
}

kernel void mtp_combine_add(
    device float*       mtp_hc   [[buffer(0)]], // [4 * 2560] already has fc_hidden(norm_h[s])
    device const float* emb_proj [[buffer(1)]], // [2560] fc_embedding(norm_e)
    constant uint&      D        [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]])
{
    if (tid >= D) return;
    float e = emb_proj[tid];
    for (uint s = 0; s < 4; ++s) mtp_hc[s * D + tid] += e;
}

// ============================================================================
// 2. Ultra-Fast Hyper-Connections
//    a) hc_norm_only: 4 TGs * 256 threads (pure 4-stream RMSNorm, writes FP32 normed[10240])
//    b) hc_mix_down_and_inj: 162 TGs * 256 threads (TGs 0..159 = 320 rows of mix_down,
//       TGs 160..161 = 4 rows of block_inject_weight in parallel -> ZERO extra launch!)
//    c) hc_mix_up_reduce: 320 TGs * 256 threads (8 lanes/stream, 4 streams/SG, 0% idle!)
// ============================================================================
kernel void hc_norm_only(
    device const float*  hc_in     [[buffer(0)]],
    device const ushort* norm_w    [[buffer(1)]],
    device float*        norm_out  [[buffer(2)]],
    constant uint&       D         [[buffer(3)]],
    constant float&      eps       [[buffer(4)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint stream_off = tg_id * D;
    float ss = 0.0f;
    for (uint v4 = tid; v4 < (D >> 2); v4 += 256) {
        float4 v = ((device const float4*)(hc_in + stream_off))[v4];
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
        uint idx = stream_off + (v4 << 2);
        float4 v = *(device const float4*)(hc_in + idx);
        ushort4 nw = *(device const ushort4*)(norm_w + idx);
        float4 nv = v * inv_rms * float4(bf16_to_f32(nw.x), bf16_to_f32(nw.y), bf16_to_f32(nw.z), bf16_to_f32(nw.w));
        *(device float4*)(norm_out + idx) = nv;
    }
}

kernel void hc_mix_down_and_inj_q8(
    device const float*  x        [[buffer(0)]], // [10240]
    device const uint*   W        [[buffer(1)]], // [320, 2560]
    device const ushort* S        [[buffer(2)]], // [320, 160]
    device const ushort* B        [[buffer(3)]], // [320, 160]
    device const ushort* inj_w    [[buffer(4)]], // [4, 10240] BF16
    device float*        out      [[buffer(5)]], // [320]
    device float*        out_inj  [[buffer(6)]], // [4]
    uint tg_id                    [[threadgroup_position_in_grid]], // 0..159 (mix_down) or 160..161 (inject)
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    threadgroup float s0[8], s1[8];
    if (tg_id >= 160) {
        uint r0 = (tg_id - 160) * 2;
        uint r1 = r0 + 1;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint v4 = tid; v4 < 2560; v4 += 256) {
            uint idx = v4 << 2;
            float4 xv = *(device const float4*)(x + idx);
            ushort4 w0 = *(device const ushort4*)(inj_w + r0 * 10240 + idx);
            ushort4 w1 = *(device const ushort4*)(inj_w + r1 * 10240 + idx);
            a0 += dot(xv, float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w)));
            a1 += dot(xv, float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w)));
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float t0 = simd_sum((lid < 8) ? s0[lid] : 0.0f);
            float t1 = simd_sum((lid < 8) ? s1[lid] : 0.0f);
            if (lid == 0) {
                out_inj[r0] = 2.0f * fast_sigmoid(t0 * 0.25f);
                out_inj[r1] = 2.0f * fast_sigmoid(t1 * 0.25f);
            }
        }
        return;
    }

    uint row0 = tg_id * 2;
    uint row1 = row0 + 1;
    uint g_start = tid >> 3;
    uint w_sub = tid & 7;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_start; g < 160; g += 32) {
        uint k_base = g * 64 + w_sub * 8;
        float4 x0 = *(device const float4*)(x + k_base);
        float4 x1 = *(device const float4*)(x + k_base + 4);
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        uint w_col = g * 16 + w_sub * 2;

        uint2 p0 = *(device const uint2*)(W + uint64_t(row0) * 2560 + w_col);
        float4 q00 = float4(p0.x & 0xFFu, (p0.x >> 8) & 0xFFu, (p0.x >> 16) & 0xFFu, (p0.x >> 24) & 0xFFu);
        float4 q01 = float4(p0.y & 0xFFu, (p0.y >> 8) & 0xFFu, (p0.y >> 16) & 0xFFu, (p0.y >> 24) & 0xFFu);
        a0 += bf16_to_f32(S[row0 * 160 + g]) * (dot(x0, q00) + dot(x1, q01)) + bf16_to_f32(B[row0 * 160 + g]) * sx;

        uint2 p1 = *(device const uint2*)(W + uint64_t(row1) * 2560 + w_col);
        float4 q10 = float4(p1.x & 0xFFu, (p1.x >> 8) & 0xFFu, (p1.x >> 16) & 0xFFu, (p1.x >> 24) & 0xFFu);
        float4 q11 = float4(p1.y & 0xFFu, (p1.y >> 8) & 0xFFu, (p1.y >> 16) & 0xFFu, (p1.y >> 24) & 0xFFu);
        a1 += bf16_to_f32(S[row1 * 160 + g]) * (dot(x0, q10) + dot(x1, q11)) + bf16_to_f32(B[row1 * 160 + g]) * sx;
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t0 = simd_sum((lid < 8) ? s0[lid] : 0.0f);
        float t1 = simd_sum((lid < 8) ? s1[lid] : 0.0f);
        if (lid == 0) {
            out[row0] = fast_silu(t0 * 0.25f);
            out[row1] = fast_silu(t1 * 0.25f);
        }
    }
}

kernel void hc_mix_down_and_inj_q4(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device const ushort* inj_w    [[buffer(4)]],
    device float*        out      [[buffer(5)]],
    device float*        out_inj  [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    threadgroup float s0[8], s1[8];
    if (tg_id >= 160) {
        uint r0 = (tg_id - 160) * 2;
        uint r1 = r0 + 1;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint v4 = tid; v4 < 2560; v4 += 256) {
            uint idx = v4 << 2;
            float4 xv = *(device const float4*)(x + idx);
            ushort4 w0 = *(device const ushort4*)(inj_w + r0 * 10240 + idx);
            ushort4 w1 = *(device const ushort4*)(inj_w + r1 * 10240 + idx);
            a0 += dot(xv, float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w)));
            a1 += dot(xv, float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w)));
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float t0 = simd_sum((lid < 8) ? s0[lid] : 0.0f);
            float t1 = simd_sum((lid < 8) ? s1[lid] : 0.0f);
            if (lid == 0) {
                out_inj[r0] = 2.0f * fast_sigmoid(t0 * 0.25f);
                out_inj[r1] = 2.0f * fast_sigmoid(t1 * 0.25f);
            }
        }
        return;
    }

    uint row0 = tg_id * 2;
    uint row1 = row0 + 1;
    uint g_start = tid >> 3;
    uint w_sub = tid & 7;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_start; g < 160; g += 32) {
        uint k_base = g * 64 + w_sub * 8;
        float4 x0 = *(device const float4*)(x + k_base);
        float4 x1 = *(device const float4*)(x + k_base + 4);
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        uint w_col = g * 8 + w_sub;

        uint p0 = W[uint64_t(row0) * 1280 + w_col];
        float4 q00 = float4(p0 & 0xFu, (p0 >> 4) & 0xFu, (p0 >> 8) & 0xFu, (p0 >> 12) & 0xFu);
        float4 q01 = float4((p0 >> 16) & 0xFu, (p0 >> 20) & 0xFu, (p0 >> 24) & 0xFu, (p0 >> 28) & 0xFu);
        a0 += bf16_to_f32(S[row0 * 160 + g]) * (dot(x0, q00) + dot(x1, q01)) + bf16_to_f32(B[row0 * 160 + g]) * sx;

        uint p1 = W[uint64_t(row1) * 1280 + w_col];
        float4 q10 = float4(p1 & 0xFu, (p1 >> 4) & 0xFu, (p1 >> 8) & 0xFu, (p1 >> 12) & 0xFu);
        float4 q11 = float4((p1 >> 16) & 0xFu, (p1 >> 20) & 0xFu, (p1 >> 24) & 0xFu, (p1 >> 28) & 0xFu);
        a1 += bf16_to_f32(S[row1 * 160 + g]) * (dot(x0, q10) + dot(x1, q11)) + bf16_to_f32(B[row1 * 160 + g]) * sx;
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t0 = simd_sum((lid < 8) ? s0[lid] : 0.0f);
        float t1 = simd_sum((lid < 8) ? s1[lid] : 0.0f);
        if (lid == 0) {
            out[row0] = fast_silu(t0 * 0.25f);
            out[row1] = fast_silu(t1 * 0.25f);
        }
    }
}

kernel void hc_mix_up_reduce_q8(
    device const float*  x       [[buffer(0)]],
    device const uint*   W       [[buffer(1)]],
    device const ushort* S       [[buffer(2)]],
    device const ushort* B       [[buffer(3)]],
    device const float*  normed  [[buffer(4)]],
    device float*        out     [[buffer(5)]],
    constant uint&       D       [[buffer(6)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    threadgroup half sx_mem[320];
    if (tid < 80) {
        ((threadgroup half4*)sx_mem)[tid] = half4(((device const float4*)x)[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id * 8 + sg_id;
    if (d >= D) return;
    uint stream_s = lid >> 3;
    uint lane = lid & 7;
    uint row = stream_s * D + d;

    float acc = 0.0f;
    for (uint g = 0; g < 5; ++g) {
        uint k_base = g * 64 + lane * 8;
        float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
        float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        uint2 p = *(device const uint2*)(W + uint64_t(row) * 80 + g * 16 + lane * 2);
        float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu);
        float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu);
        acc += bf16_to_f32(S[row * 5 + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[row * 5 + g]) * sx;
    }
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    float term = (lane == 0) ? (fast_sigmoid(acc) * normed[row]) : 0.0f;
    float sum4 = simd_sum(term);
    if (lid == 0) out[d] = sum4 * 0.25f;
}

kernel void hc_mix_up_reduce_q4(
    device const float*  x       [[buffer(0)]],
    device const uint*   W       [[buffer(1)]],
    device const ushort* S       [[buffer(2)]],
    device const ushort* B       [[buffer(3)]],
    device const float*  normed  [[buffer(4)]],
    device float*        out     [[buffer(5)]],
    constant uint&       D       [[buffer(6)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    threadgroup half sx_mem[320];
    if (tid < 80) {
        ((threadgroup half4*)sx_mem)[tid] = half4(((device const float4*)x)[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id * 8 + sg_id;
    if (d >= D) return;
    uint stream_s = lid >> 3;
    uint lane = lid & 7;
    uint row = stream_s * D + d;

    float acc = 0.0f;
    for (uint g = 0; g < 5; ++g) {
        uint k_base = g * 64 + lane * 8;
        float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
        float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        uint p = W[uint64_t(row) * 40 + g * 8 + lane];
        float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu);
        float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu);
        acc += bf16_to_f32(S[row * 5 + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[row * 5 + g]) * sx;
    }
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    float term = (lane == 0) ? (fast_sigmoid(acc) * normed[row]) : 0.0f;
    float sum4 = simd_sum(term);
    if (lid == 0) out[d] = sum4 * 0.25f;
}

// ============================================================================
// 3. High-Occupancy M1 Ultra Q8/Q4 GEMV (5 KB half sx_mem -> 2x occupancy!)
// ============================================================================
kernel void qgemv_q8_g64(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device const float*  inject_w [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       op_mode  [[buffer(8)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    threadgroup half sx_mem[2560]; // 5 KB!
    bool use_smem = (K <= 2560);
    if (use_smem) {
        uint k4 = K >> 2;
        for (uint i = tid; i < k4; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)x)[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint row0 = (tg_id * 8 + sg_id) * 4;
    if (row0 >= N) return;

    uint n_groups = K >> 6;
    uint w_stride = K >> 2;
    uint g_sub = lid >> 3;
    uint w_sub = lid & 7;

    uint r0 = row0, r1 = min(row0 + 1, N - 1), r2 = min(row0 + 2, N - 1), r3 = min(row0 + 3, N - 1);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = g_sub; g < n_groups; g += 4) {
        uint k_base = g * 64 + w_sub * 8;
        float4 x0 = use_smem ? float4(*(threadgroup const half4*)(sx_mem + k_base))     : *(device const float4*)(x + k_base);
        float4 x1 = use_smem ? float4(*(threadgroup const half4*)(sx_mem + k_base + 4)) : *(device const float4*)(x + k_base + 4);
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        uint w_col = g * 16 + w_sub * 2;

        #define STEP_Q8(ACC, ROW) { \
            uint64_t wo = uint64_t(ROW) * w_stride + w_col; \
            uint64_t so = uint64_t(ROW) * n_groups + g; \
            uint2 p = *(device const uint2*)(W + wo); \
            float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu); \
            float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu); \
            ACC += bf16_to_f32(S[so]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[so]) * sx; \
        }
        STEP_Q8(acc0, r0); STEP_Q8(acc1, r1); STEP_Q8(acc2, r2); STEP_Q8(acc3, r3);
        #undef STEP_Q8
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);

    if (lid == 0) {
        float vals[4] = {acc0, acc1, acc2, acc3};
        if (op_mode == 0) {
            for (uint i = 0; i < 4 && (row0 + i) < N; ++i) out[row0 + i] = vals[i];
        } else if (op_mode == 2) {
            float4 iw = *(device const float4*)inject_w;
            for (uint i = 0; i < 4 && (row0 + i) < N; ++i) {
                uint r = row0 + i;
                float v = vals[i];
                out[0 * N + r] += v * iw.x;
                out[1 * N + r] += v * iw.y;
                out[2 * N + r] += v * iw.z;
                out[3 * N + r] += v * iw.w;
            }
        }
    }
}

kernel void qgemv_q4_g64(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device const float*  inject_w [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       op_mode  [[buffer(8)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    threadgroup half sx_mem[2560];
    bool use_smem = (K <= 2560);
    if (use_smem) {
        uint k4 = K >> 2;
        for (uint i = tid; i < k4; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)x)[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint row0 = (tg_id * 8 + sg_id) * 4;
    if (row0 >= N) return;

    uint n_groups = K >> 6;
    uint w_stride = K >> 3;
    uint g_sub = lid >> 3;
    uint w_sub = lid & 7;

    uint r0 = row0, r1 = min(row0 + 1, N - 1), r2 = min(row0 + 2, N - 1), r3 = min(row0 + 3, N - 1);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = g_sub; g < n_groups; g += 4) {
        uint k_base = g * 64 + w_sub * 8;
        float4 x0 = use_smem ? float4(*(threadgroup const half4*)(sx_mem + k_base))     : *(device const float4*)(x + k_base);
        float4 x1 = use_smem ? float4(*(threadgroup const half4*)(sx_mem + k_base + 4)) : *(device const float4*)(x + k_base + 4);
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        uint w_col = g * 8 + w_sub;

        #define STEP_Q4(ACC, ROW) { \
            uint64_t wo = uint64_t(ROW) * w_stride + w_col; \
            uint64_t so = uint64_t(ROW) * n_groups + g; \
            uint p = W[wo]; \
            float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu); \
            float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu); \
            ACC += bf16_to_f32(S[so]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[so]) * sx; \
        }
        STEP_Q4(acc0, r0); STEP_Q4(acc1, r1); STEP_Q4(acc2, r2); STEP_Q4(acc3, r3);
        #undef STEP_Q4
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);

    if (lid == 0) {
        float vals[4] = {acc0, acc1, acc2, acc3};
        if (op_mode == 0) {
            for (uint i = 0; i < 4 && (row0 + i) < N; ++i) out[row0 + i] = vals[i];
        } else if (op_mode == 2) {
            float4 iw = *(device const float4*)inject_w;
            for (uint i = 0; i < 4 && (row0 + i) < N; ++i) {
                uint r = row0 + i;
                float v = vals[i];
                out[0 * N + r] += v * iw.x;
                out[1 * N + r] += v * iw.y;
                out[2 * N + r] += v * iw.z;
                out[3 * N + r] += v * iw.w;
            }
        }
    }
}

struct Multi4Params {
    uint n0, n1, n2, n3;
    uint tg1, tg2, tg3;
    uint bits;
};

kernel void qgemv_multi4_2560(
    device const float*  x   [[buffer(0)]],
    device const uint*   W0  [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* O0 [[buffer(4)]],
    device const uint*   W1  [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* O1 [[buffer(8)]],
    device const uint*   W2  [[buffer(9)]], device const ushort* S2 [[buffer(10)]],device const ushort* B2 [[buffer(11)]],device float* O2 [[buffer(12)]],
    device const uint*   W3  [[buffer(13)]],device const ushort* S3 [[buffer(14)]],device const ushort* B3 [[buffer(15)]],device float* O3 [[buffer(16)]],
    constant Multi4Params& P [[buffer(17)]],
    uint tg_id               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lid                 [[thread_index_in_simdgroup]])
{
    threadgroup half sx_mem[2560]; // 5 KB -> 2x occupancy!
    for (uint i = tid; i < 640; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)x)[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint*   W;
    device const ushort* S;
    device const ushort* B;
    device float*        O;
    uint N, local_tg;
    if (tg_id < P.tg1)      { W = W0; S = S0; B = B0; O = O0; N = P.n0; local_tg = tg_id; }
    else if (tg_id < P.tg2) { W = W1; S = S1; B = B1; O = O1; N = P.n1; local_tg = tg_id - P.tg1; }
    else if (tg_id < P.tg3) { W = W2; S = S2; B = B2; O = O2; N = P.n2; local_tg = tg_id - P.tg2; }
    else                    { W = W3; S = S3; B = B3; O = O3; N = P.n3; local_tg = tg_id - P.tg3; }

    uint row0 = (local_tg * 8 + sg_id) * 4;
    if (row0 >= N) return;
    uint r0 = row0, r1 = min(row0 + 1, N - 1), r2 = min(row0 + 2, N - 1), r3 = min(row0 + 3, N - 1);

    uint g_sub = lid >> 3;
    uint w_sub = lid & 7;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (P.bits == 8) {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint w_col = g * 16 + w_sub * 2;
            #define M4_Q8(ACC, ROW) { \
                uint2 p = *(device const uint2*)(W + uint64_t(ROW) * 640 + w_col); \
                float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu); \
                float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu); \
                ACC += bf16_to_f32(S[uint64_t(ROW) * 40 + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[uint64_t(ROW) * 40 + g]) * sx; \
            }
            M4_Q8(a0, r0); M4_Q8(a1, r1); M4_Q8(a2, r2); M4_Q8(a3, r3);
            #undef M4_Q8
        }
    } else {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint w_col = g * 8 + w_sub;
            #define M4_Q4(ACC, ROW) { \
                uint p = W[uint64_t(ROW) * 320 + w_col]; \
                float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu); \
                float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu); \
                ACC += bf16_to_f32(S[uint64_t(ROW) * 40 + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[uint64_t(ROW) * 40 + g]) * sx; \
            }
            M4_Q4(a0, r0); M4_Q4(a1, r1); M4_Q4(a2, r2); M4_Q4(a3, r3);
            #undef M4_Q4
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lid == 0) {
        float vals[4] = {a0, a1, a2, a3};
        for (uint i = 0; i < 4 && (row0 + i) < N; ++i) O[row0 + i] = vals[i];
    }
}

// Fast 64-TG MoE Router GEMV [512, 2560] + shared_expert_gate in TG 64!
kernel void moe_router_gemv(
    device const float*  x         [[buffer(0)]],
    device const uint*   W         [[buffer(1)]],
    device const ushort* S         [[buffer(2)]],
    device const ushort* B         [[buffer(3)]],
    device const ushort* sh_gate_w [[buffer(4)]],
    device float*        out       [[buffer(5)]],
    device float*        shared_w  [[buffer(6)]],
    constant uint&       bits      [[buffer(7)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // 0..63 = router, 64 = shared gate!
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    if (tg_id == 64) {
        float sdot = 0.0f;
        for (uint v4 = tid; v4 < 640; v4 += 256) {
            uint idx = v4 << 2;
            float4 xv = *(device const float4*)(x + idx);
            ushort4 wv = *(device const ushort4*)(sh_gate_w + idx);
            sdot += dot(xv, float4(bf16_to_f32(wv.x), bf16_to_f32(wv.y), bf16_to_f32(wv.z), bf16_to_f32(wv.w)));
        }
        sdot = simd_sum(sdot);
        threadgroup float sg_buf[8];
        if (lid == 0) sg_buf[sg_id] = sdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = simd_sum((lid < 8) ? sg_buf[lid] : 0.0f);
            if (lid == 0) shared_w[0] = fast_sigmoid(tot);
        }
        return;
    }

    threadgroup half sx_mem[2560];
    for (uint i = tid; i < 640; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)x)[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg_id * 8 + sg_id;
    uint g_sub = lid >> 3;
    uint w_sub = lid & 7;
    float acc = 0.0f;

    if (bits == 8) {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint2 p = *(device const uint2*)(W + uint64_t(row) * 640 + g * 16 + w_sub * 2);
            float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu);
            float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu);
            acc += bf16_to_f32(S[row * 40 + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[row * 40 + g]) * sx;
        }
    } else {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint p = W[uint64_t(row) * 320 + g * 8 + w_sub];
            float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu);
            float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu);
            acc += bf16_to_f32(S[row * 40 + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[row * 40 + g]) * sx;
        }
    }
    acc = simd_sum(acc);
    if (lid == 0) out[row] = acc;
}

// ============================================================================
// 4. PLE (Engram) Fused Gate + Norm + Dilated Causal Conv1d + SiLU + HC Add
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
// 5. Gated DeltaNet: Depthwise Conv1d + 48-Core Fused Recurrent Step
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
    uint hk = hv / 3;
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_y[128];
    threadgroup float sg_tmp[4];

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
    float g = sg_tmp[2];
    float beta = sg_tmp[3];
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
        st += k4 * delta;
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

    float norm_y = yv * sg_tmp[0] * bf16_to_f32(norm_w[tid]);
    y_out[hv * 128 + tid] = norm_y * fast_sigmoid(z_in[hv * 128 + tid]);
}

// ============================================================================
// 6. Full Attention + QSA Sparse Indexer + Flash-Decoding GQA SDPA
// ============================================================================
kernel void attn_prep_q_norm_rope(
    device const float*  q_raw   [[buffer(0)]],
    device const ushort* q_norm  [[buffer(1)]],
    device float*        q_out   [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant uint&       pos     [[buffer(4)]],
    constant float&      theta   [[buffer(5)]],
    constant float&      eps     [[buffer(6)]],
    uint h                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    float qv = q_raw[h * 512 + tid];
    gate_out[h * 256 + tid] = q_raw[h * 512 + 256 + tid];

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
        float ang = float(pos) / pow(theta, float(2 * tid) / 64.0f);
        out_v = s_q[tid] * cos(ang) - s_q[tid + 32] * sin(ang);
    } else if (tid < 64) {
        uint i = tid - 32;
        float ang = float(pos) / pow(theta, float(2 * i) / 64.0f);
        out_v = s_q[tid] * cos(ang) + s_q[i] * sin(ang);
    }
    q_out[h * 256 + tid] = out_v;
}

kernel void attn_prep_kv_cache(
    device const float*  k_raw   [[buffer(0)]],
    device const float*  v_raw   [[buffer(1)]],
    device const ushort* k_norm  [[buffer(2)]],
    device half*         k_cache [[buffer(3)]],
    device half*         v_cache [[buffer(4)]],
    constant uint&       pos     [[buffer(5)]],
    constant uint&       max_seq [[buffer(6)]],
    constant float&      theta   [[buffer(7)]],
    constant float&      eps     [[buffer(8)]],
    uint h                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    float kv = k_raw[h * 256 + tid];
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
        float ang = float(pos) / pow(theta, float(2 * tid) / 64.0f);
        out_k = s_k[tid] * cos(ang) - s_k[tid + 32] * sin(ang);
    } else if (tid < 64) {
        uint i = tid - 32;
        float ang = float(pos) / pow(theta, float(2 * i) / 64.0f);
        out_k = s_k[tid] * cos(ang) + s_k[i] * sin(ang);
    }
    uint64_t dst = (uint64_t(h) * max_seq + pos) * 256 + tid;
    k_cache[dst] = half(out_k);
    v_cache[dst] = half(v_raw[h * 256 + tid]);
}

kernel void qsa_indexer_update(
    device const float*  qk_raw      [[buffer(0)]],
    device const ushort* q_norm      [[buffer(1)]],
    device const ushort* k_norm      [[buffer(2)]],
    device float*        iq_out      [[buffer(3)]],
    device half*         raw_k_cache [[buffer(4)]],
    device half*         blk_k_cache [[buffer(5)]],
    constant uint&       pos         [[buffer(6)]],
    constant float&      theta       [[buffer(7)]],
    constant float&      eps         [[buffer(8)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    threadgroup float sg_buf[4];
    threadgroup float s_buf[128];

    if (tg_id < 4) {
        float qv = qk_raw[tg_id * 128 + tid];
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
            float ang = float(pos) / pow(theta, float(2 * tid) / 64.0f);
            ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
        } else if (tid < 64) {
            uint i = tid - 32;
            float ang = float(pos) / pow(theta, float(2 * i) / 64.0f);
            ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
        }
        iq_out[tg_id * 128 + tid] = ov;
    } else {
        float kv = qk_raw[4 * 128 + tid];
        raw_k_cache[uint64_t(pos) * 128 + tid] = half(kv);
        if ((pos & 3u) == 3u) {
            uint blk = pos >> 2;
            uint b0 = blk << 2;
            float m = 0.25f * (float(raw_k_cache[uint64_t(b0 + 0) * 128 + tid]) +
                               float(raw_k_cache[uint64_t(b0 + 1) * 128 + tid]) +
                               float(raw_k_cache[uint64_t(b0 + 2) * 128 + tid]) + kv);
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
            if (tid < 32) {
                float ang = float(b0) / pow(theta, float(2 * tid) / 64.0f);
                ov = s_buf[tid] * cos(ang) - s_buf[tid + 32] * sin(ang);
            } else if (tid < 64) {
                uint i = tid - 32;
                float ang = float(b0) / pow(theta, float(2 * i) / 64.0f);
                ov = s_buf[tid] * cos(ang) + s_buf[i] * sin(ang);
            }
            blk_k_cache[uint64_t(blk) * 128 + tid] = half(ov);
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
    device float*       out        [[buffer(5)]],
    constant uint&      seq_len    [[buffer(6)]],
    constant uint&      max_seq    [[buffer(7)]],
    constant uint&      use_sparse [[buffer(8)]],
    uint qh                        [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint kvh = qh / 12;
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
    out[qh * 256 + tid] = res * fast_sigmoid(gate_in[qh * 256 + tid]);
}

// ============================================================================
// 7. ZERO-BARRIER 1-SIMD-Group MoE Softmax + Top-10 (10x faster than barrier version!)
//    Grid: 1 TG of 32 threads — ALL 512 logits stay in registers (16/lane), ZERO barriers!
// ============================================================================
kernel void moe_topk10_fast(
    device const float* logits  [[buffer(0)]],
    device uint*        top_idx [[buffer(1)]],
    device float*       top_w   [[buffer(2)]],
    uint lid                    [[thread_index_in_simdgroup]]) // 0..31
{
    float p[16];
    float lmax = -3.4e38f;
    for (uint j = 0; j < 16; ++j) {
        p[j] = logits[lid * 16 + j];
        lmax = max(lmax, p[j]);
    }
    float gm = simd_max(lmax);

    float esum = 0.0f;
    for (uint j = 0; j < 16; ++j) {
        p[j] = exp(p[j] - gm);
        esum += p[j];
    }
    float inv_sum = 1.0f / simd_sum(esum);
    for (uint j = 0; j < 16; ++j) p[j] *= inv_sum;

    float chosen_w[10];
    uint  chosen_i[10];
    float w_tot = 0.0f;

    for (uint k = 0; k < 10; ++k) {
        float bv = -1.0f;
        uint  bi = 0;
        for (uint j = 0; j < 16; ++j) {
            if (p[j] > bv) { bv = p[j]; bi = lid * 16 + j; }
        }
        // SIMD-group argmax across 32 lanes (ZERO barriers!)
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
        if ((gbi >> 4) == lid) {
            p[gbi & 15u] = -1.0f;
        }
    }
    if (lid < 10) {
        top_idx[lid] = chosen_i[lid];
        top_w[lid] = chosen_w[lid] / max(w_tot, 1e-12f);
    }
}

// FUSED 11-Expert Gate+Up+SwiGLU with 5 KB half sx_mem (2x occupancy!)
kernel void moe_all11_gate_up_swiglu(
    device const float*  x        [[buffer(0)]],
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
    constant uint&       sh_bits  [[buffer(15)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    threadgroup half sx_mem[2560]; // 5 KB!
    for (uint i = tid; i < 640; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)x)[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e_slot = tg_id.y;
    uint row0 = (tg_id.x * 8 + sg_id) * 2;
    if (row0 >= 640) return;

    uint g_sub = lid >> 3;
    uint w_sub = lid & 7;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

    if (e_slot < 10) {
        uint eid = top_idx[e_slot];
        uint64_t ew_base = uint64_t(eid) * (640 * 320);
        uint64_t es_base = uint64_t(eid) * (640 * 40);
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint w_col = g * 8 + w_sub;
            #define R_Q4(ACC, WB, SB, BB, R) { \
                uint p = WB[ew_base + uint64_t(R) * 320 + w_col]; \
                uint64_t so = es_base + uint64_t(R) * 40 + g; \
                float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu); \
                float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu); \
                ACC += bf16_to_f32(SB[so]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(BB[so]) * sx; \
            }
            R_Q4(g0, Wg, Sg, Bg, row0);     R_Q4(u0, Wu, Su, Bu, row0);
            R_Q4(g1, Wg, Sg, Bg, row0 + 1); R_Q4(u1, Wu, Su, Bu, row0 + 1);
            #undef R_Q4
        }
    } else if (sh_bits == 8) {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint w_col = g * 16 + w_sub * 2;
            #define S_Q8(ACC, WB, SB, BB, R) { \
                uint2 p = *(device const uint2*)(WB + uint64_t(R) * 640 + w_col); \
                uint64_t so = uint64_t(R) * 40 + g; \
                float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu); \
                float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu); \
                ACC += bf16_to_f32(SB[so]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(BB[so]) * sx; \
            }
            S_Q8(g0, Wsg, Ssg, Bsg, row0);     S_Q8(u0, Wsu, Ssu, Bsu, row0);
            S_Q8(g1, Wsg, Ssg, Bsg, row0 + 1); S_Q8(u1, Wsu, Ssu, Bsu, row0 + 1);
            #undef S_Q8
        }
    } else {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint w_col = g * 8 + w_sub;
            #define S_Q4(ACC, WB, SB, BB, R) { \
                uint p = WB[uint64_t(R) * 320 + w_col]; \
                uint64_t so = uint64_t(R) * 40 + g; \
                float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu); \
                float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu); \
                ACC += bf16_to_f32(SB[so]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(BB[so]) * sx; \
            }
            S_Q4(g0, Wsg, Ssg, Bsg, row0);     S_Q4(u0, Wsu, Ssu, Bsu, row0);
            S_Q4(g1, Wsg, Ssg, Bsg, row0 + 1); S_Q4(u1, Wsu, Ssu, Bsu, row0 + 1);
            #undef S_Q4
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lid == 0) {
        moe_act[e_slot * 640 + row0]     = half(fast_silu(g0) * u0);
        moe_act[e_slot * 640 + row0 + 1] = half(fast_silu(g1) * u1);
    }
}

// 160-TG Ultra-Fused MoE Down+HC (16 rows/TG * 160 = 2560, 128 threads/TG, ZERO wave tail!)
kernel void moe_down_reduce_hc_inject(
    device const half*   moe_act   [[buffer(0)]],
    device const uint*   top_idx   [[buffer(1)]],
    device const float*  top_w     [[buffer(2)]],
    device const float*  shared_w  [[buffer(3)]],
    device const uint*   Wd        [[buffer(4)]],
    device const ushort* Sd        [[buffer(5)]],
    device const ushort* Bd        [[buffer(6)]],
    device const uint*   Wsh       [[buffer(7)]],
    device const ushort* Ssh       [[buffer(8)]],
    device const ushort* Bsh       [[buffer(9)]],
    device const float*  inject_w  [[buffer(10)]],
    device float*        hc_state  [[buffer(11)]],
    constant uint&       sh_bits   [[buffer(12)]],
    uint tg_id                     [[threadgroup_position_in_grid]], // 0..159
    uint tid                       [[thread_position_in_threadgroup]], // 0..127
    uint sg_id                     [[simdgroup_index_in_threadgroup]], // 0..3
    uint lid                       [[thread_index_in_simdgroup]])
{
    threadgroup half s_act[11 * 640];
    for (uint i = tid; i < (11 * 640) / 4; i += 128) {
        ((threadgroup half4*)s_act)[i] = ((device const half4*)moe_act)[i];
    }
    threadgroup uint  s_eid[10];
    threadgroup float s_ew[11];
    if (tid < 10) { s_eid[tid] = top_idx[tid]; s_ew[tid] = top_w[tid]; }
    if (tid == 10) { s_ew[10] = shared_w[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_id = lid >> 3; // 0..3
    uint lane = lid & 7;    // 0..7
    uint row = tg_id * 16 + sg_id * 4 + sub_id;
    if (row >= 2560) return;

    float total = 0.0f;
    for (uint e = 0; e < 10; ++e) {
        uint eid = s_eid[e];
        float ew = s_ew[e];
        uint64_t ew_row = uint64_t(eid) * (2560 * 80) + uint64_t(row) * 80;
        uint64_t es_row = uint64_t(eid) * (2560 * 10) + uint64_t(row) * 10;
        threadgroup const half* ex = s_act + e * 640;

        float a = 0.0f;
        for (uint g = 0; g < 10; ++g) {
            uint k_base = g * 64 + lane * 8;
            float4 x0 = float4(*(threadgroup const half4*)(ex + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(ex + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint p = Wd[ew_row + g * 8 + lane];
            float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu);
            float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu);
            a += bf16_to_f32(Sd[es_row + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(Bd[es_row + g]) * sx;
        }
        total += ew * a;
    }

    float sw = s_ew[10];
    threadgroup const half* shx = s_act + 10 * 640;
    float sa = 0.0f;
    if (sh_bits == 8) {
        uint64_t w_row = uint64_t(row) * 160;
        uint64_t s_row = uint64_t(row) * 10;
        for (uint g = 0; g < 10; ++g) {
            uint k_base = g * 64 + lane * 8;
            float4 x0 = float4(*(threadgroup const half4*)(shx + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(shx + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint2 p = *(device const uint2*)(Wsh + w_row + g * 16 + lane * 2);
            float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu);
            float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu);
            sa += bf16_to_f32(Ssh[s_row + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(Bsh[s_row + g]) * sx;
        }
    } else {
        uint64_t w_row = uint64_t(row) * 80;
        uint64_t s_row = uint64_t(row) * 10;
        for (uint g = 0; g < 10; ++g) {
            uint k_base = g * 64 + lane * 8;
            float4 x0 = float4(*(threadgroup const half4*)(shx + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(shx + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint p = Wsh[w_row + g * 8 + lane];
            float4 q0 = float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu);
            float4 q1 = float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu);
            sa += bf16_to_f32(Ssh[s_row + g]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(Bsh[s_row + g]) * sx;
        }
    }
    total += sw * sa;

    total += simd_shuffle_down(total, 4);
    total += simd_shuffle_down(total, 2);
    total += simd_shuffle_down(total, 1);

    if (lane == 0) {
        float4 iw = *(device const float4*)inject_w;
        hc_state[0 * 2560 + row] += total * iw.x;
        hc_state[1 * 2560 + row] += total * iw.y;
        hc_state[2 * 2560 + row] += total * iw.z;
        hc_state[3 * 2560 + row] += total * iw.w;
    }
}

// ============================================================================
// 8. Fused LM-Head Q8 GEMV + Block Argmax (5 KB half sx_mem -> 650+ GB/s!)
// ============================================================================
kernel void lm_head_argmax_stage1_q8(
    device const float*  x          [[buffer(0)]],
    device const uint*   W          [[buffer(1)]],
    device const ushort* S          [[buffer(2)]],
    device const ushort* B          [[buffer(3)]],
    device float*        logits_out [[buffer(4)]],
    device float*        blk_val    [[buffer(5)]],
    device uint*         blk_idx    [[buffer(6)]],
    constant uint&       V          [[buffer(7)]],
    constant uint&       save_logits[[buffer(8)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    threadgroup half sx_mem[2560]; // 5 KB!
    for (uint i = tid; i < 640; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)x)[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tg_id * 8 + sg_id) * 4;
    uint g_sub = lid >> 3;
    uint w_sub = lid & 7;

    float best_v = -3.4e38f;
    uint  best_i = 0;

    if (row0 < V) {
        uint r0 = row0, r1 = min(row0 + 1, V - 1), r2 = min(row0 + 2, V - 1), r3 = min(row0 + 3, V - 1);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint g = g_sub; g < 40; g += 4) {
            uint k_base = g * 64 + w_sub * 8;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_base + 4));
            float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            uint w_col = g * 16 + w_sub * 2;
            #define LM_Q8(ACC, R) { \
                uint2 p = *(device const uint2*)(W + uint64_t(R) * 640 + w_col); \
                uint64_t so = uint64_t(R) * 40 + g; \
                float4 q0 = float4(p.x & 0xFFu, (p.x >> 8) & 0xFFu, (p.x >> 16) & 0xFFu, (p.x >> 24) & 0xFFu); \
                float4 q1 = float4(p.y & 0xFFu, (p.y >> 8) & 0xFFu, (p.y >> 16) & 0xFFu, (p.y >> 24) & 0xFFu); \
                ACC += bf16_to_f32(S[so]) * (dot(x0, q0) + dot(x1, q1)) + bf16_to_f32(B[so]) * sx; \
            }
            LM_Q8(a0, r0); LM_Q8(a1, r1); LM_Q8(a2, r2); LM_Q8(a3, r3);
            #undef LM_Q8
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

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lid == 0) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float bv = (lid < 8) ? sg_v[lid] : -3.4e38f;
        uint  bi = (lid < 8) ? sg_i[lid] : 0u;
        for (uint off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint  oi = simd_shuffle_down(bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lid == 0) { blk_val[tg_id] = bv; blk_idx[tg_id] = bi; }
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
