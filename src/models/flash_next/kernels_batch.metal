// ============================================================================
// HIGH-OCCUPANCY ZERO-SPILL BATCHED KERNELS + HARDWARE SIMDGROUP_MATRIX PREFILL!
// ============================================================================
#include <metal_simdgroup_matrix>

kernel void embed_from_buf_q4(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_buf [[buffer(3)]], // reads tok_buf[tok_slot] on GPU!
    device float*        out     [[buffer(4)]],
    constant uint&       tok_slot[[buffer(5)]],
    constant uint&       D       [[buffer(6)]],
    uint tid                     [[thread_position_in_grid]])
{
    if (tid >= D) return;
    uint tok_id = tok_buf[tok_slot];
    uint g = tid >> 6, word_idx = tid >> 3, nib = tid & 7;
    uint packed = W[uint64_t(tok_id) * (D >> 3) + word_idx];
    out[tid] = float((packed >> (4 * nib)) & 0xFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
             + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
}

kernel void embed_from_buf_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_buf [[buffer(3)]],
    device float*        out     [[buffer(4)]],
    constant uint&       tok_slot[[buffer(5)]],
    constant uint&       D       [[buffer(6)]],
    uint tid                     [[thread_position_in_grid]])
{
    if (tid >= D) return;
    uint tok_id = tok_buf[tok_slot];
    uint g = tid >> 6, word_idx = tid >> 2, byt = tid & 3;
    uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
    out[tid] = float((packed >> (8 * byt)) & 0xFFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
             + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
}

// Batched 1x embedding (for MTP KV fill): out[m, d]
kernel void embed_1x_batch_q4(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_ids [[buffer(3)]],
    device float*        out     [[buffer(4)]],
    constant uint&       D       [[buffer(5)]],
    constant uint&       M       [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    uint tok_id = tok_ids[m];
    uint g = d >> 6, word_idx = d >> 3, nib = d & 7;
    uint packed = W[uint64_t(tok_id) * (D >> 3) + word_idx];
    out[uint64_t(m) * D + d] = float((packed >> (4 * nib)) & 0xFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
                             + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
}

kernel void embed_1x_batch_q8(
    device const uint*   W       [[buffer(0)]],
    device const ushort* S       [[buffer(1)]],
    device const ushort* B       [[buffer(2)]],
    device const uint*   tok_ids [[buffer(3)]],
    device float*        out     [[buffer(4)]],
    constant uint&       D       [[buffer(5)]],
    constant uint&       M       [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    uint tok_id = tok_ids[m];
    uint g = d >> 6, word_idx = d >> 2, byt = d & 3;
    uint packed = W[uint64_t(tok_id) * (D >> 2) + word_idx];
    out[uint64_t(m) * D + d] = float((packed >> (8 * byt)) & 0xFFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
                             + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
}

// Batched RMSNorm: grid = (M, 1, 1), 256 threads/TG
kernel void rms_norm_batch(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant uint&       D   [[buffer(3)]],
    constant float&      eps [[buffer(4)]],
    uint m                   [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lid                 [[thread_index_in_simdgroup]])
{
    uint64_t off = uint64_t(m) * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256) { float v = x[off + i]; ss += v * v; }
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
    for (uint i = tid; i < D; i += 256) out[off + i] = x[off + i] * inv * bf16_to_f32(w[i]);
}

// Batched MTP combine: hc_dst[m, s, d] += emb_proj[m, d]
kernel void mtp_combine_add_batch(
    device float*       hc_dst   [[buffer(0)]],
    device const float* emb_proj [[buffer(1)]],
    constant uint&      D        [[buffer(2)]],
    constant uint&      M        [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= D || m >= M) return;
    float e = emb_proj[uint64_t(m) * D + d];
    uint64_t base = uint64_t(m) * (4 * D);
    for (uint s = 0; s < 4; ++s) hc_dst[base + s * D + d] += e;
}

kernel void embed_tile_hc_batch_q4(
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
    uint g = d >> 6, word_idx = d >> 3, nib = d & 7;
    uint packed = W[uint64_t(tok_id) * (D >> 3) + word_idx];
    float val = float((packed >> (4 * nib)) & 0xFu) * bf16_to_f32(S[uint64_t(tok_id) * (D >> 6) + g])
              + bf16_to_f32(B[uint64_t(tok_id) * (D >> 6) + g]);
    uint64_t base = uint64_t(m) * (4 * D);
    for (uint s = 0; s < 4; ++s) hc_out[base + s * D + d] = val;
}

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

// ============================================================================
// Batched HC Norm: grid = (4, M, 1), 256 threads/TG
// ============================================================================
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

// ============================================================================
// Batched HC mix_down [320, 10240] + block_inject [4, 10240] (BM = 4!)
// ============================================================================
kernel void hc_mix_down_and_inj_batch(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device const ushort* inj_w    [[buffer(4)]],
    device float*        out      [[buffer(5)]],
    device float*        out_inj  [[buffer(6)]],
    constant uint&       M        [[buffer(7)]],
    constant uint&       bits     [[buffer(8)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);

    device const float* xp0 = x + uint64_t(m0) * 10240;
    device const float* xp1 = x + uint64_t(m1) * 10240;
    device const float* xp2 = x + uint64_t(m2) * 10240;
    device const float* xp3 = x + uint64_t(m3) * 10240;

    threadgroup float4 s0[8], s1[8];

    if (tg_id.x >= 160) {
        uint r0 = (tg_id.x - 160) * 2, r1 = r0 + 1;
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint v4 = tid; v4 < 2560; v4 += 256) {
            uint idx = v4 << 2;
            ushort4 wv0 = *(device const ushort4*)(inj_w + r0 * 10240 + idx);
            ushort4 wv1 = *(device const ushort4*)(inj_w + r1 * 10240 + idx);
            float4 wf0 = float4(bf16_to_f32(wv0.x), bf16_to_f32(wv0.y), bf16_to_f32(wv0.z), bf16_to_f32(wv0.w));
            float4 wf1 = float4(bf16_to_f32(wv1.x), bf16_to_f32(wv1.y), bf16_to_f32(wv1.z), bf16_to_f32(wv1.w));
            float4 x0 = *(device const float4*)(xp0 + idx), x1 = *(device const float4*)(xp1 + idx);
            float4 x2 = *(device const float4*)(xp2 + idx), x3 = *(device const float4*)(xp3 + idx);
            a0 += float4(dot(x0, wf0), dot(x1, wf0), dot(x2, wf0), dot(x3, wf0));
            a1 += float4(dot(x0, wf1), dot(x1, wf1), dot(x2, wf1), dot(x3, wf1));
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float4 t0 = simd_sum((lid < 8) ? s0[lid] : float4(0.0f));
            float4 t1 = simd_sum((lid < 8) ? s1[lid] : float4(0.0f));
            if (lid == 0) {
                t0 = 2.0f / (1.0f + exp(-t0 * 0.25f));
                t1 = 2.0f / (1.0f + exp(-t1 * 0.25f));
                if (bm > 0) { out_inj[(m0 + 0) * 4 + r0] = t0.x; out_inj[(m0 + 0) * 4 + r1] = t1.x; }
                if (bm > 1) { out_inj[(m0 + 1) * 4 + r0] = t0.y; out_inj[(m0 + 1) * 4 + r1] = t1.y; }
                if (bm > 2) { out_inj[(m0 + 2) * 4 + r0] = t0.z; out_inj[(m0 + 2) * 4 + r1] = t1.z; }
                if (bm > 3) { out_inj[(m0 + 3) * 4 + r0] = t0.w; out_inj[(m0 + 3) * 4 + r1] = t1.w; }
            }
        }
        return;
    }

    uint row0 = tg_id.x * 2, row1 = row0 + 1;
    uint g_start = tid >> 3, w_sub = tid & 7;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    if (bits == 8) {
        for (uint g = g_start; g < 160; g += 32) {
            uint k_base = g * 64 + w_sub * 8, w_col = g * 16 + w_sub * 2;
            float4 x00 = *(device const float4*)(xp0 + k_base), x01 = *(device const float4*)(xp0 + k_base + 4);
            float4 x10 = *(device const float4*)(xp1 + k_base), x11 = *(device const float4*)(xp1 + k_base + 4);
            float4 x20 = *(device const float4*)(xp2 + k_base), x21 = *(device const float4*)(xp2 + k_base + 4);
            float4 x30 = *(device const float4*)(xp3 + k_base), x31 = *(device const float4*)(xp3 + k_base + 4);

            uint2 p0 = *(device const uint2*)(W + uint64_t(row0) * 2560 + w_col);
            float sc0 = bf16_to_f32(S[row0 * 160 + g]), bi0 = bf16_to_f32(B[row0 * 160 + g]);
            float4 w00 = fma(float4(as_type<uchar4>(p0.x)), sc0, bi0);
            float4 w01 = fma(float4(as_type<uchar4>(p0.y)), sc0, bi0);
            a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

            uint2 p1 = *(device const uint2*)(W + uint64_t(row1) * 2560 + w_col);
            float sc1 = bf16_to_f32(S[row1 * 160 + g]), bi1 = bf16_to_f32(B[row1 * 160 + g]);
            float4 w10 = fma(float4(as_type<uchar4>(p1.x)), sc1, bi1);
            float4 w11 = fma(float4(as_type<uchar4>(p1.y)), sc1, bi1);
            a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
        }
    } else {
        for (uint g = g_start; g < 160; g += 32) {
            uint k_base = g * 64 + w_sub * 8, w_col = g * 8 + w_sub;
            float4 x00 = *(device const float4*)(xp0 + k_base), x01 = *(device const float4*)(xp0 + k_base + 4);
            float4 x10 = *(device const float4*)(xp1 + k_base), x11 = *(device const float4*)(xp1 + k_base + 4);
            float4 x20 = *(device const float4*)(xp2 + k_base), x21 = *(device const float4*)(xp2 + k_base + 4);
            float4 x30 = *(device const float4*)(xp3 + k_base), x31 = *(device const float4*)(xp3 + k_base + 4);

            uint p0 = W[uint64_t(row0) * 1280 + w_col];
            float sc0 = bf16_to_f32(S[row0 * 160 + g]), bi0 = bf16_to_f32(B[row0 * 160 + g]);
            float4 w00 = fma(float4(p0 & 0xFu, (p0 >> 4) & 0xFu, (p0 >> 8) & 0xFu, (p0 >> 12) & 0xFu), sc0, bi0);
            float4 w01 = fma(float4((p0 >> 16) & 0xFu, (p0 >> 20) & 0xFu, (p0 >> 24) & 0xFu, (p0 >> 28) & 0xFu), sc0, bi0);
            a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

            uint p1 = W[uint64_t(row1) * 1280 + w_col];
            float sc1 = bf16_to_f32(S[row1 * 160 + g]), bi1 = bf16_to_f32(B[row1 * 160 + g]);
            float4 w10 = fma(float4(p1 & 0xFu, (p1 >> 4) & 0xFu, (p1 >> 8) & 0xFu, (p1 >> 12) & 0xFu), sc1, bi1);
            float4 w11 = fma(float4((p1 >> 16) & 0xFu, (p1 >> 20) & 0xFu, (p1 >> 24) & 0xFu, (p1 >> 28) & 0xFu), sc1, bi1);
            a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float4 t0 = simd_sum((lid < 8) ? s0[lid] : float4(0.0f)) * 0.25f;
        float4 t1 = simd_sum((lid < 8) ? s1[lid] : float4(0.0f)) * 0.25f;
        if (lid == 0) {
            t0 = t0 / (1.0f + exp(-t0));
            t1 = t1 / (1.0f + exp(-t1));
            if (bm > 0) { out[(m0 + 0) * 320 + row0] = t0.x; out[(m0 + 0) * 320 + row1] = t1.x; }
            if (bm > 1) { out[(m0 + 1) * 320 + row0] = t0.y; out[(m0 + 1) * 320 + row1] = t1.y; }
            if (bm > 2) { out[(m0 + 2) * 320 + row0] = t0.z; out[(m0 + 2) * 320 + row1] = t1.z; }
            if (bm > 3) { out[(m0 + 3) * 320 + row0] = t0.w; out[(m0 + 3) * 320 + row1] = t1.w; }
        }
    }
}

kernel void hc_mix_up_reduce_batch(
    device const float*  x       [[buffer(0)]],
    device const uint*   W       [[buffer(1)]],
    device const ushort* S       [[buffer(2)]],
    device const ushort* B       [[buffer(3)]],
    device const float*  normed  [[buffer(4)]],
    device float*        out     [[buffer(5)]],
    constant uint&       D       [[buffer(6)]],
    constant uint&       M       [[buffer(7)]],
    constant uint&       bits    [[buffer(8)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);

    threadgroup half sx_mem[4 * 320]; // only 2.56 KB -> max occupancy!
    if (tid < 80) {
        ((threadgroup half4*)sx_mem)[0 * 80 + tid] = half4(((device const float4*)(x + uint64_t(m0) * 320))[tid]);
        ((threadgroup half4*)sx_mem)[1 * 80 + tid] = half4(((device const float4*)(x + uint64_t(m1) * 320))[tid]);
        ((threadgroup half4*)sx_mem)[2 * 80 + tid] = half4(((device const float4*)(x + uint64_t(m2) * 320))[tid]);
        ((threadgroup half4*)sx_mem)[3 * 80 + tid] = half4(((device const float4*)(x + uint64_t(m3) * 320))[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8 + sg_id;
    if (d >= D) return;
    uint stream_s = lid >> 3, lane = lid & 7;
    uint row = stream_s * D + d;

    float4 acc = float4(0.0f);
    for (uint g = 0; g < 5; ++g) {
        uint k_base = g * 64 + lane * 8;
        float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 320 + k_base)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 320 + k_base + 4));
        float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 320 + k_base)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 320 + k_base + 4));
        float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 320 + k_base)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 320 + k_base + 4));
        float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 320 + k_base)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 320 + k_base + 4));
        float sc = bf16_to_f32(S[row * 5 + g]), bi = bf16_to_f32(B[row * 5 + g]);
        float4 w0, w1;
        if (bits == 8) {
            uint2 p = *(device const uint2*)(W + uint64_t(row) * 80 + g * 16 + lane * 2);
            w0 = fma(float4(as_type<uchar4>(p.x)), sc, bi);
            w1 = fma(float4(as_type<uchar4>(p.y)), sc, bi);
        } else {
            uint p = W[uint64_t(row) * 40 + g * 8 + lane];
            w0 = fma(float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu), sc, bi);
            w1 = fma(float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu), sc, bi);
        }
        acc += float4(dot(x00, w0)+dot(x01, w1), dot(x10, w0)+dot(x11, w1), dot(x20, w0)+dot(x21, w1), dot(x30, w0)+dot(x31, w1));
    }
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    float4 term = float4(0.0f);
    if (lane == 0) {
        float4 sig = 1.0f / (1.0f + exp(-acc));
        term = float4(sig.x * normed[uint64_t(m0) * (4 * D) + row],
                      sig.y * normed[uint64_t(m1) * (4 * D) + row],
                      sig.z * normed[uint64_t(m2) * (4 * D) + row],
                      sig.w * normed[uint64_t(m3) * (4 * D) + row]);
    }
    float4 sum4 = simd_sum(term) * 0.25f;
    if (lid == 0) {
        if (bm > 0) out[uint64_t(m0) * D + d] = sum4.x;
        if (bm > 1) out[uint64_t(m1) * D + d] = sum4.y;
        if (bm > 2) out[uint64_t(m2) * D + d] = sum4.z;
        if (bm > 3) out[uint64_t(m3) * D + d] = sum4.w;
    }
}

// ============================================================================
// 4 KB K-TILED SRAM Batched Q8/Q4 GEMM (BM = 4!) -> Max Occupancy + Zero L1 Thrash!
// Tile K in chunks of 512 (8 groups) -> 4 * 512 * 2B = ONLY 4 KB SRAM (8 TGs/core)!
// Grid: X = ceil(N / 16), Y = ceil(M / 4). 256 threads/TG!
// ============================================================================
kernel void qgemm_g64_batch(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device const float*  inject_w [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       M        [[buffer(8)]],
    constant uint&       bits     [[buffer(9)]],
    constant uint&       op_mode  [[buffer(10)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);

    uint row0 = (tg_id.x * 8 + sg_id) * 2;
    uint r0 = min(row0, N - 1), r1 = min(row0 + 1, N - 1);
    uint n_groups = K >> 6, g_sub = lid >> 3, w_sub = lid & 7;

    device const float* xp0 = x + uint64_t(m0) * K;
    device const float* xp1 = x + uint64_t(m1) * K;
    device const float* xp2 = x + uint64_t(m2) * K;
    device const float* xp3 = x + uint64_t(m3) * K;

    // 100% FP32 Bit-Exact + uint2/as_type<uchar4> + Zero inner barriers!
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    if (K > 2560) {
        if (row0 >= N) return;
        if (bits == 8) {
            uint w_stride = K >> 2;
            for (uint g = g_sub; g < n_groups; g += 4) {
                uint k_base = g * 64 + w_sub * 8, w_col = g * 16 + w_sub * 2;
                float4 x00 = *(device const float4*)(xp0 + k_base), x01 = *(device const float4*)(xp0 + k_base + 4);
                float4 x10 = *(device const float4*)(xp1 + k_base), x11 = *(device const float4*)(xp1 + k_base + 4);
                float4 x20 = *(device const float4*)(xp2 + k_base), x21 = *(device const float4*)(xp2 + k_base + 4);
                float4 x30 = *(device const float4*)(xp3 + k_base), x31 = *(device const float4*)(xp3 + k_base + 4);

                uint2 p0 = *(device const uint2*)(W + uint64_t(r0) * w_stride + w_col);
                float sc0 = bf16_to_f32(S[uint64_t(r0) * n_groups + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * n_groups + g]);
                float4 w00 = fma(float4(as_type<uchar4>(p0.x)), sc0, bi0);
                float4 w01 = fma(float4(as_type<uchar4>(p0.y)), sc0, bi0);
                a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

                uint2 p1 = *(device const uint2*)(W + uint64_t(r1) * w_stride + w_col);
                float sc1 = bf16_to_f32(S[uint64_t(r1) * n_groups + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * n_groups + g]);
                float4 w10 = fma(float4(as_type<uchar4>(p1.x)), sc1, bi1);
                float4 w11 = fma(float4(as_type<uchar4>(p1.y)), sc1, bi1);
                a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
            }
        } else {
            uint w_stride = K >> 3;
            for (uint g = g_sub; g < n_groups; g += 4) {
                uint k_base = g * 64 + w_sub * 8, w_col = g * 8 + w_sub;
                float4 x00 = *(device const float4*)(xp0 + k_base), x01 = *(device const float4*)(xp0 + k_base + 4);
                float4 x10 = *(device const float4*)(xp1 + k_base), x11 = *(device const float4*)(xp1 + k_base + 4);
                float4 x20 = *(device const float4*)(xp2 + k_base), x21 = *(device const float4*)(xp2 + k_base + 4);
                float4 x30 = *(device const float4*)(xp3 + k_base), x31 = *(device const float4*)(xp3 + k_base + 4);

                uint p0 = W[uint64_t(r0) * w_stride + w_col];
                float sc0 = bf16_to_f32(S[uint64_t(r0) * n_groups + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * n_groups + g]);
                float4 w00 = fma(float4(p0 & 0xFu, (p0 >> 4) & 0xFu, (p0 >> 8) & 0xFu, (p0 >> 12) & 0xFu), sc0, bi0);
                float4 w01 = fma(float4((p0 >> 16) & 0xFu, (p0 >> 20) & 0xFu, (p0 >> 24) & 0xFu, (p0 >> 28) & 0xFu), sc0, bi0);
                a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

                uint p1 = W[uint64_t(r1) * w_stride + w_col];
                float sc1 = bf16_to_f32(S[uint64_t(r1) * n_groups + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * n_groups + g]);
                float4 w10 = fma(float4(p1 & 0xFu, (p1 >> 4) & 0xFu, (p1 >> 8) & 0xFu, (p1 >> 12) & 0xFu), sc1, bi1);
                float4 w11 = fma(float4((p1 >> 16) & 0xFu, (p1 >> 20) & 0xFu, (p1 >> 24) & 0xFu, (p1 >> 28) & 0xFu), sc1, bi1);
                a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
            }
        }
    } else {
        threadgroup half sx_mem[4 * 2560]; // 1 single barrier for K <= 2560!
        uint k_v4 = K >> 2;
        for (uint i = tid; i < k_v4; i += 256) {
            ((threadgroup half4*)(sx_mem + 0 * 2560))[i] = half4(((device const float4*)xp0)[i]);
            ((threadgroup half4*)(sx_mem + 1 * 2560))[i] = half4(((device const float4*)xp1)[i]);
            ((threadgroup half4*)(sx_mem + 2 * 2560))[i] = half4(((device const float4*)xp2)[i]);
            ((threadgroup half4*)(sx_mem + 3 * 2560))[i] = half4(((device const float4*)xp3)[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row0 >= N) return;

        if (bits == 8) {
            uint w_stride = K >> 2;
            for (uint g = g_sub; g < n_groups; g += 4) {
                uint k_base = g * 64 + w_sub * 8, w_col = g * 16 + w_sub * 2;
                float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_base)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_base + 4));
                float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_base)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_base + 4));
                float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_base)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_base + 4));
                float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_base)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_base + 4));

                uint2 p0 = *(device const uint2*)(W + uint64_t(r0) * w_stride + w_col);
                float sc0 = bf16_to_f32(S[uint64_t(r0) * n_groups + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * n_groups + g]);
                float4 w00 = fma(float4(as_type<uchar4>(p0.x)), sc0, bi0);
                float4 w01 = fma(float4(as_type<uchar4>(p0.y)), sc0, bi0);
                a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

                uint2 p1 = *(device const uint2*)(W + uint64_t(r1) * w_stride + w_col);
                float sc1 = bf16_to_f32(S[uint64_t(r1) * n_groups + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * n_groups + g]);
                float4 w10 = fma(float4(as_type<uchar4>(p1.x)), sc1, bi1);
                float4 w11 = fma(float4(as_type<uchar4>(p1.y)), sc1, bi1);
                a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
            }
        } else {
            uint w_stride = K >> 3;
            for (uint g = g_sub; g < n_groups; g += 4) {
                uint k_base = g * 64 + w_sub * 8, w_col = g * 8 + w_sub;
                float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_base)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_base + 4));
                float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_base)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_base + 4));
                float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_base)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_base + 4));
                float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_base)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_base + 4));

                uint p0 = W[uint64_t(r0) * w_stride + w_col];
                float sc0 = bf16_to_f32(S[uint64_t(r0) * n_groups + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * n_groups + g]);
                float4 w00 = fma(float4(p0 & 0xFu, (p0 >> 4) & 0xFu, (p0 >> 8) & 0xFu, (p0 >> 12) & 0xFu), sc0, bi0);
                float4 w01 = fma(float4((p0 >> 16) & 0xFu, (p0 >> 20) & 0xFu, (p0 >> 24) & 0xFu, (p0 >> 28) & 0xFu), sc0, bi0);
                a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

                uint p1 = W[uint64_t(r1) * w_stride + w_col];
                float sc1 = bf16_to_f32(S[uint64_t(r1) * n_groups + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * n_groups + g]);
                float4 w10 = fma(float4(p1 & 0xFu, (p1 >> 4) & 0xFu, (p1 >> 8) & 0xFu, (p1 >> 12) & 0xFu), sc1, bi1);
                float4 w11 = fma(float4((p1 >> 16) & 0xFu, (p1 >> 20) & 0xFu, (p1 >> 24) & 0xFu, (p1 >> 28) & 0xFu), sc1, bi1);
                a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
            }
        }
    }

    if (row0 >= N) return;
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lid == 0) {
        float v0s[4] = {a0.x, a0.y, a0.z, a0.w};
        float v1s[4] = {a1.x, a1.y, a1.z, a1.w};
        for (uint m = 0; m < bm; ++m) {
            uint gm = m0 + m;
            if (op_mode == 0) {
                out[uint64_t(gm) * N + r0] = v0s[m];
                if (row0 + 1 < N) out[uint64_t(gm) * N + r1] = v1s[m];
            } else if (op_mode == 2) {
                float4 iw = *(device const float4*)(inject_w + gm * 4);
                uint64_t hb = uint64_t(gm) * (4 * N);
                out[hb + 0 * N + r0] += v0s[m] * iw.x; out[hb + 1 * N + r0] += v0s[m] * iw.y;
                out[hb + 2 * N + r0] += v0s[m] * iw.z; out[hb + 3 * N + r0] += v0s[m] * iw.w;
                if (row0 + 1 < N) {
                    out[hb + 0 * N + r1] += v1s[m] * iw.x; out[hb + 1 * N + r1] += v1s[m] * iw.y;
                    out[hb + 2 * N + r1] += v1s[m] * iw.z; out[hb + 3 * N + r1] += v1s[m] * iw.w;
                }
            }
        }
    }
}

// ============================================================================
// 4 KB K-TILED SRAM Batched 4-Matrix Multi-Output GEMM (K=2560, BM=4!)
// ============================================================================
struct Multi4BatchParams {
    uint n0, n1, n2, n3;
    uint tg1, tg2, tg3;
    uint bits;
    uint M;
};

kernel void qgemm_multi4_2560_batch(
    device const float*  x   [[buffer(0)]],
    device const uint*   W0  [[buffer(1)]], device const ushort* S0 [[buffer(2)]], device const ushort* B0 [[buffer(3)]], device float* O0 [[buffer(4)]],
    device const uint*   W1  [[buffer(5)]], device const ushort* S1 [[buffer(6)]], device const ushort* B1 [[buffer(7)]], device float* O1 [[buffer(8)]],
    device const uint*   W2  [[buffer(9)]], device const ushort* S2 [[buffer(10)]],device const ushort* B2 [[buffer(11)]],device float* O2 [[buffer(12)]],
    device const uint*   W3  [[buffer(13)]],device const ushort* S3 [[buffer(14)]],device const ushort* B3 [[buffer(15)]],device float* O3 [[buffer(16)]],
    constant Multi4BatchParams& P [[buffer(17)]],
    uint2 tg_id               [[threadgroup_position_in_grid]],
    uint2 tid2                [[thread_position_in_threadgroup]],
    uint sg_id                [[simdgroup_index_in_threadgroup]],
    uint lid                  [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, P.M - 1), m2 = min(m0 + 2, P.M - 1), m3 = min(m0 + 3, P.M - 1);
    uint bm = min(4u, P.M - m0);

    device const uint* W; device const ushort* S; device const ushort* B; device float* O;
    uint N, local_tg;
    if (tg_id.x < P.tg1)      { W = W0; S = S0; B = B0; O = O0; N = P.n0; local_tg = tg_id.x; }
    else if (tg_id.x < P.tg2) { W = W1; S = S1; B = B1; O = O1; N = P.n1; local_tg = tg_id.x - P.tg1; }
    else if (tg_id.x < P.tg3) { W = W2; S = S2; B = B2; O = O2; N = P.n2; local_tg = tg_id.x - P.tg2; }
    else                      { W = W3; S = S3; B = B3; O = O3; N = P.n3; local_tg = tg_id.x - P.tg3; }

    uint row0 = (local_tg * 8 + sg_id) * 2;
    uint r0 = min(row0, N - 1), r1 = min(row0 + 1, N - 1);
    uint g_sub = lid >> 3, w_sub = lid & 7;

    device const float* xp0 = x + uint64_t(m0) * 2560;
    device const float* xp1 = x + uint64_t(m1) * 2560;
    device const float* xp2 = x + uint64_t(m2) * 2560;
    device const float* xp3 = x + uint64_t(m3) * 2560;

    threadgroup half sx_mem[4 * 2560]; // 1 single barrier for K=2560!
    for (uint i = tid; i < 640; i += 256) {
        ((threadgroup half4*)(sx_mem + 0 * 2560))[i] = half4(((device const float4*)xp0)[i]);
        ((threadgroup half4*)(sx_mem + 1 * 2560))[i] = half4(((device const float4*)xp1)[i]);
        ((threadgroup half4*)(sx_mem + 2 * 2560))[i] = half4(((device const float4*)xp2)[i]);
        ((threadgroup half4*)(sx_mem + 3 * 2560))[i] = half4(((device const float4*)xp3)[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row0 >= N) return;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    if (P.bits == 8) {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_off = g * 64 + w_sub * 8, w_col = g * 16 + w_sub * 2;
            float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off + 4));
            float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off + 4));
            float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off + 4));
            float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off + 4));

            uint2 pw0 = *(device const uint2*)(W + uint64_t(r0) * 640 + w_col);
            float sc0 = bf16_to_f32(S[uint64_t(r0) * 40 + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * 40 + g]);
            float4 w00 = fma(float4(as_type<uchar4>(pw0.x)), sc0, bi0);
            float4 w01 = fma(float4(as_type<uchar4>(pw0.y)), sc0, bi0);
            a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

            uint2 pw1 = *(device const uint2*)(W + uint64_t(r1) * 640 + w_col);
            float sc1 = bf16_to_f32(S[uint64_t(r1) * 40 + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * 40 + g]);
            float4 w10 = fma(float4(as_type<uchar4>(pw1.x)), sc1, bi1);
            float4 w11 = fma(float4(as_type<uchar4>(pw1.y)), sc1, bi1);
            a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
        }
    } else {
        for (uint g = g_sub; g < 40; g += 4) {
            uint k_off = g * 64 + w_sub * 8, w_col = g * 8 + w_sub;
            float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off + 4));
            float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off + 4));
            float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off + 4));
            float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off + 4));

            uint pw0 = W[uint64_t(r0) * 320 + w_col];
            float sc0 = bf16_to_f32(S[uint64_t(r0) * 40 + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * 40 + g]);
            float4 w00 = fma(float4(pw0 & 0xFu, (pw0 >> 4) & 0xFu, (pw0 >> 8) & 0xFu, (pw0 >> 12) & 0xFu), sc0, bi0);
            float4 w01 = fma(float4((pw0 >> 16) & 0xFu, (pw0 >> 20) & 0xFu, (pw0 >> 24) & 0xFu, (pw0 >> 28) & 0xFu), sc0, bi0);
            a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

            uint pw1 = W[uint64_t(r1) * 320 + w_col];
            float sc1 = bf16_to_f32(S[uint64_t(r1) * 40 + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * 40 + g]);
            float4 w10 = fma(float4(pw1 & 0xFu, (pw1 >> 4) & 0xFu, (pw1 >> 8) & 0xFu, (pw1 >> 12) & 0xFu), sc1, bi1);
            float4 w11 = fma(float4((pw1 >> 16) & 0xFu, (pw1 >> 20) & 0xFu, (pw1 >> 24) & 0xFu, (pw1 >> 28) & 0xFu), sc1, bi1);
            a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
        }
    }

    if (row0 >= N) return;
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lid == 0) {
        if (bm > 0) { O[uint64_t(m0 + 0) * N + r0] = a0.x; if (row0 + 1 < N) O[uint64_t(m0 + 0) * N + r1] = a1.x; }
        if (bm > 1) { O[uint64_t(m0 + 1) * N + r0] = a0.y; if (row0 + 1 < N) O[uint64_t(m0 + 1) * N + r1] = a1.y; }
        if (bm > 2) { O[uint64_t(m0 + 2) * N + r0] = a0.z; if (row0 + 1 < N) O[uint64_t(m0 + 2) * N + r1] = a1.z; }
        if (bm > 3) { O[uint64_t(m0 + 3) * N + r0] = a0.w; if (row0 + 1 < N) O[uint64_t(m0 + 3) * N + r1] = a1.w; }
    }
}

// ============================================================================
// Batched PLE + DeltaNet + Full Attention (unchanged, super fast!)
// ============================================================================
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
    constant float&      eps         [[buffer(9)]],
    constant uint&       M           [[buffer(10)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint s_off = tg_id * D, full_D = 4 * D;
    threadgroup float sg_k[8], sg_q[8], sg_g[8], sg_c[8];

    for (uint m = 0; m < M; ++m) {
        uint64_t m_hc = uint64_t(m) * full_D, m_v = uint64_t(m) * D;
        float sk = 0.0f, sq = 0.0f;
        for (uint i = tid; i < D; i += 256) {
            float kv = keys_raw[m_hc + s_off + i], qv = hc_state[m_hc + s_off + i];
            sk += kv * kv; sq += qv * qv;
        }
        sk = simd_sum(sk); sq = simd_sum(sq);
        if (lid == 0) { sg_k[sg_id] = sk; sg_q[sg_id] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tk = simd_sum((lid < 8) ? sg_k[lid] : 0.0f);
            float tq = simd_sum((lid < 8) ? sg_q[lid] : 0.0f);
            if (lid == 0) { sg_k[0] = rsqrt(tk / float(D) + eps); sg_q[0] = rsqrt(tq / float(D) + eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_k = sg_k[0], inv_q = sg_q[0];

        float gd = 0.0f;
        for (uint i = tid; i < D; i += 256) {
            uint idx = s_off + i;
            gd += (keys_raw[m_hc + idx] * inv_k * bf16_to_f32(norm_key_w[idx])) *
                  (hc_state[m_hc + idx] * inv_q * bf16_to_f32(norm_qry_w[idx]));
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
        for (uint i = tid; i < D; i += 256) { float gv = gate_sig * values[m_v + i]; sc += gv * gv; }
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
            float gv = gate_sig * values[m_v + i];
            float nv = gv * inv_c * bf16_to_f32(norm_cnv_w[idx]);
            float t0 = conv_state[0 * full_D + idx], t1 = conv_state[3 * full_D + idx], t2 = conv_state[6 * full_D + idx];
            for (uint st = 0; st < 8; ++st) conv_state[st * full_D + idx] = conv_state[(st + 1) * full_D + idx];
            conv_state[8 * full_D + idx] = nv;
            float conv_out = fast_silu(t0 * bf16_to_f32(conv_w[idx * 4 + 0]) + t1 * bf16_to_f32(conv_w[idx * 4 + 1]) +
                                       t2 * bf16_to_f32(conv_w[idx * 4 + 2]) + nv * bf16_to_f32(conv_w[idx * 4 + 3]));
            hc_state[m_hc + idx] += gv + conv_out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void deltanet_conv1d_batch(
    device const float*  qkv_in     [[buffer(0)]],
    device float*        conv_state [[buffer(1)]],
    device const ushort* conv_w     [[buffer(2)]],
    device float*        conv_out   [[buffer(3)]],
    constant uint&       C          [[buffer(4)]],
    constant uint&       M          [[buffer(5)]],
    uint tid                        [[thread_position_in_grid]])
{
    if (tid >= C) return;
    float s0 = conv_state[0 * C + tid], s1 = conv_state[1 * C + tid], s2 = conv_state[2 * C + tid];
    float w0 = bf16_to_f32(conv_w[tid * 4 + 0]), w1 = bf16_to_f32(conv_w[tid * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[tid * 4 + 2]), w3 = bf16_to_f32(conv_w[tid * 4 + 3]);
    for (uint m = 0; m < M; ++m) {
        float x = qkv_in[uint64_t(m) * C + tid];
        conv_out[uint64_t(m) * C + tid] = fast_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * C + tid] = s0; conv_state[1 * C + tid] = s1; conv_state[2 * C + tid] = s2;
}

kernel void deltanet_recurrent_batch(
    device const float*  conv_out   [[buffer(0)]],
    device const float*  z_in       [[buffer(1)]],
    device const float*  a_in       [[buffer(2)]],
    device const float*  b_in       [[buffer(3)]],
    device const ushort* A_log      [[buffer(4)]],
    device const ushort* dt_bias    [[buffer(5)]],
    device const ushort* norm_w     [[buffer(6)]],
    device float*        state      [[buffer(7)]],
    device float*        y_out      [[buffer(8)]],
    constant float&      eps        [[buffer(9)]],
    constant uint&       M          [[buffer(10)]],
    constant uint&       replay_only[[buffer(11)]],
    uint hv                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint hk = hv / 3;
    threadgroup float mq[8][128], mk[8][128], my[8][128];
    threadgroup float mg[8], mb[8], sg_tmp[4], sg_tmp2[4];

    float A = exp(bf16_to_f32(A_log[hv]));
    float dtb = bf16_to_f32(dt_bias[hv]);
    float nw = bf16_to_f32(norm_w[tid]);
    device float* st_head = state + hv * (128 * 128);
    uint dv_start = sg_id * 32;

    for (uint m0 = 0; m0 < M; m0 += 8) {
        uint bm = min(8u, M - m0);
        for (uint m = 0; m < bm; ++m) {
            uint gm = m0 + m;
            float qv = conv_out[uint64_t(gm) * 10240 + hk * 128 + tid];
            float kv = conv_out[uint64_t(gm) * 10240 + 2048 + hk * 128 + tid];
            float q2 = simd_sum(qv * qv), k2 = simd_sum(kv * kv);
            if (lid == 0) { sg_tmp[sg_id] = q2; sg_tmp2[sg_id] = k2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
                float tq = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
                float tk = simd_sum((lid < 4) ? sg_tmp2[lid] : 0.0f);
                if (lid == 0) {
                    sg_tmp[0] = rsqrt(tq + 1e-6f) * rsqrt(128.0f);
                    sg_tmp[1] = rsqrt(tk + 1e-6f);
                    mg[m] = exp(-A * fast_softplus(a_in[gm * 48 + hv] + dtb));
                    mb[m] = fast_sigmoid(b_in[gm * 48 + hv]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mq[m][tid] = qv * sg_tmp[0];
            mk[m][tid] = kv * sg_tmp[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint r = 0; r < 32; ++r) {
            uint dv = dv_start + r;
            device float4* st_ptr = (device float4*)(st_head + dv * 128 + lid * 4);
            float4 st = *st_ptr;
            for (uint m = 0; m < bm; ++m) {
                uint gm = m0 + m;
                float4 k4 = *(threadgroup const float4*)(&mk[m][lid * 4]);
                st *= mg[m];
                float kv_mem = simd_sum(dot(st, k4));
                float v_val = conv_out[uint64_t(gm) * 10240 + 4096 + hv * 128 + dv];
                st += k4 * ((v_val - kv_mem) * mb[m]);
                if (!replay_only) {
                    float4 q4 = *(threadgroup const float4*)(&mq[m][lid * 4]);
                    float o = simd_sum(dot(st, q4));
                    if (lid == 0) my[m][dv] = o;
                }
            }
            *st_ptr = st;
        }
        if (replay_only) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = 0; m < bm; ++m) {
            uint gm = m0 + m;
            float yv = my[m][tid];
            float y2 = simd_sum(yv * yv);
            if (lid == 0) sg_tmp[sg_id] = y2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
                float ty = simd_sum((lid < 4) ? sg_tmp[lid] : 0.0f);
                if (lid == 0) sg_tmp[0] = rsqrt(ty / 128.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float norm_y = yv * sg_tmp[0] * nw;
            y_out[uint64_t(gm) * 6144 + hv * 128 + tid] = norm_y * fast_sigmoid(z_in[uint64_t(gm) * 6144 + hv * 128 + tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void attn_prep_q_batch(
    device const float*  q_raw   [[buffer(0)]],
    device const ushort* q_norm  [[buffer(1)]],
    device float*        q_out   [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant uint&       start_p [[buffer(4)]],
    constant float&      theta   [[buffer(5)]],
    constant float&      eps     [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, h = tg_id.x, m = tg_id.y;
    uint pos = start_p + m;
    float qv = q_raw[uint64_t(m) * 12288 + h * 512 + tid];
    gate_out[uint64_t(m) * 6144 + h * 256 + tid] = q_raw[uint64_t(m) * 12288 + h * 512 + 256 + tid];

    float ss = simd_sum(qv * qv);
    threadgroup float sg_buf[8], s_q[256];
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
    q_out[uint64_t(m) * 6144 + h * 256 + tid] = out_v;
}

kernel void attn_prep_kv_batch(
    device const float*  k_raw   [[buffer(0)]],
    device const float*  v_raw   [[buffer(1)]],
    device const ushort* k_norm  [[buffer(2)]],
    device half*         k_cache [[buffer(3)]],
    device half*         v_cache [[buffer(4)]],
    constant uint&       start_p [[buffer(5)]],
    constant uint&       max_seq [[buffer(6)]],
    constant float&      theta   [[buffer(7)]],
    constant float&      eps     [[buffer(8)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, h = tg_id.x, m = tg_id.y;
    uint pos = start_p + m;
    float kv = k_raw[uint64_t(m) * 512 + h * 256 + tid];
    float ss = simd_sum(kv * kv);
    threadgroup float sg_buf[8], s_k[256];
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
    v_cache[dst] = half(v_raw[uint64_t(m) * 512 + h * 256 + tid]);
}

kernel void qsa_indexer_batch(
    device const float*  qk_raw      [[buffer(0)]],
    device const ushort* q_norm      [[buffer(1)]],
    device const ushort* k_norm      [[buffer(2)]],
    device float*        iq_out      [[buffer(3)]],
    device half*         raw_k_cache [[buffer(4)]],
    device half*         blk_k_cache [[buffer(5)]],
    constant uint&       start_p     [[buffer(6)]],
    constant float&      theta       [[buffer(7)]],
    constant float&      eps         [[buffer(8)]],
    constant uint&       M           [[buffer(9)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    threadgroup float sg_buf[4], s_buf[128];
    for (uint m = 0; m < M; ++m) {
        uint pos = start_p + m;
        if (tg_id < 4) {
            float qv = qk_raw[uint64_t(m) * 640 + tg_id * 128 + tid];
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
            iq_out[uint64_t(m) * 512 + tg_id * 128 + tid] = ov;
        } else {
            float kv = qk_raw[uint64_t(m) * 640 + 4 * 128 + tid];
            raw_k_cache[uint64_t(pos) * 128 + tid] = half(kv);
            if ((pos & 3u) == 3u) {
                uint blk = pos >> 2;
                uint b0 = blk << 2;
                float mval = 0.25f * (float(raw_k_cache[uint64_t(b0 + 0) * 128 + tid]) +
                                      float(raw_k_cache[uint64_t(b0 + 1) * 128 + tid]) +
                                      float(raw_k_cache[uint64_t(b0 + 2) * 128 + tid]) + kv);
                float ss = simd_sum(mval * mval);
                if (lid == 0) sg_buf[sg_id] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0) {
                    float tot = simd_sum((lid < 4) ? sg_buf[lid] : 0.0f);
                    if (lid == 0) sg_buf[0] = rsqrt(tot / 128.0f + eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s_buf[tid] = mval * sg_buf[0] * bf16_to_f32(k_norm[tid]);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attn_gqa_sdpa_batch(
    device const float* q_in       [[buffer(0)]],
    device const float* gate_in    [[buffer(1)]],
    device const half*  k_cache    [[buffer(2)]],
    device const half*  v_cache    [[buffer(3)]],
    device const uint*  sel_blocks [[buffer(4)]],
    device float*       out        [[buffer(5)]],
    constant uint&      start_p    [[buffer(6)]],
    constant uint&      max_seq    [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint2 tid2                     [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, qh = tg_id.x, m = tg_id.y;
    uint kvh = qh / 12;
    uint seq_len = start_p + m + 1;
    uint num_blocks = seq_len >> 2;
    uint use_sparse = (num_blocks > 512u) ? 1u : 0u;
    constexpr float scale = 0.0625f;

    device const float* q_ptr = q_in + uint64_t(m) * 6144 + qh * 256 + lid * 8;
    float4 q0 = (*(device const float4*)(q_ptr)) * scale;
    float4 q1 = (*(device const float4*)(q_ptr + 4)) * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_score = -3.4e38f, l_sum = 0.0f;

    uint64_t kv_base = uint64_t(kvh) * max_seq * 256;
    uint complete_toks = (seq_len >> 2) << 2;
    uint tail_toks = seq_len - complete_toks;
    uint total_iters = use_sparse ? (512u * 4u + tail_toks) : seq_len;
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
        m_score = new_m; l_sum = l_sum * f + p;

        float4 v0 = float4(*(device const half4*)(v_cache + off));
        float4 v1 = float4(*(device const half4*)(v_cache + off + 4));
        o0 = o0 * f + p * v0; o1 = o1 * f + p * v1;
    }

    threadgroup float s_m[8], s_l[8], s_o[8][256];
    if (lid == 0) { s_m[sg_id] = m_score; s_l[sg_id] = l_sum; }
    *(threadgroup float4*)(&s_o[sg_id][lid * 8])     = o0;
    *(threadgroup float4*)(&s_o[sg_id][lid * 8 + 4]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -3.4e38f;
    for (uint s = 0; s < 8; ++s) gm = max(gm, s_m[s]);
    float gl = 0.0f, go = 0.0f;
    for (uint s = 0; s < 8; ++s) { float w = exp(s_m[s] - gm); gl += s_l[s] * w; go += s_o[s][tid] * w; }
    float res = (gl > 0.0f) ? (go / gl) : 0.0f;
    out[uint64_t(m) * 6144 + qh * 256 + tid] = res * fast_sigmoid(gate_in[uint64_t(m) * 6144 + qh * 256 + tid]);
}

// ============================================================================
// 4 KB K-TILED SRAM Batched MoE Router + Fast SRAM Dedup + 320-TG Dedup Down!
// ============================================================================
kernel void moe_router_batch(
    device const float*  x         [[buffer(0)]],
    device const uint*   W         [[buffer(1)]],
    device const ushort* S         [[buffer(2)]],
    device const ushort* B         [[buffer(3)]],
    device const ushort* sh_gate_w [[buffer(4)]],
    device float*        out       [[buffer(5)]],
    device float*        shared_w  [[buffer(6)]],
    constant uint&       M         [[buffer(7)]],
    constant uint&       bits      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint2 tid2                     [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);

    device const float* xp0 = x + uint64_t(m0) * 2560, *xp1 = x + uint64_t(m1) * 2560;
    device const float* xp2 = x + uint64_t(m2) * 2560, *xp3 = x + uint64_t(m3) * 2560;

    if (tg_id.x == 64) {
        float4 acc = float4(0.0f);
        for (uint v4 = tid; v4 < 640; v4 += 256) {
            uint idx = v4 << 2;
            ushort4 wv = *(device const ushort4*)(sh_gate_w + idx);
            float4 wf = float4(bf16_to_f32(wv.x), bf16_to_f32(wv.y), bf16_to_f32(wv.z), bf16_to_f32(wv.w));
            acc += float4(dot(*(device const float4*)(xp0+idx), wf), dot(*(device const float4*)(xp1+idx), wf),
                          dot(*(device const float4*)(xp2+idx), wf), dot(*(device const float4*)(xp3+idx), wf));
        }
        acc = simd_sum(acc);
        threadgroup float4 sg_buf[8];
        if (lid == 0) sg_buf[sg_id] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float4 tot = simd_sum((lid < 8) ? sg_buf[lid] : float4(0.0f));
            if (lid == 0) {
                tot = 1.0f / (1.0f + exp(-tot));
                if (bm > 0) shared_w[m0 + 0] = tot.x;
                if (bm > 1) shared_w[m0 + 1] = tot.y;
                if (bm > 2) shared_w[m0 + 2] = tot.z;
                if (bm > 3) shared_w[m0 + 3] = tot.w;
            }
        }
        return;
    }

    uint row = tg_id.x * 8 + sg_id;
    uint g_sub = lid >> 3, w_sub = lid & 7;
    threadgroup half sx_mem[4 * 2560]; // 1 single barrier for K=2560!
    for (uint i = tid; i < 640; i += 256) {
        ((threadgroup half4*)(sx_mem + 0 * 2560))[i] = half4(((device const float4*)xp0)[i]);
        ((threadgroup half4*)(sx_mem + 1 * 2560))[i] = half4(((device const float4*)xp1)[i]);
        ((threadgroup half4*)(sx_mem + 2 * 2560))[i] = half4(((device const float4*)xp2)[i]);
        ((threadgroup half4*)(sx_mem + 3 * 2560))[i] = half4(((device const float4*)xp3)[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc = float4(0.0f);
    for (uint g = g_sub; g < 40; g += 4) {
        uint k_off = g * 64 + w_sub * 8;
        float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off + 4));
        float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off + 4));
        float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off + 4));
        float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off + 4));
        float sc = bf16_to_f32(S[row * 40 + g]), bi = bf16_to_f32(B[row * 40 + g]);
        float4 w0, w1;
        if (bits == 8) {
            uint2 pw = *(device const uint2*)(W + uint64_t(row) * 640 + g * 16 + w_sub * 2);
            w0 = fma(float4(as_type<uchar4>(pw.x)), sc, bi);
            w1 = fma(float4(as_type<uchar4>(pw.y)), sc, bi);
        } else {
            uint pw = W[uint64_t(row) * 320 + g * 8 + w_sub];
            w0 = fma(float4(pw & 0xFu, (pw >> 4) & 0xFu, (pw >> 8) & 0xFu, (pw >> 12) & 0xFu), sc, bi);
            w1 = fma(float4((pw >> 16) & 0xFu, (pw >> 20) & 0xFu, (pw >> 24) & 0xFu, (pw >> 28) & 0xFu), sc, bi);
        }
        acc += float4(dot(x00, w0)+dot(x01, w1), dot(x10, w0)+dot(x11, w1), dot(x20, w0)+dot(x21, w1), dot(x30, w0)+dot(x31, w1));
    }
    acc = simd_sum(acc);
    if (lid == 0) {
        if (bm > 0) out[(m0 + 0) * 512 + row] = acc.x;
        if (bm > 1) out[(m0 + 1) * 512 + row] = acc.y;
        if (bm > 2) out[(m0 + 2) * 512 + row] = acc.z;
        if (bm > 3) out[(m0 + 3) * 512 + row] = acc.w;
    }
}

kernel void moe_topk10_batch(
    device const float* logits  [[buffer(0)]],
    device uint*        top_idx [[buffer(1)]],
    device float*       top_w   [[buffer(2)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* lg = logits + uint64_t(m) * 512;
    float p[16];
    float lmax = -3.4e38f;
    for (uint j = 0; j < 16; ++j) { p[j] = lg[lid * 16 + j]; lmax = max(lmax, p[j]); }
    float gm = simd_max(lmax);
    float esum = 0.0f;
    for (uint j = 0; j < 16; ++j) { p[j] = exp(p[j] - gm); esum += p[j]; }
    float inv_sum = 1.0f / simd_sum(esum);
    for (uint j = 0; j < 16; ++j) p[j] *= inv_sum;

    float chosen_w[10]; uint chosen_i[10]; float w_tot = 0.0f;
    for (uint k = 0; k < 10; ++k) {
        float bv = -1.0f; uint bi = 0;
        for (uint j = 0; j < 16; ++j) if (p[j] > bv) { bv = p[j]; bi = lid * 16 + j; }
        float gbv = bv; uint gbi = bi;
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(gbv, off); uint oi = simd_shuffle_xor(gbi, off);
            if (ov > gbv || (ov == gbv && oi < gbi)) { gbv = ov; gbi = oi; }
        }
        chosen_i[k] = gbi; chosen_w[k] = gbv; w_tot += gbv;
        if ((gbi >> 4) == lid) p[gbi & 15u] = -1.0f;
    }
    if (lid < 10) {
        top_idx[m * 10 + lid] = chosen_i[lid];
        top_w[m * 10 + lid] = chosen_w[lid] / max(w_tot, 1e-12f);
    }
}

// 100% FP32 Bit-Exact Batched Shared Expert Gate+Up+SwiGLU (BM = 4!)
kernel void moe_shared_gu_batch(
    device const float*  x       [[buffer(0)]],
    device const uint*   Wsg     [[buffer(1)]], device const ushort* Ssg [[buffer(2)]], device const ushort* Bsg [[buffer(3)]],
    device const uint*   Wsu     [[buffer(4)]], device const ushort* Ssu [[buffer(5)]], device const ushort* Bsu [[buffer(6)]],
    device half*         moe_act [[buffer(7)]],
    constant uint&       M       [[buffer(8)]],
    constant uint&       sh_bits [[buffer(9)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);

    uint row = tg_id.x * 8 + sg_id;
    uint g_sub = lid >> 3, w_sub = lid & 7;

    device const float* xp0 = x + uint64_t(m0) * 2560, *xp1 = x + uint64_t(m1) * 2560;
    device const float* xp2 = x + uint64_t(m2) * 2560, *xp3 = x + uint64_t(m3) * 2560;
    threadgroup half sx_mem[4 * 2560];
    for (uint i = tid; i < 640; i += 256) {
        ((threadgroup half4*)(sx_mem + 0 * 2560))[i] = half4(((device const float4*)xp0)[i]);
        ((threadgroup half4*)(sx_mem + 1 * 2560))[i] = half4(((device const float4*)xp1)[i]);
        ((threadgroup half4*)(sx_mem + 2 * 2560))[i] = half4(((device const float4*)xp2)[i]);
        ((threadgroup half4*)(sx_mem + 3 * 2560))[i] = half4(((device const float4*)xp3)[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= 640) return;

    float4 ga = float4(0.0f), ua = float4(0.0f);
    for (uint g = g_sub; g < 40; g += 4) {
        uint k_off = g * 64 + w_sub * 8;
        float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off + 4));
        float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off + 4));
        float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off + 4));
        float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off + 4));
        uint64_t so = uint64_t(row) * 40 + g;
        float scg = bf16_to_f32(Ssg[so]), big = bf16_to_f32(Bsg[so]);
        float scu = bf16_to_f32(Ssu[so]), biu = bf16_to_f32(Bsu[so]);
        float4 wg0, wg1, wu0, wu1;
        if (sh_bits == 8) {
            uint64_t wc = uint64_t(row) * 640 + g * 16 + w_sub * 2;
            uint2 pg = *(device const uint2*)(Wsg + wc);
            wg0 = fma(float4(as_type<uchar4>(pg.x)), scg, big);
            wg1 = fma(float4(as_type<uchar4>(pg.y)), scg, big);
            uint2 pu = *(device const uint2*)(Wsu + wc);
            wu0 = fma(float4(as_type<uchar4>(pu.x)), scu, biu);
            wu1 = fma(float4(as_type<uchar4>(pu.y)), scu, biu);
        } else {
            uint64_t wc = uint64_t(row) * 320 + g * 8 + w_sub;
            uint pg = Wsg[wc];
            wg0 = fma(float4(pg & 0xFu, (pg >> 4) & 0xFu, (pg >> 8) & 0xFu, (pg >> 12) & 0xFu), scg, big);
            wg1 = fma(float4((pg >> 16) & 0xFu, (pg >> 20) & 0xFu, (pg >> 24) & 0xFu, (pg >> 28) & 0xFu), scg, big);
            uint pu = Wsu[wc];
            wu0 = fma(float4(pu & 0xFu, (pu >> 4) & 0xFu, (pu >> 8) & 0xFu, (pu >> 12) & 0xFu), scu, biu);
            wu1 = fma(float4((pu >> 16) & 0xFu, (pu >> 20) & 0xFu, (pu >> 24) & 0xFu, (pu >> 28) & 0xFu), scu, biu);
        }
        ga += float4(dot(x00, wg0)+dot(x01, wg1), dot(x10, wg0)+dot(x11, wg1), dot(x20, wg0)+dot(x21, wg1), dot(x30, wg0)+dot(x31, wg1));
        ua += float4(dot(x00, wu0)+dot(x01, wu1), dot(x10, wu0)+dot(x11, wu1), dot(x20, wu0)+dot(x21, wu1), dot(x30, wu0)+dot(x31, wu1));
    }
    ga = simd_sum(ga); ua = simd_sum(ua);
    if (lid == 0) {
        float4 act = (ga / (1.0f + exp(-ga))) * ua;
        if (bm > 0) moe_act[uint64_t(m0 + 0) * (11 * 640) + 10 * 640 + row] = half(act.x);
        if (bm > 1) moe_act[uint64_t(m0 + 1) * (11 * 640) + 10 * 640 + row] = half(act.y);
        if (bm > 2) moe_act[uint64_t(m0 + 2) * (11 * 640) + 10 * 640 + row] = half(act.z);
        if (bm > 3) moe_act[uint64_t(m0 + 3) * (11 * 640) + 10 * 640 + row] = half(act.w);
    }
}

// 100% FP32 COALESCED uint2 Q4 Routed 10 Experts Gate+Up+SwiGLU!
// 4 lanes/group (8 groups/iter -> ONLY 5 iters!), 4 rows/SG (32 rows/TG -> grid.x = 20, HALF sx_mem loads!)
// Grid: X = 20, Y = 10 (experts), Z = M (tokens). 256 threads/TG!
kernel void moe_routed10_gu_batch(
    device const float*  x       [[buffer(0)]],
    device const uint*   top_idx [[buffer(1)]],
    device const uint*   Wg      [[buffer(2)]],
    device const ushort* Sg      [[buffer(3)]],
    device const ushort* Bg      [[buffer(4)]],
    device const uint*   Wu      [[buffer(5)]],
    device const ushort* Su      [[buffer(6)]],
    device const ushort* Bu      [[buffer(7)]],
    device half*         moe_act [[buffer(8)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint3 tid3                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid3.x, slot = tg_id.y, m = tg_id.z;
    uint eid = top_idx[m * 10 + slot];
    device const float* xm = x + uint64_t(m) * 2560;

    threadgroup half sx_mem[2560]; // 5 KB SRAM -> 6 TGs/core, ONLY 1 barrier!
    for (uint i = tid; i < 640; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)xm)[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tg_id.x * 8 + sg_id) * 4;
    if (row0 >= 640) return;
    uint g_sub = lid >> 2; // 0..7 (8 groups simultaneously!)
    uint w_sub = lid & 3;  // 0..3 (16 weights/lane via uint2 -> 256 bytes/SG coalesced!)
    uint64_t ew_base = uint64_t(eid) * (640 * 320);
    uint64_t es_base = uint64_t(eid) * (640 * 40);

    float4 g_acc = float4(0.0f), u_acc = float4(0.0f);
    for (uint g = g_sub; g < 40; g += 8) {
        uint k_off = g * 64 + w_sub * 16;
        uint w_col = g * 8 + w_sub * 2;
        float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_off));
        float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_off + 4));
        float4 x2 = float4(*(threadgroup const half4*)(sx_mem + k_off + 8));
        float4 x3 = float4(*(threadgroup const half4*)(sx_mem + k_off + 12));
        float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);

        #define R16_Q4(ACC, WB, SB, BB, R) { \
            uint2 p = *(device const uint2*)(WB + ew_base + uint64_t(R) * 320 + w_col); \
            uint64_t so = es_base + uint64_t(R) * 40 + g; \
            float d = dot(x0, float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu)) \
                    + dot(x1, float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu)) \
                    + dot(x2, float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu)) \
                    + dot(x3, float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu)); \
            ACC += bf16_to_f32(SB[so]) * d + bf16_to_f32(BB[so]) * sx; \
        }
        R16_Q4(g_acc.x, Wg, Sg, Bg, row0 + 0); R16_Q4(u_acc.x, Wu, Su, Bu, row0 + 0);
        R16_Q4(g_acc.y, Wg, Sg, Bg, row0 + 1); R16_Q4(u_acc.y, Wu, Su, Bu, row0 + 1);
        R16_Q4(g_acc.z, Wg, Sg, Bg, row0 + 2); R16_Q4(u_acc.z, Wu, Su, Bu, row0 + 2);
        R16_Q4(g_acc.w, Wg, Sg, Bg, row0 + 3); R16_Q4(u_acc.w, Wu, Su, Bu, row0 + 3);
        #undef R16_Q4
    }
    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lid == 0) {
        float4 act = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
        uint64_t dst = uint64_t(m) * (11 * 640) + slot * 640 + row0;
        *(device half4*)(moe_act + dst) = half4(act);
    }
}

// 100% FP32 128-BYTE COALESCED uint2 Q4 Batched MoE Down + Shared Down + HC Inject!
// 16 lanes/row (4 groups/iter -> ONLY 2..3 iters/expert, exact 128-byte coalesced cache lines!)
// Grid: X = 320 (8 rows/TG, 128 threads/TG = 2 rows/SG), Y = M (tokens)!
kernel void moe_down_hc_batch(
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
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint2 tid2                     [[thread_position_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lid                       [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x, m = tg_id.y;
    device const half* act_m = moe_act + uint64_t(m) * (11 * 640);
    threadgroup half sx_all[11 * 640]; // 14.08 KB -> ALL 11 experts loaded ONCE!
    for (uint i = tid; i < (11 * 640) / 4; i += 128) ((threadgroup half4*)sx_all)[i] = ((device const half4*)act_m)[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_in_sg = lid >> 4;   // 0 or 1 (2 rows/SG)
    uint r_lane  = lid & 15;   // 0..15 (16 lanes/row = 128 bytes/load!)
    uint g_sub   = r_lane >> 2;// 0..3 (4 groups simultaneously!)
    uint w_sub   = r_lane & 3; // 0..3 (16 weights/lane!)
    uint row = tg_id.x * 8 + sg_id * 2 + r_in_sg;
    if (row >= 2560) return;

    float total = 0.0f;
    for (uint e = 0; e < 10; ++e) {
        uint eid = top_idx[m * 10 + e];
        float rw = top_w[m * 10 + e];
        threadgroup const half* ex = sx_all + e * 640;
        uint64_t ew_row = uint64_t(eid) * (2560 * 80) + uint64_t(row) * 80;
        uint64_t es_row = uint64_t(eid) * (2560 * 10) + uint64_t(row) * 10;
        float a = 0.0f;
        for (uint g = g_sub; g < 10; g += 4) {
            uint k_base = g * 64 + w_sub * 16;
            float4 x0 = float4(*(threadgroup const half4*)(ex + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(ex + k_base + 4));
            float4 x2 = float4(*(threadgroup const half4*)(ex + k_base + 8));
            float4 x3 = float4(*(threadgroup const half4*)(ex + k_base + 12));
            float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
            uint2 p = *(device const uint2*)(Wd + ew_row + g * 8 + w_sub * 2);
            float d = dot(x0, float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu))
                    + dot(x1, float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu))
                    + dot(x2, float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu))
                    + dot(x3, float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu));
            a += bf16_to_f32(Sd[es_row + g]) * d + bf16_to_f32(Bd[es_row + g]) * sx;
        }
        total += rw * a;
    }

    threadgroup const half* shx = sx_all + 10 * 640;
    float sa = 0.0f;
    uint64_t s_row = uint64_t(row) * 10;
    if (sh_bits == 8) {
        uint64_t w_row = uint64_t(row) * 160;
        for (uint g = g_sub; g < 10; g += 4) {
            uint k_base = g * 64 + w_sub * 16;
            float4 x0 = float4(*(threadgroup const half4*)(shx + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(shx + k_base + 4));
            float4 x2 = float4(*(threadgroup const half4*)(shx + k_base + 8));
            float4 x3 = float4(*(threadgroup const half4*)(shx + k_base + 12));
            uint2 p0 = *(device const uint2*)(Wsh + w_row + g * 16 + w_sub * 4);
            uint2 p1 = *(device const uint2*)(Wsh + w_row + g * 16 + w_sub * 4 + 2);
            float sc = bf16_to_f32(Ssh[s_row + g]), bi = bf16_to_f32(Bsh[s_row + g]);
            float d = dot(x0, float4(as_type<uchar4>(p0.x))) + dot(x1, float4(as_type<uchar4>(p0.y)))
                    + dot(x2, float4(as_type<uchar4>(p1.x))) + dot(x3, float4(as_type<uchar4>(p1.y)));
            float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
            sa += sc * d + bi * sx;
        }
    } else {
        uint64_t w_row = uint64_t(row) * 80;
        for (uint g = g_sub; g < 10; g += 4) {
            uint k_base = g * 64 + w_sub * 16;
            float4 x0 = float4(*(threadgroup const half4*)(shx + k_base));
            float4 x1 = float4(*(threadgroup const half4*)(shx + k_base + 4));
            float4 x2 = float4(*(threadgroup const half4*)(shx + k_base + 8));
            float4 x3 = float4(*(threadgroup const half4*)(shx + k_base + 12));
            float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
            uint2 p = *(device const uint2*)(Wsh + w_row + g * 8 + w_sub * 2);
            float d = dot(x0, float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu))
                    + dot(x1, float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu))
                    + dot(x2, float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu))
                    + dot(x3, float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu));
            sa += bf16_to_f32(Ssh[s_row + g]) * d + bf16_to_f32(Bsh[s_row + g]) * sx;
        }
    }
    total += shared_w[m] * sa;

    total += simd_shuffle_down(total, 8);
    total += simd_shuffle_down(total, 4);
    total += simd_shuffle_down(total, 2);
    total += simd_shuffle_down(total, 1);

    if (r_lane == 0) {
        float4 iw = *(device const float4*)(inject_w + m * 4);
        uint64_t hb = uint64_t(m) * (4 * 2560);
        hc_state[hb + 0 * 2560 + row] += total * iw.x;
        hc_state[hb + 1 * 2560 + row] += total * iw.y;
        hc_state[hb + 2 * 2560 + row] += total * iw.z;
        hc_state[hb + 3 * 2560 + row] += total * iw.w;
    }
}

// ============================================================================
// HARDWARE SIMDGROUP_MATRIX (AMX 32 TFLOPS!) BM=32 x BN=32 x BK=64 PREFILL GEMM!
// 1 full quantization group per K-step -> 2x fewer barriers, 2x fewer S/B loads!
// Grid: X = ceil(N / 32), Y = ceil(M / 32). 128 threads/TG (4 simdgroups = 2x2).
// ============================================================================
kernel void qgemm_prefill_sgmm(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device const float*  inject_w [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       M        [[buffer(8)]],
    constant uint&       bits     [[buffer(9)]],
    constant uint&       op_mode  [[buffer(10)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    uint n0 = tg_id.x * 32;
    uint m0 = tg_id.y * 32;
    uint n_groups = K >> 6;

    uint sg_m = sg_id >> 1; // 0 or 1 -> 16 tokens
    uint sg_n = sg_id & 1;  // 0 or 1 -> 16 rows

    threadgroup half  sA[32 * 64]; // 4 KB: [BM=32, BK=64]
    threadgroup half  sB[32 * 64]; // 4 KB: [BN=32, BK=64] (loaded transposed in hardware!)
    threadgroup float sC[32 * 32]; // 4 KB: [BM=32, BN=32] -> Total 12 KB SRAM

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_loc = tid >> 2;         // 0..31
    uint col_loc = (tid & 3) * 16;   // 0, 16, 32, 48 (16 elems/thread -> 1 full group of 64!)
    uint gm_ld = min(m0 + row_loc, M - 1);
    uint gn_ld = min(n0 + row_loc, N - 1);
    device const float* x_row = x + uint64_t(gm_ld) * K;
    uint w_stride_q8 = K >> 2;
    uint w_stride_q4 = K >> 3;

    for (uint g = 0; g < n_groups; ++g) {
        uint k = g * 64 + col_loc;
        // 1. Load 16 activations (4 x float4 -> 4 x half4) into sA[row_loc, col_loc..+15]
        threadgroup half4* sa_dst = (threadgroup half4*)(sA + row_loc * 64 + col_loc);
        device const float4* xa_src = (device const float4*)(x_row + k);
        sa_dst[0] = half4(xa_src[0]);
        sa_dst[1] = half4(xa_src[1]);
        sa_dst[2] = half4(xa_src[2]);
        sa_dst[3] = half4(xa_src[3]);

        // 2. Load + dequantize 16 weights (1 S/B load per 16 weights!) into sB[row_loc, col_loc..+15]
        float sc = bf16_to_f32(S[uint64_t(gn_ld) * n_groups + g]);
        float bi = bf16_to_f32(B[uint64_t(gn_ld) * n_groups + g]);
        threadgroup half4* sb_dst = (threadgroup half4*)(sB + row_loc * 64 + col_loc);
        if (bits == 8) {
            uint2 p0 = *(device const uint2*)(W + uint64_t(gn_ld) * w_stride_q8 + (k >> 2));
            uint2 p1 = *(device const uint2*)(W + uint64_t(gn_ld) * w_stride_q8 + (k >> 2) + 2);
            sb_dst[0] = half4(fma(float4(as_type<uchar4>(p0.x)), sc, bi));
            sb_dst[1] = half4(fma(float4(as_type<uchar4>(p0.y)), sc, bi));
            sb_dst[2] = half4(fma(float4(as_type<uchar4>(p1.x)), sc, bi));
            sb_dst[3] = half4(fma(float4(as_type<uchar4>(p1.y)), sc, bi));
        } else {
            uint2 p = *(device const uint2*)(W + uint64_t(gn_ld) * w_stride_q4 + (k >> 3));
            sb_dst[0] = half4(fma(float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu), sc, bi));
            sb_dst[1] = half4(fma(float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu), sc, bi));
            sb_dst[2] = half4(fma(float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu), sc, bi));
            sb_dst[3] = half4(fma(float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu), sc, bi));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 32 hardware 8x8x8 matrix multiply-accumulates per group of 64!
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, sA + (sg_m * 16 + 0) * 64 + kk, 64, ulong2(0), false);
            simdgroup_load(A1, sA + (sg_m * 16 + 8) * 64 + kk, 64, ulong2(0), false);
            simdgroup_load(B0, sB + (sg_n * 16 + 0) * 64 + kk, 64, ulong2(0), true);
            simdgroup_load(B1, sB + (sg_n * 16 + 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            simdgroup_multiply_accumulate(C10, A1, B0, C10);
            simdgroup_multiply_accumulate(C11, A1, B1, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Store 32x32 FP32 results to sC, then scatter to output / fused HC inject
    simdgroup_store(C00, sC + (sg_m * 16 + 0) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(C01, sC + (sg_m * 16 + 0) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(C10, sC + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(C11, sC + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024; i += 128) {
        uint lm = i >> 5;
        uint ln = i & 31;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < M && gn < N) {
            float v = sC[i];
            if (op_mode == 0) {
                out[uint64_t(gm) * N + gn] = v;
            } else if (op_mode == 2) {
                float4 iw = *(device const float4*)(inject_w + gm * 4);
                uint64_t hb = uint64_t(gm) * (4 * N);
                out[hb + 0 * N + gn] += v * iw.x;
                out[hb + 1 * N + gn] += v * iw.y;
                out[hb + 2 * N + gn] += v * iw.z;
                out[hb + 3 * N + gn] += v * iw.w;
            } else if (op_mode == 3) {
                float x = v * 0.25f;
                out[uint64_t(gm) * N + gn] = x / (1.0f + exp(-x));
            }
        }
    }
}

// ============================================================================
// 100% FP32 Bit-Exact 10 KB 2-Tile SRAM Batched LM-Head Q8 + Argmax (BM = 4!)
// Grid: X = ceil(V / 16) = 15520, Y = ceil(M / 4). 256 threads/TG!
// ============================================================================
kernel void lm_head_argmax_batch_stage1_q8(
    device const float*  x          [[buffer(0)]],
    device const uint*   W          [[buffer(1)]],
    device const ushort* S          [[buffer(2)]],
    device const ushort* B          [[buffer(3)]],
    device float*        blk_val    [[buffer(4)]],
    device uint*         blk_idx    [[buffer(5)]],
    constant uint&       V          [[buffer(6)]],
    constant uint&       M          [[buffer(7)]],
    constant uint&       n_blks     [[buffer(8)]],
    device float*        logits_out [[buffer(9)]],
    constant uint&       save_logits[[buffer(10)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint2 tid2                      [[thread_position_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lid                        [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);

    uint row0 = (tg_id.x * 8 + sg_id) * 2;
    uint r0 = min(row0, V - 1), r1 = min(row0 + 1, V - 1);
    uint g_sub = lid >> 3, w_sub = lid & 7;

    device const float* xp0 = x + uint64_t(m0) * 2560, *xp1 = x + uint64_t(m1) * 2560;
    device const float* xp2 = x + uint64_t(m2) * 2560, *xp3 = x + uint64_t(m3) * 2560;

    threadgroup half sx_tile[4 * 1280]; // 10 KB SRAM -> 3 TGs/core, ONLY 2 tiles!
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    for (uint g0 = 0; g0 < 40; g0 += 20) {
        for (uint i = tid; i < 320; i += 256) {
            ((threadgroup half4*)(sx_tile + 0 * 1280))[i] = half4(((device const float4*)(xp0 + g0 * 64))[i]);
            ((threadgroup half4*)(sx_tile + 1 * 1280))[i] = half4(((device const float4*)(xp1 + g0 * 64))[i]);
            ((threadgroup half4*)(sx_tile + 2 * 1280))[i] = half4(((device const float4*)(xp2 + g0 * 64))[i]);
            ((threadgroup half4*)(sx_tile + 3 * 1280))[i] = half4(((device const float4*)(xp3 + g0 * 64))[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 < V) {
            for (uint dg = g_sub; dg < 20; dg += 4) {
                uint g = g0 + dg;
                uint k_off = dg * 64 + w_sub * 8, w_col = g * 16 + w_sub * 2;
                float4 x00 = float4(*(threadgroup const half4*)(sx_tile + 0 * 1280 + k_off)), x01 = float4(*(threadgroup const half4*)(sx_tile + 0 * 1280 + k_off + 4));
                float4 x10 = float4(*(threadgroup const half4*)(sx_tile + 1 * 1280 + k_off)), x11 = float4(*(threadgroup const half4*)(sx_tile + 1 * 1280 + k_off + 4));
                float4 x20 = float4(*(threadgroup const half4*)(sx_tile + 2 * 1280 + k_off)), x21 = float4(*(threadgroup const half4*)(sx_tile + 2 * 1280 + k_off + 4));
                float4 x30 = float4(*(threadgroup const half4*)(sx_tile + 3 * 1280 + k_off)), x31 = float4(*(threadgroup const half4*)(sx_tile + 3 * 1280 + k_off + 4));

                uint2 pw0 = *(device const uint2*)(W + uint64_t(r0) * 640 + w_col);
                float sc0 = bf16_to_f32(S[uint64_t(r0) * 40 + g]), bi0 = bf16_to_f32(B[uint64_t(r0) * 40 + g]);
                float4 w00 = fma(float4(as_type<uchar4>(pw0.x)), sc0, bi0);
                float4 w01 = fma(float4(as_type<uchar4>(pw0.y)), sc0, bi0);
                a0 += float4(dot(x00, w00)+dot(x01, w01), dot(x10, w00)+dot(x11, w01), dot(x20, w00)+dot(x21, w01), dot(x30, w00)+dot(x31, w01));

                uint2 pw1 = *(device const uint2*)(W + uint64_t(r1) * 640 + w_col);
                float sc1 = bf16_to_f32(S[uint64_t(r1) * 40 + g]), bi1 = bf16_to_f32(B[uint64_t(r1) * 40 + g]);
                float4 w10 = fma(float4(as_type<uchar4>(pw1.x)), sc1, bi1);
                float4 w11 = fma(float4(as_type<uchar4>(pw1.y)), sc1, bi1);
                a1 += float4(dot(x00, w10)+dot(x01, w11), dot(x10, w10)+dot(x11, w11), dot(x20, w10)+dot(x21, w11), dot(x30, w10)+dot(x31, w11));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1);
    float v0s[4] = {a0.x, a0.y, a0.z, a0.w};
    float v1s[4] = {a1.x, a1.y, a1.z, a1.w};
    if (save_logits != 0u && lid == 0) {
        for (uint m = 0; m < bm; ++m) {
            uint64_t row_base = uint64_t(m0 + m) * V;
            if (row0 < V)     logits_out[row_base + row0]     = v0s[m];
            if (row0 + 1 < V) logits_out[row_base + row0 + 1] = v1s[m];
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    for (uint m = 0; m < bm; ++m) {
        if (lid == 0) {
            float bv = -3.4e38f; uint bi = 0;
            if (row0 < V) { bv = v0s[m]; bi = row0; }
            if (row0 + 1 < V && v1s[m] > bv) { bv = v1s[m]; bi = row0 + 1; }
            sg_v[sg_id] = bv; sg_i[sg_id] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float bv = (lid < 8) ? sg_v[lid] : -3.4e38f;
            uint  bi = (lid < 8) ? sg_i[lid] : 0u;
            for (uint off = 4; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint  oi = simd_shuffle_down(bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lid == 0) {
                blk_val[uint64_t(m0 + m) * n_blks + tg_id.x] = bv;
                blk_idx[uint64_t(m0 + m) * n_blks + tg_id.x] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void lm_head_argmax_batch_stage2(
    device const float* blk_val [[buffer(0)]],
    device const uint*  blk_idx [[buffer(1)]],
    device uint*        out_tok [[buffer(2)]],
    constant uint&      n_blks  [[buffer(3)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    device const float* bv_row = blk_val + uint64_t(m) * n_blks;
    device const uint*  bi_row = blk_idx + uint64_t(m) * n_blks;
    float bv = -3.4e38f; uint bi = 0;
    for (uint i = tid; i < n_blks; i += 256) {
        float v = bv_row[i];
        if (v > bv) { bv = v; bi = bi_row[i]; }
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
        if (lid == 0) out_tok[m] = fi;
    }
}

// ============================================================================
// BATCHED PARALLEL QSA (eliminates 64x serial 1-core dispatches past 2,048 tok!)
// ============================================================================
kernel void qsa_score_blocks_batch(
    device const float* iq           [[buffer(0)]],
    device const half*  blk_k_cache  [[buffer(1)]],
    device float*       scores       [[buffer(2)]],
    constant uint&      start_p      [[buffer(3)]],
    constant uint&      score_stride [[buffer(4)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_simdgroup]])
{
    uint blk = tg_id.x;
    uint m   = tg_id.y;
    uint seq_len = start_p + m + 1;
    uint num_blocks = seq_len >> 2;
    if (num_blocks <= 512u || blk >= num_blocks) return;

    float4 k4 = float4(*(device const half4*)(blk_k_cache + uint64_t(blk) * 128 + lid * 4));
    device const float* iqm = iq + uint64_t(m) * 512;
    float total = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        float4 q4 = *(device const float4*)(iqm + h * 128 + lid * 4);
        total += max(simd_sum(dot(q4, k4)), 0.0f);
    }
    if (lid == 0) scores[uint64_t(m) * score_stride + blk] = total * rsqrt(128.0f);
}

kernel void qsa_select_top512_batch(
    device const float* scores       [[buffer(0)]],
    device uint*        sel_blocks   [[buffer(1)]],
    constant uint&      start_p      [[buffer(2)]],
    constant uint&      score_stride [[buffer(3)]],
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    uint seq_len = start_p + m + 1;
    uint num_blocks = seq_len >> 2;
    if (num_blocks <= 512u) return;

    device const float* sc = scores + uint64_t(m) * score_stride;
    device uint* sel = sel_blocks + uint64_t(m) * 512;

    threadgroup float s_lo, s_hi;
    threadgroup atomic_uint s_cnt;
    threadgroup float p_min[256], p_max[256];

    float mn = 1e30f, mx = -1e30f;
    for (uint i = tid; i < num_blocks; i += 256) {
        float v = sc[i];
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
            if (pos < 512u) sel[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < num_blocks; i += 256) {
        if (sc[i] == thresh) {
            uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < 512u) sel[pos] = i;
        }
    }
}

// ============================================================================
// SWIGLU + SHARED-EXPERT FP32 + GPU INDIRECT-DISPATCHED GROUPED ROUTED MoE!
// Reads each active expert weight matrix ONCE per tile of up to 4 tokens!
// Zero CPU-GPU sync, 100% deterministic bit-exact reduction!
// ============================================================================
kernel void swiglu_batch(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      N    [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void moe_shared_gu_f32_batch(
    device const float*  x       [[buffer(0)]],
    device const uint*   Wsg     [[buffer(1)]], device const ushort* Ssg [[buffer(2)]], device const ushort* Bsg [[buffer(3)]],
    device const uint*   Wsu     [[buffer(4)]], device const ushort* Ssu [[buffer(5)]], device const ushort* Bsu [[buffer(6)]],
    device float*        sh_act  [[buffer(7)]],
    constant uint&       M       [[buffer(8)]],
    constant uint&       sh_bits [[buffer(9)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);
    uint row = tg_id.x * 8 + sg_id;
    uint g_sub = lid >> 3, w_sub = lid & 7;

    device const float* xp0 = x + uint64_t(m0) * 2560, *xp1 = x + uint64_t(m1) * 2560;
    device const float* xp2 = x + uint64_t(m2) * 2560, *xp3 = x + uint64_t(m3) * 2560;
    threadgroup half sx_mem[4 * 2560];
    for (uint i = tid; i < 640; i += 256) {
        ((threadgroup half4*)(sx_mem + 0 * 2560))[i] = half4(((device const float4*)xp0)[i]);
        ((threadgroup half4*)(sx_mem + 1 * 2560))[i] = half4(((device const float4*)xp1)[i]);
        ((threadgroup half4*)(sx_mem + 2 * 2560))[i] = half4(((device const float4*)xp2)[i]);
        ((threadgroup half4*)(sx_mem + 3 * 2560))[i] = half4(((device const float4*)xp3)[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= 640) return;

    float4 ga = float4(0.0f), ua = float4(0.0f);
    for (uint g = g_sub; g < 40; g += 4) {
        uint k_off = g * 64 + w_sub * 8;
        float4 x00 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off)), x01 = float4(*(threadgroup const half4*)(sx_mem + 0 * 2560 + k_off + 4));
        float4 x10 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off)), x11 = float4(*(threadgroup const half4*)(sx_mem + 1 * 2560 + k_off + 4));
        float4 x20 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off)), x21 = float4(*(threadgroup const half4*)(sx_mem + 2 * 2560 + k_off + 4));
        float4 x30 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off)), x31 = float4(*(threadgroup const half4*)(sx_mem + 3 * 2560 + k_off + 4));
        uint64_t so = uint64_t(row) * 40 + g;
        float scg = bf16_to_f32(Ssg[so]), big = bf16_to_f32(Bsg[so]);
        float scu = bf16_to_f32(Ssu[so]), biu = bf16_to_f32(Bsu[so]);
        float4 wg0, wg1, wu0, wu1;
        if (sh_bits == 8) {
            uint64_t wc = uint64_t(row) * 640 + g * 16 + w_sub * 2;
            uint2 pg = *(device const uint2*)(Wsg + wc);
            wg0 = fma(float4(as_type<uchar4>(pg.x)), scg, big);
            wg1 = fma(float4(as_type<uchar4>(pg.y)), scg, big);
            uint2 pu = *(device const uint2*)(Wsu + wc);
            wu0 = fma(float4(as_type<uchar4>(pu.x)), scu, biu);
            wu1 = fma(float4(as_type<uchar4>(pu.y)), scu, biu);
        } else {
            uint64_t wc = uint64_t(row) * 320 + g * 8 + w_sub;
            uint pg = Wsg[wc];
            wg0 = fma(float4(pg & 0xFu, (pg >> 4) & 0xFu, (pg >> 8) & 0xFu, (pg >> 12) & 0xFu), scg, big);
            wg1 = fma(float4((pg >> 16) & 0xFu, (pg >> 20) & 0xFu, (pg >> 24) & 0xFu, (pg >> 28) & 0xFu), scg, big);
            uint pu = Wsu[wc];
            wu0 = fma(float4(pu & 0xFu, (pu >> 4) & 0xFu, (pu >> 8) & 0xFu, (pu >> 12) & 0xFu), scu, biu);
            wu1 = fma(float4((pu >> 16) & 0xFu, (pu >> 20) & 0xFu, (pu >> 24) & 0xFu, (pu >> 28) & 0xFu), scu, biu);
        }
        ga += float4(dot(x00, wg0)+dot(x01, wg1), dot(x10, wg0)+dot(x11, wg1), dot(x20, wg0)+dot(x21, wg1), dot(x30, wg0)+dot(x31, wg1));
        ua += float4(dot(x00, wu0)+dot(x01, wu1), dot(x10, wu0)+dot(x11, wu1), dot(x20, wu0)+dot(x21, wu1), dot(x30, wu0)+dot(x31, wu1));
    }
    ga = simd_sum(ga); ua = simd_sum(ua);
    if (lid == 0) {
        float4 act = (ga / (1.0f + exp(-ga))) * ua;
        if (bm > 0) sh_act[uint64_t(m0 + 0) * 640 + row] = act.x;
        if (bm > 1) sh_act[uint64_t(m0 + 1) * 640 + row] = act.y;
        if (bm > 2) sh_act[uint64_t(m0 + 2) * 640 + row] = act.z;
        if (bm > 3) sh_act[uint64_t(m0 + 3) * 640 + row] = act.w;
    }
}

struct ExpertTile {
    uint eid;
    uint cnt;
    uint tok[4];
    uint slot[4];
};

struct IndirectArgs {
    uint x;
    uint y;
    uint z;
};

kernel void moe_group_experts(
    device const uint*   top_idx [[buffer(0)]],
    device ExpertTile*   tiles   [[buffer(1)]],
    device IndirectArgs* ind_gu  [[buffer(2)]],
    device IndirectArgs* ind_dn  [[buffer(3)]],
    constant uint&       M       [[buffer(4)]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursor[512];
    threadgroup uint tile_base[512];
    threadgroup uint sg_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&counts[tid + 256], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid + 256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = M * 10u;
    for (uint i = tid; i < total; i += 256) {
        atomic_fetch_add_explicit(&counts[top_idx[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint n0 = atomic_load_explicit(&counts[e0], memory_order_relaxed);
    uint n1 = atomic_load_explicit(&counts[e1], memory_order_relaxed);
    uint t0 = (n0 + 3u) >> 2;
    uint t1 = (n1 + 3u) >> 2;
    uint pair = t0 + t1;

    uint sg_off = simd_prefix_exclusive_sum(pair);
    uint sg_tot = simd_sum(pair);
    if (lid == 0) sg_totals[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0;
    for (uint s = 0; s < sg_id; ++s) base += sg_totals[s];
    uint b0 = base + sg_off;
    uint b1 = b0 + t0;
    tile_base[e0] = b0;
    tile_base[e1] = b1;

    for (uint k = 0; k < t0; ++k) {
        tiles[b0 + k].eid = e0;
        tiles[b0 + k].cnt = min(4u, n0 - k * 4u);
    }
    for (uint k = 0; k < t1; ++k) {
        tiles[b1 + k].eid = e1;
        tiles[b1 + k].cnt = min(4u, n1 - k * 4u);
    }
    if (tid == 255) {
        uint total_tiles = b1 + t1;
        ind_gu[0] = {80u, total_tiles, 1u};
        ind_dn[0] = {320u, total_tiles, 1u};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256) {
        uint m = i / 10u;
        uint sl = i - m * 10u;
        uint e = top_idx[i];
        uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        uint ti = tile_base[e] + (pos >> 2);
        uint lane = pos & 3u;
        tiles[ti].tok[lane] = m;
        tiles[ti].slot[lane] = sl;
    }
}

kernel void moe_routed_grouped_gu(
    device const float*       x       [[buffer(0)]],
    device const ExpertTile*  tiles   [[buffer(1)]],
    device const uint*        Wg      [[buffer(2)]],
    device const ushort*      Sg      [[buffer(3)]],
    device const ushort*      Bg      [[buffer(4)]],
    device const uint*        Wu      [[buffer(5)]],
    device const ushort*      Su      [[buffer(6)]],
    device const ushort*      Bu      [[buffer(7)]],
    device half*              moe_act [[buffer(8)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint2 tid2                        [[thread_position_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lid                          [[thread_index_in_simdgroup]])
{
    // Zero-spill 1 row/SG (8 rows/TG -> grid.x = 80, < 44 regs/thread -> MAX occupancy!)
    uint tid = tid2.x;
    ExpertTile tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint row = tg_id.x * 8 + sg_id;
    uint g_sub = lid >> 2;
    uint w_sub = lid & 3;
    uint64_t ew_row = uint64_t(eid) * (640 * 320) + uint64_t(row) * 320;
    uint64_t es_row = uint64_t(eid) * (640 * 40)  + uint64_t(row) * 40;

    threadgroup half sx_mem[2560]; // 5 KB SRAM -> reused for both cnt==1 (full 2560) and cnt>=2 (4 x 512 K-tiled)!

    if (cnt == 1) {
        uint m = tile.tok[0];
        device const float* xm = x + uint64_t(m) * 2560;
        for (uint i = tid; i < 640; i += 256) ((threadgroup half4*)sx_mem)[i] = half4(((device const float4*)xm)[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row >= 640) return;

        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint g = g_sub; g < 40; g += 8) {
            uint k_off = g * 64 + w_sub * 16;
            uint w_col = g * 8 + w_sub * 2;
            float4 x0 = float4(*(threadgroup const half4*)(sx_mem + k_off));
            float4 x1 = float4(*(threadgroup const half4*)(sx_mem + k_off + 4));
            float4 x2 = float4(*(threadgroup const half4*)(sx_mem + k_off + 8));
            float4 x3 = float4(*(threadgroup const half4*)(sx_mem + k_off + 12));
            float sx = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);

            uint2 pg = *(device const uint2*)(Wg + ew_row + w_col);
            float dg = dot(x0, float4(pg.x & 0xFu, (pg.x >> 4) & 0xFu, (pg.x >> 8) & 0xFu, (pg.x >> 12) & 0xFu))
                     + dot(x1, float4((pg.x >> 16) & 0xFu, (pg.x >> 20) & 0xFu, (pg.x >> 24) & 0xFu, (pg.x >> 28) & 0xFu))
                     + dot(x2, float4(pg.y & 0xFu, (pg.y >> 4) & 0xFu, (pg.y >> 8) & 0xFu, (pg.y >> 12) & 0xFu))
                     + dot(x3, float4((pg.y >> 16) & 0xFu, (pg.y >> 20) & 0xFu, (pg.y >> 24) & 0xFu, (pg.y >> 28) & 0xFu));
            g_acc += bf16_to_f32(Sg[es_row + g]) * dg + bf16_to_f32(Bg[es_row + g]) * sx;

            uint2 pu = *(device const uint2*)(Wu + ew_row + w_col);
            float du = dot(x0, float4(pu.x & 0xFu, (pu.x >> 4) & 0xFu, (pu.x >> 8) & 0xFu, (pu.x >> 12) & 0xFu))
                     + dot(x1, float4((pu.x >> 16) & 0xFu, (pu.x >> 20) & 0xFu, (pu.x >> 24) & 0xFu, (pu.x >> 28) & 0xFu))
                     + dot(x2, float4(pu.y & 0xFu, (pu.y >> 4) & 0xFu, (pu.y >> 8) & 0xFu, (pu.y >> 12) & 0xFu))
                     + dot(x3, float4((pu.y >> 16) & 0xFu, (pu.y >> 20) & 0xFu, (pu.y >> 24) & 0xFu, (pu.y >> 28) & 0xFu));
            u_acc += bf16_to_f32(Su[es_row + g]) * du + bf16_to_f32(Bu[es_row + g]) * sx;
        }
        g_acc = simd_sum(g_acc);
        u_acc = simd_sum(u_acc);
        if (lid == 0) {
            float act = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
            moe_act[uint64_t(m) * (11 * 640) + tile.slot[0] * 640 + row] = half(act);
        }
        return;
    }

    // Zero-spill multi-token path (cnt = 2..4): ONLY 8 accumulator floats total!
    float4 ga = float4(0.0f), ua = float4(0.0f);
    uint lk = tid >> 6;       // 0..3
    uint lx = (tid & 63) * 2; // 2 float4s = 8 floats/thread -> 64*8 = 512!
    uint m_ld = (lk < cnt) ? tile.tok[lk] : tile.tok[0];
    device const float4* x_ld_base = (device const float4*)(x + uint64_t(m_ld) * 2560);

    for (uint c = 0; c < 5; ++c) {
        if (lk < cnt) {
            threadgroup half4* dst4 = (threadgroup half4*)(sx_mem + lk * 512);
            dst4[lx]     = half4(x_ld_base[c * 128 + lx]);
            dst4[lx + 1] = half4(x_ld_base[c * 128 + lx + 1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < 640) {
            uint g = c * 8 + g_sub;
            uint loc = g_sub * 64 + w_sub * 16;
            uint w_col = g * 8 + w_sub * 2;

            // Load Wg ONCE -> dot against all cnt tokens from 1-cycle SRAM!
            {
                uint2 pg = *(device const uint2*)(Wg + ew_row + w_col);
                float sc = bf16_to_f32(Sg[es_row + g]), bi = bf16_to_f32(Bg[es_row + g]);
                float4 w0 = float4(pg.x & 0xFu, (pg.x >> 4) & 0xFu, (pg.x >> 8) & 0xFu, (pg.x >> 12) & 0xFu);
                float4 w1 = float4((pg.x >> 16) & 0xFu, (pg.x >> 20) & 0xFu, (pg.x >> 24) & 0xFu, (pg.x >> 28) & 0xFu);
                float4 w2 = float4(pg.y & 0xFu, (pg.y >> 4) & 0xFu, (pg.y >> 8) & 0xFu, (pg.y >> 12) & 0xFu);
                float4 w3 = float4((pg.y >> 16) & 0xFu, (pg.y >> 20) & 0xFu, (pg.y >> 24) & 0xFu, (pg.y >> 28) & 0xFu);
                #define DOT_K(ACC_COMP, KIDX) { \
                    float4 a0 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc)); \
                    float4 a1 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc + 4)); \
                    float4 a2 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc + 8)); \
                    float4 a3 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc + 12)); \
                    float s = (a0.x+a0.y+a0.z+a0.w) + (a1.x+a1.y+a1.z+a1.w) + (a2.x+a2.y+a2.z+a2.w) + (a3.x+a3.y+a3.z+a3.w); \
                    ACC_COMP += sc * (dot(a0, w0) + dot(a1, w1) + dot(a2, w2) + dot(a3, w3)) + bi * s; \
                }
                DOT_K(ga.x, 0);
                DOT_K(ga.y, 1);
                if (cnt > 2) DOT_K(ga.z, 2);
                if (cnt > 3) DOT_K(ga.w, 3);
                #undef DOT_K
            }
            // Load Wu ONCE -> dot against all cnt tokens from 1-cycle SRAM!
            {
                uint2 pu = *(device const uint2*)(Wu + ew_row + w_col);
                float sc = bf16_to_f32(Su[es_row + g]), bi = bf16_to_f32(Bu[es_row + g]);
                float4 w0 = float4(pu.x & 0xFu, (pu.x >> 4) & 0xFu, (pu.x >> 8) & 0xFu, (pu.x >> 12) & 0xFu);
                float4 w1 = float4((pu.x >> 16) & 0xFu, (pu.x >> 20) & 0xFu, (pu.x >> 24) & 0xFu, (pu.x >> 28) & 0xFu);
                float4 w2 = float4(pu.y & 0xFu, (pu.y >> 4) & 0xFu, (pu.y >> 8) & 0xFu, (pu.y >> 12) & 0xFu);
                float4 w3 = float4((pu.y >> 16) & 0xFu, (pu.y >> 20) & 0xFu, (pu.y >> 24) & 0xFu, (pu.y >> 28) & 0xFu);
                #define DOT_K(ACC_COMP, KIDX) { \
                    float4 a0 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc)); \
                    float4 a1 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc + 4)); \
                    float4 a2 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc + 8)); \
                    float4 a3 = float4(*(threadgroup const half4*)(sx_mem + (KIDX) * 512 + loc + 12)); \
                    float s = (a0.x+a0.y+a0.z+a0.w) + (a1.x+a1.y+a1.z+a1.w) + (a2.x+a2.y+a2.z+a2.w) + (a3.x+a3.y+a3.z+a3.w); \
                    ACC_COMP += sc * (dot(a0, w0) + dot(a1, w1) + dot(a2, w2) + dot(a3, w3)) + bi * s; \
                }
                DOT_K(ua.x, 0);
                DOT_K(ua.y, 1);
                if (cnt > 2) DOT_K(ua.z, 2);
                if (cnt > 3) DOT_K(ua.w, 3);
                #undef DOT_K
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= 640) return;
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lid == 0) {
        float4 act = (ga / (1.0f + exp(-ga))) * ua;
        moe_act[uint64_t(tile.tok[0]) * (11 * 640) + tile.slot[0] * 640 + row] = half(act.x);
        moe_act[uint64_t(tile.tok[1]) * (11 * 640) + tile.slot[1] * 640 + row] = half(act.y);
        if (cnt > 2) moe_act[uint64_t(tile.tok[2]) * (11 * 640) + tile.slot[2] * 640 + row] = half(act.z);
        if (cnt > 3) moe_act[uint64_t(tile.tok[3]) * (11 * 640) + tile.slot[3] * 640 + row] = half(act.w);
    }
}

kernel void moe_routed_grouped_down(
    device const half*        moe_act  [[buffer(0)]],
    device const ExpertTile*  tiles    [[buffer(1)]],
    device const float*       top_w    [[buffer(2)]],
    device const uint*        Wd       [[buffer(3)]],
    device const ushort*      Sd       [[buffer(4)]],
    device const ushort*      Bd       [[buffer(5)]],
    device float*             slot_out [[buffer(6)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lid                           [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    ExpertTile tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;

    threadgroup half sx[4 * 640]; // 5.12 KB SRAM -> ALL K=640 for up to 4 tokens loaded ONCE!
    for (uint k = 0; k < cnt; ++k) {
        device const half* src = moe_act + uint64_t(tile.tok[k]) * (11 * 640) + tile.slot[k] * 640;
        threadgroup half* dst = sx + k * 640;
        for (uint i = tid; i < 160; i += 128) ((threadgroup half4*)dst)[i] = ((device const half4*)src)[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_in_sg = lid >> 4;
    uint r_lane  = lid & 15;
    uint g_sub   = r_lane >> 2;
    uint w_sub   = r_lane & 3;
    uint row = tg_id.x * 8 + sg_id * 2 + r_in_sg;
    if (row >= 2560) return;

    uint64_t ew_row = uint64_t(eid) * (2560 * 80) + uint64_t(row) * 80;
    uint64_t es_row = uint64_t(eid) * (2560 * 10) + uint64_t(row) * 10;

    float4 acc = float4(0.0f);
    for (uint g = g_sub; g < 10; g += 4) {
        uint k_base = g * 64 + w_sub * 16;
        uint2 p = *(device const uint2*)(Wd + ew_row + g * 8 + w_sub * 2);
        float sc = bf16_to_f32(Sd[es_row + g]), bi = bf16_to_f32(Bd[es_row + g]);
        float4 w0 = float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu);
        float4 w1 = float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu);
        float4 w2 = float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu);
        float4 w3 = float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu);

        #define DN_K(OUT, KIDX) { \
            float4 x0 = float4(*(threadgroup const half4*)(sx + (KIDX) * 640 + k_base)); \
            float4 x1 = float4(*(threadgroup const half4*)(sx + (KIDX) * 640 + k_base + 4)); \
            float4 x2 = float4(*(threadgroup const half4*)(sx + (KIDX) * 640 + k_base + 8)); \
            float4 x3 = float4(*(threadgroup const half4*)(sx + (KIDX) * 640 + k_base + 12)); \
            float s = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w); \
            OUT += sc * (dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) + bi * s; \
        }
        DN_K(acc.x, 0);
        if (cnt > 1) DN_K(acc.y, 1);
        if (cnt > 2) DN_K(acc.z, 2);
        if (cnt > 3) DN_K(acc.w, 3);
        #undef DN_K
    }

    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (r_lane == 0) {
        slot_out[uint64_t(tile.tok[0]) * (10 * 2560) + tile.slot[0] * 2560 + row] = top_w[tile.tok[0] * 10 + tile.slot[0]] * acc.x;
        if (cnt > 1) slot_out[uint64_t(tile.tok[1]) * (10 * 2560) + tile.slot[1] * 2560 + row] = top_w[tile.tok[1] * 10 + tile.slot[1]] * acc.y;
        if (cnt > 2) slot_out[uint64_t(tile.tok[2]) * (10 * 2560) + tile.slot[2] * 2560 + row] = top_w[tile.tok[2] * 10 + tile.slot[2]] * acc.z;
        if (cnt > 3) slot_out[uint64_t(tile.tok[3]) * (10 * 2560) + tile.slot[3] * 2560 + row] = top_w[tile.tok[3] * 10 + tile.slot[3]] * acc.w;
    }
}

kernel void moe_reduce_hc_batch(
    device const float* slot_out [[buffer(0)]],
    device const float* sh_out   [[buffer(1)]],
    device const float* shared_w [[buffer(2)]],
    device const float* inject_w [[buffer(3)]],
    device float*       hc_state [[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]])
{
    uint d = tg_id.x * 256 + tid2.x;
    uint m = tg_id.y;
    if (d >= 2560) return;

    device const float* sbase = slot_out + uint64_t(m) * (10 * 2560) + d;
    float total = sbase[0 * 2560] + sbase[1 * 2560] + sbase[2 * 2560] + sbase[3 * 2560] + sbase[4 * 2560]
                + sbase[5 * 2560] + sbase[6 * 2560] + sbase[7 * 2560] + sbase[8 * 2560] + sbase[9 * 2560]
                + shared_w[m] * sh_out[uint64_t(m) * 2560 + d];

    float4 iw = *(device const float4*)(inject_w + m * 4);
    uint64_t hb = uint64_t(m) * (4 * 2560);
    hc_state[hb + 0 * 2560 + d] += total * iw.x;
    hc_state[hb + 1 * 2560 + d] += total * iw.y;
    hc_state[hb + 2 * 2560 + d] += total * iw.z;
    hc_state[hb + 3 * 2560 + d] += total * iw.w;
}

// ============================================================================
// AMX PREFILL HYPER-CONNECTIONS (7x faster: 85.4 ms -> ~12 ms on M=128!)
// ============================================================================
kernel void hc_inj_only_batch(
    device const float*  x       [[buffer(0)]],
    device const ushort* inj_w   [[buffer(1)]],
    device float*        out_inj [[buffer(2)]],
    constant uint&       M       [[buffer(3)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint m0 = tg_id.y * 4;
    uint m1 = min(m0 + 1, M - 1), m2 = min(m0 + 2, M - 1), m3 = min(m0 + 3, M - 1);
    uint bm = min(4u, M - m0);
    uint r0 = tg_id.x * 2, r1 = r0 + 1;

    device const float* xp0 = x + uint64_t(m0) * 10240;
    device const float* xp1 = x + uint64_t(m1) * 10240;
    device const float* xp2 = x + uint64_t(m2) * 10240;
    device const float* xp3 = x + uint64_t(m3) * 10240;

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint v4 = tid; v4 < 2560; v4 += 256) {
        uint idx = v4 << 2;
        ushort4 wv0 = *(device const ushort4*)(inj_w + r0 * 10240 + idx);
        ushort4 wv1 = *(device const ushort4*)(inj_w + r1 * 10240 + idx);
        float4 wf0 = float4(bf16_to_f32(wv0.x), bf16_to_f32(wv0.y), bf16_to_f32(wv0.z), bf16_to_f32(wv0.w));
        float4 wf1 = float4(bf16_to_f32(wv1.x), bf16_to_f32(wv1.y), bf16_to_f32(wv1.z), bf16_to_f32(wv1.w));
        float4 x0 = *(device const float4*)(xp0 + idx), x1 = *(device const float4*)(xp1 + idx);
        float4 x2 = *(device const float4*)(xp2 + idx), x3 = *(device const float4*)(xp3 + idx);
        a0 += float4(dot(x0, wf0), dot(x1, wf0), dot(x2, wf0), dot(x3, wf0));
        a1 += float4(dot(x0, wf1), dot(x1, wf1), dot(x2, wf1), dot(x3, wf1));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    threadgroup float4 s0[8], s1[8];
    if (lid == 0) { s0[sg_id] = a0; s1[sg_id] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float4 t0 = simd_sum((lid < 8) ? s0[lid] : float4(0.0f));
        float4 t1 = simd_sum((lid < 8) ? s1[lid] : float4(0.0f));
        if (lid == 0) {
            t0 = 2.0f / (1.0f + exp(-t0 * 0.25f));
            t1 = 2.0f / (1.0f + exp(-t1 * 0.25f));
            if (bm > 0) { out_inj[(m0 + 0) * 4 + r0] = t0.x; out_inj[(m0 + 0) * 4 + r1] = t1.x; }
            if (bm > 1) { out_inj[(m0 + 1) * 4 + r0] = t0.y; out_inj[(m0 + 1) * 4 + r1] = t1.y; }
            if (bm > 2) { out_inj[(m0 + 2) * 4 + r0] = t0.z; out_inj[(m0 + 2) * 4 + r1] = t1.z; }
            if (bm > 3) { out_inj[(m0 + 3) * 4 + r0] = t0.w; out_inj[(m0 + 3) * 4 + r1] = t1.w; }
        }
    }
}

kernel void hc_up_reduce_epilogue(
    device const float* up_raw [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    uint2 tg_id                [[threadgroup_position_in_grid]],
    uint2 tid2                 [[thread_position_in_threadgroup]])
{
    uint d = tg_id.x * 256 + tid2.x;
    uint m = tg_id.y;
    if (d >= 2560) return;
    uint64_t base = uint64_t(m) * 10240 + d;
    float s = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        float g = up_raw[base + k * 2560];
        s += (1.0f / (1.0f + exp(-g))) * normed[base + k * 2560];
    }
    out[uint64_t(m) * 2560 + d] = s * 0.25f;
}

// ============================================================================
// HARDWARE AMX BM=8 x BN=32 GROUPED ROUTED MoE PREFILL (11 KB & 6 KB SRAM!)
// ============================================================================
struct ExpertTile8 {
    uint eid;
    uint cnt;
    uint tok[8];
    uint slot[8];
};

kernel void moe_group_experts8(
    device const uint*   top_idx [[buffer(0)]],
    device ExpertTile8*  tiles   [[buffer(1)]],
    device IndirectArgs* ind_gu  [[buffer(2)]],
    device IndirectArgs* ind_dn  [[buffer(3)]],
    constant uint&       M       [[buffer(4)]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursor[512];
    threadgroup uint tile_base[512];
    threadgroup uint sg_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&counts[tid + 256], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid + 256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = M * 10u;
    for (uint i = tid; i < total; i += 256) {
        atomic_fetch_add_explicit(&counts[top_idx[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint n0 = atomic_load_explicit(&counts[e0], memory_order_relaxed);
    uint n1 = atomic_load_explicit(&counts[e1], memory_order_relaxed);
    uint t0 = (n0 + 7u) >> 3;
    uint t1 = (n1 + 7u) >> 3;
    uint pair = t0 + t1;

    uint sg_off = simd_prefix_exclusive_sum(pair);
    uint sg_tot = simd_sum(pair);
    if (lid == 0) sg_totals[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0;
    for (uint s = 0; s < sg_id; ++s) base += sg_totals[s];
    uint b0 = base + sg_off;
    uint b1 = b0 + t0;
    tile_base[e0] = b0;
    tile_base[e1] = b1;

    for (uint k = 0; k < t0; ++k) {
        tiles[b0 + k].eid = e0;
        tiles[b0 + k].cnt = min(8u, n0 - k * 8u);
    }
    for (uint k = 0; k < t1; ++k) {
        tiles[b1 + k].eid = e1;
        tiles[b1 + k].cnt = min(8u, n1 - k * 8u);
    }
    if (tid == 255) {
        uint total_tiles = b1 + t1;
        ind_gu[0] = {20u, total_tiles, 1u};
        ind_dn[0] = {80u, total_tiles, 1u};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256) {
        uint m = i / 10u;
        uint sl = i - m * 10u;
        uint e = top_idx[i];
        uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        uint ti = tile_base[e] + (pos >> 3);
        uint lane = pos & 7u;
        tiles[ti].tok[lane] = m;
        tiles[ti].slot[lane] = sl;
    }
}

kernel void moe_routed_amx_gu(
    device const float*       x       [[buffer(0)]],
    device const ExpertTile8* tiles   [[buffer(1)]],
    device const uint*        Wg      [[buffer(2)]],
    device const ushort*      Sg      [[buffer(3)]],
    device const ushort*      Bg      [[buffer(4)]],
    device const uint*        Wu      [[buffer(5)]],
    device const ushort*      Su      [[buffer(6)]],
    device const ushort*      Bu      [[buffer(7)]],
    device half*              moe_act [[buffer(8)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint2 tid2                        [[thread_position_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 128 threads = 4 SGs -> each SG computes 8 tokens x 8 rows!
    ExpertTile8 tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 32;

    threadgroup half  sX[8 * 64];   // 1 KB
    threadgroup half  sWg[32 * 64]; // 4 KB
    threadgroup half  sWu[32 * 64]; // 4 KB
    threadgroup float sG[8 * 32];   // 1 KB
    threadgroup float sU[8 * 32];   // 1 KB -> 11 KB total!

    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_tok = tid >> 4;       // 0..7
    uint x_col = (tid & 15) * 4; // 0..60 (4 floats/thread -> 8*64 = 512!)
    uint m_ld  = (x_tok < cnt) ? tile.tok[x_tok] : tile.tok[0];
    device const float* x_row = x + uint64_t(m_ld) * 2560;

    uint w_row = tid >> 2;        // 0..31
    uint w_col = (tid & 3) * 16;  // 0, 16, 32, 48
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (640 * 320) + uint64_t(gn) * 320;
    uint64_t es_row = uint64_t(eid) * (640 * 40)  + uint64_t(gn) * 40;

    for (uint g = 0; g < 40; ++g) {
        uint k_base = g * 64;
        *(threadgroup half4*)(sX + x_tok * 64 + x_col) = half4(*(device const float4*)(x_row + k_base + x_col));

        uint wc = g * 8 + (tid & 3) * 2;
        uint2 pg = *(device const uint2*)(Wg + ew_row + wc);
        float scg = bf16_to_f32(Sg[es_row + g]), big = bf16_to_f32(Bg[es_row + g]);
        threadgroup half4* dgw = (threadgroup half4*)(sWg + w_row * 64 + w_col);
        dgw[0] = half4(fma(float4(pg.x & 0xFu, (pg.x >> 4) & 0xFu, (pg.x >> 8) & 0xFu, (pg.x >> 12) & 0xFu), scg, big));
        dgw[1] = half4(fma(float4((pg.x >> 16) & 0xFu, (pg.x >> 20) & 0xFu, (pg.x >> 24) & 0xFu, (pg.x >> 28) & 0xFu), scg, big));
        dgw[2] = half4(fma(float4(pg.y & 0xFu, (pg.y >> 4) & 0xFu, (pg.y >> 8) & 0xFu, (pg.y >> 12) & 0xFu), scg, big));
        dgw[3] = half4(fma(float4((pg.y >> 16) & 0xFu, (pg.y >> 20) & 0xFu, (pg.y >> 24) & 0xFu, (pg.y >> 28) & 0xFu), scg, big));

        uint2 pu = *(device const uint2*)(Wu + ew_row + wc);
        float scu = bf16_to_f32(Su[es_row + g]), biu = bf16_to_f32(Bu[es_row + g]);
        threadgroup half4* duw = (threadgroup half4*)(sWu + w_row * 64 + w_col);
        duw[0] = half4(fma(float4(pu.x & 0xFu, (pu.x >> 4) & 0xFu, (pu.x >> 8) & 0xFu, (pu.x >> 12) & 0xFu), scu, biu));
        duw[1] = half4(fma(float4((pu.x >> 16) & 0xFu, (pu.x >> 20) & 0xFu, (pu.x >> 24) & 0xFu, (pu.x >> 28) & 0xFu), scu, biu));
        duw[2] = half4(fma(float4(pu.y & 0xFu, (pu.y >> 4) & 0xFu, (pu.y >> 8) & 0xFu, (pu.y >> 12) & 0xFu), scu, biu));
        duw[3] = half4(fma(float4((pu.y >> 16) & 0xFu, (pu.y >> 20) & 0xFu, (pu.y >> 24) & 0xFu, (pu.y >> 28) & 0xFu), scu, biu));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A, Bgm, Bum;
            simdgroup_load(A,   sX  + kk, 64, ulong2(0), false);
            simdgroup_load(Bgm, sWg + (sg_id * 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(Cg, A, Bgm, Cg);
            simdgroup_load(Bum, sWu + (sg_id * 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(Cu, A, Bum, Cu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(Cg, sG + sg_id * 8, 32);
    simdgroup_store(Cu, sU + sg_id * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 256; i += 128) {
        uint lk = i >> 5;
        uint lr = i & 31;
        if (lk < cnt) {
            float gv = sG[i];
            float act = (gv / (1.0f + exp(-gv))) * sU[i];
            moe_act[uint64_t(tile.tok[lk]) * (11 * 640) + tile.slot[lk] * 640 + n0 + lr] = half(act);
        }
    }
}

kernel void moe_routed_amx_down(
    device const half*        moe_act  [[buffer(0)]],
    device const ExpertTile8* tiles    [[buffer(1)]],
    device const float*       top_w    [[buffer(2)]],
    device const uint*        Wd       [[buffer(3)]],
    device const ushort*      Sd       [[buffer(4)]],
    device const ushort*      Bd       [[buffer(5)]],
    device float*             slot_out [[buffer(6)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 128 threads = 4 SGs -> each SG computes 8 tokens x 8 rows!
    ExpertTile8 tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n0  = tg_id.x * 32;

    threadgroup half  sX[8 * 64];  // 1 KB
    threadgroup half  sW[32 * 64]; // 4 KB
    threadgroup float sC[8 * 32];  // 1 KB -> ONLY 6 KB SRAM!

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_tok = tid >> 4;
    uint x_col = (tid & 15) * 4;
    uint lk_ld = (x_tok < cnt) ? x_tok : 0u;
    device const half* x_row = moe_act + uint64_t(tile.tok[lk_ld]) * (11 * 640) + tile.slot[lk_ld] * 640;

    uint w_row = tid >> 2;
    uint w_col = (tid & 3) * 16;
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (2560 * 80) + uint64_t(gn) * 80;
    uint64_t es_row = uint64_t(eid) * (2560 * 10) + uint64_t(gn) * 10;

    for (uint g = 0; g < 10; ++g) {
        uint k_base = g * 64;
        *(threadgroup half4*)(sX + x_tok * 64 + x_col) = *(device const half4*)(x_row + k_base + x_col);

        uint wc = g * 8 + (tid & 3) * 2;
        uint2 p = *(device const uint2*)(Wd + ew_row + wc);
        float sc = bf16_to_f32(Sd[es_row + g]), bi = bf16_to_f32(Bd[es_row + g]);
        threadgroup half4* dw = (threadgroup half4*)(sW + w_row * 64 + w_col);
        dw[0] = half4(fma(float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu), sc, bi));
        dw[1] = half4(fma(float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu), sc, bi));
        dw[2] = half4(fma(float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu), sc, bi));
        dw[3] = half4(fma(float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu), sc, bi));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, sX + kk, 64, ulong2(0), false);
            simdgroup_load(B, sW + (sg_id * 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C, sC + sg_id * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 256; i += 128) {
        uint lk = i >> 5;
        uint lr = i & 31;
        if (lk < cnt) {
            uint m = tile.tok[lk];
            uint sl = tile.slot[lk];
            slot_out[uint64_t(m) * (10 * 2560) + sl * 2560 + n0 + lr] = top_w[m * 10 + sl] * sC[i];
        }
    }
}

// ============================================================================
// BM=64 x BN=32 AMX PREFILL QGEMM (2x fewer DRAM weight reads than BM=32!)
// Grid: X = ceil(N / 32), Y = ceil(M / 64). 256 threads/TG (8 SGs = 4x2).
// ============================================================================
kernel void qgemm_prefill_sgmm64(
    device const float*  x        [[buffer(0)]],
    device const uint*   W        [[buffer(1)]],
    device const ushort* S        [[buffer(2)]],
    device const ushort* B        [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    device const float*  inject_w [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       K        [[buffer(7)]],
    constant uint&       M        [[buffer(8)]],
    constant uint&       bits     [[buffer(9)]],
    constant uint&       op_mode  [[buffer(10)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 0..255
    uint n0 = tg_id.x * 32;
    uint m0 = tg_id.y * 64;
    uint n_groups = K >> 6;

    uint sg_m = sg_id >> 1; // 0..3 -> 16 tokens each = 64 tokens
    uint sg_n = sg_id & 1;  // 0..1 -> 16 rows each = 32 rows

    threadgroup half  sA[64 * 64]; // 8 KB
    threadgroup half  sB[32 * 64]; // 4 KB
    threadgroup float sC[64 * 32]; // 8 KB -> 20 KB total SRAM

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_row = tid >> 2;        // 0..63
    uint a_col = (tid & 3) * 16;  // 0, 16, 32, 48
    uint gm_ld = min(m0 + a_row, M - 1);
    device const float* x_row = x + uint64_t(gm_ld) * K;

    uint b_row = tid >> 3;        // 0..31
    uint b_col = (tid & 7) * 8;   // 0, 8, 16, 24, 32, 40, 48, 56
    uint gn_ld = min(n0 + b_row, N - 1);
    uint w_stride_q8 = K >> 2;
    uint w_stride_q4 = K >> 3;

    for (uint g = 0; g < n_groups; ++g) {
        uint ka = g * 64 + a_col;
        threadgroup half4* sa_dst = (threadgroup half4*)(sA + a_row * 64 + a_col);
        device const float4* xa_src = (device const float4*)(x_row + ka);
        sa_dst[0] = half4(xa_src[0]);
        sa_dst[1] = half4(xa_src[1]);
        sa_dst[2] = half4(xa_src[2]);
        sa_dst[3] = half4(xa_src[3]);

        uint kb = g * 64 + b_col;
        float sc = bf16_to_f32(S[uint64_t(gn_ld) * n_groups + g]);
        float bi = bf16_to_f32(B[uint64_t(gn_ld) * n_groups + g]);
        threadgroup half4* sb_dst = (threadgroup half4*)(sB + b_row * 64 + b_col);
        if (bits == 8) {
            uint2 p = *(device const uint2*)(W + uint64_t(gn_ld) * w_stride_q8 + (kb >> 2));
            sb_dst[0] = half4(fma(float4(as_type<uchar4>(p.x)), sc, bi));
            sb_dst[1] = half4(fma(float4(as_type<uchar4>(p.y)), sc, bi));
        } else {
            uint p = W[uint64_t(gn_ld) * w_stride_q4 + (kb >> 3)];
            sb_dst[0] = half4(fma(float4(p & 0xFu, (p >> 4) & 0xFu, (p >> 8) & 0xFu, (p >> 12) & 0xFu), sc, bi));
            sb_dst[1] = half4(fma(float4((p >> 16) & 0xFu, (p >> 20) & 0xFu, (p >> 24) & 0xFu, (p >> 28) & 0xFu), sc, bi));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, sA + (sg_m * 16 + 0) * 64 + kk, 64, ulong2(0), false);
            simdgroup_load(A1, sA + (sg_m * 16 + 8) * 64 + kk, 64, ulong2(0), false);
            simdgroup_load(B0, sB + (sg_n * 16 + 0) * 64 + kk, 64, ulong2(0), true);
            simdgroup_load(B1, sB + (sg_n * 16 + 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            simdgroup_multiply_accumulate(C10, A1, B0, C10);
            simdgroup_multiply_accumulate(C11, A1, B1, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C00, sC + (sg_m * 16 + 0) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(C01, sC + (sg_m * 16 + 0) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(C10, sC + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(C11, sC + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 2048; i += 256) {
        uint lm = i >> 5;
        uint ln = i & 31;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < M && gn < N) {
            float v = sC[i];
            if (op_mode == 0) {
                out[uint64_t(gm) * N + gn] = v;
            } else if (op_mode == 2) {
                float4 iw = *(device const float4*)(inject_w + gm * 4);
                uint64_t hb = uint64_t(gm) * (4 * N);
                out[hb + 0 * N + gn] += v * iw.x;
                out[hb + 1 * N + gn] += v * iw.y;
                out[hb + 2 * N + gn] += v * iw.z;
                out[hb + 3 * N + gn] += v * iw.w;
            } else if (op_mode == 3) {
                float x = v * 0.25f;
                out[uint64_t(gm) * N + gn] = x / (1.0f + exp(-x));
            }
        }
    }
}

// ============================================================================
// SPLASH-INSPIRED MULTI-TG REGISTER-RESIDENT GDN PREFILL SCAN (384 TGs!)
// 1. deltanet_prefill_prep: L2-norm Q/K + decay/beta in-place across (16, M) TGs
// 2. deltanet_prefill_scan: 48 heads x 8 row-blocks = 384 TGs, holds 16 state rows
//    in float4[4] registers across the ENTIRE chunk (loads/stores state ONCE!)
// 3. deltanet_prefill_norm_gate: RMSNorm + sigmoid(z) across (48, M) TGs
// ============================================================================
kernel void deltanet_prefill_prep(
    device float*        conv_out [[buffer(0)]],
    device float*        a_io     [[buffer(1)]],
    device float*        b_io     [[buffer(2)]],
    device const ushort* A_log    [[buffer(3)]],
    device const ushort* dt_bias  [[buffer(4)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint2 tid2                    [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint hk = tg_id.x; // 0..15
    uint m  = tg_id.y; // 0..M-1
    uint64_t row_base = uint64_t(m) * 10240;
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

    if (tid < 3) {
        uint hv = hk * 3 + tid;
        float A = exp(bf16_to_f32(A_log[hv]));
        float dtb = bf16_to_f32(dt_bias[hv]);
        a_io[m * 48 + hv] = exp(-A * fast_softplus(a_io[m * 48 + hv] + dtb));
        b_io[m * 48 + hv] = fast_sigmoid(b_io[m * 48 + hv]);
    }
}

kernel void deltanet_prefill_scan(
    device const float* conv_out [[buffer(0)]],
    device const float* decay_in [[buffer(1)]],
    device const float* beta_in  [[buffer(2)]],
    device float*       state    [[buffer(3)]],
    device float*       y_out    [[buffer(4)]],
    constant uint&      M        [[buffer(5)]],
    uint group                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lid                     [[thread_index_in_simdgroup]])
{
    constexpr uint Block = 16;
    uint hv       = group >> 3;          // 0..47
    uint hk       = hv / 3;              // 0..15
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
    threadgroup float sb[Block];       // Total ~17.1 KB SRAM

    uint t_qk = tid >> 3;        // 0..15
    uint c_qk = (tid & 7u) * 16u;// 0, 16, ..., 112
    uint t_v  = tid >> 2;        // 0..15 (for tid < 64)
    uint r_v  = (tid & 3u) * 4u; // 0, 4, 8, 12

    float4 kf0 = 0.0f, kf1 = 0.0f, kf2 = 0.0f, kf3 = 0.0f;
    float4 qf0 = 0.0f, qf1 = 0.0f, qf2 = 0.0f, qf3 = 0.0f;
    float4 vf  = 0.0f;
    float df = 0.0f, bf = 0.0f;

    // Prefetch block 0 into registers
    if (t_qk < M) {
        uint64_t rb = uint64_t(t_qk) * 10240;
        device const float4* qp = (device const float4*)(conv_out + rb + hk * 128 + c_qk);
        device const float4* kp = (device const float4*)(conv_out + rb + 2048 + hk * 128 + c_qk);
        qf0 = qp[0]; qf1 = qp[1]; qf2 = qp[2]; qf3 = qp[3];
        kf0 = kp[0]; kf1 = kp[1]; kf2 = kp[2]; kf3 = kp[3];
    }
    if (tid < 64 && t_v < M) {
        vf = *(device const float4*)(conv_out + uint64_t(t_v) * 10240 + 4096 + hv * 128 + row_base + r_v);
    }
    if (tid < Block && tid < M) {
        df = decay_in[tid * 48 + hv];
        bf = beta_in[tid * 48 + hv];
    }

    // Stage block 0 into threadgroup SRAM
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
                uint64_t rb = uint64_t(nt_qk) * 10240;
                device const float4* qp = (device const float4*)(conv_out + rb + hk * 128 + c_qk);
                device const float4* kp = (device const float4*)(conv_out + rb + 2048 + hk * 128 + c_qk);
                qf0 = qp[0]; qf1 = qp[1]; qf2 = qp[2]; qf3 = qp[3];
                kf0 = kp[0]; kf1 = kp[1]; kf2 = kp[2]; kf3 = kp[3];
            }
            uint nt_v = start + Block + t_v;
            if (tid < 64 && nt_v < M) {
                vf = *(device const float4*)(conv_out + uint64_t(nt_v) * 10240 + 4096 + hv * 128 + row_base + r_v);
            }
            if (tid < Block && (start + Block + tid) < M) {
                df = decay_in[(start + Block + tid) * 48 + hv];
                bf = beta_in[(start + Block + tid) * 48 + hv];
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
                y_out[uint64_t(start + t) * 6144 + hv * 128 + row_base + row] = res;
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
    device float*        y_io   [[buffer(0)]],
    device const float*  z_in   [[buffer(1)]],
    device const ushort* norm_w [[buffer(2)]],
    constant float&      eps    [[buffer(3)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lid                    [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    uint hv = tg_id.x; // 0..47
    uint m  = tg_id.y; // 0..M-1
    uint64_t idx = uint64_t(m) * 6144 + hv * 128 + tid;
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

// ============================================================================
// EXPERT-GROUPED 16-TOKEN AMX MoE KERNELS (for MAX_BATCH=512 prefill!)
// Reuses every dequantized expert weight tile across up to 16 tokens (~3.6x
// fewer DRAM expert reads than M=128 + ExpertTile8!).
// ============================================================================
struct ExpertTile16 {
    uint eid;
    uint cnt;
    uint tok[16];
    uint slot[16];
};

kernel void moe_group_experts16(
    device const uint*    top_idx [[buffer(0)]],
    device ExpertTile16*  tiles   [[buffer(1)]],
    device IndirectArgs*  ind_gu  [[buffer(2)]],
    device IndirectArgs*  ind_dn  [[buffer(3)]],
    constant uint&        M       [[buffer(4)]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lid                      [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursor[512];
    threadgroup uint tile_base[512];
    threadgroup uint sg_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&counts[tid + 256], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid + 256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = M * 10u;
    for (uint i = tid; i < total; i += 256) {
        atomic_fetch_add_explicit(&counts[top_idx[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint n0 = atomic_load_explicit(&counts[e0], memory_order_relaxed);
    uint n1 = atomic_load_explicit(&counts[e1], memory_order_relaxed);
    uint t0 = (n0 + 15u) >> 4;
    uint t1 = (n1 + 15u) >> 4;
    uint pair = t0 + t1;

    uint sg_off = simd_prefix_exclusive_sum(pair);
    uint sg_tot = simd_sum(pair);
    if (lid == 0) sg_totals[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0;
    for (uint s = 0; s < sg_id; ++s) base += sg_totals[s];
    uint b0 = base + sg_off;
    uint b1 = b0 + t0;
    tile_base[e0] = b0;
    tile_base[e1] = b1;

    for (uint k = 0; k < t0; ++k) {
        tiles[b0 + k].eid = e0;
        tiles[b0 + k].cnt = min(16u, n0 - k * 16u);
    }
    for (uint k = 0; k < t1; ++k) {
        tiles[b1 + k].eid = e1;
        tiles[b1 + k].cnt = min(16u, n1 - k * 16u);
    }
    if (tid == 255) {
        uint total_tiles = b1 + t1;
        ind_gu[0] = {20u, total_tiles, 1u};
        ind_dn[0] = {80u, total_tiles, 1u};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256) {
        uint m = i / 10u;
        uint sl = i - m * 10u;
        uint e = top_idx[i];
        uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        uint ti = tile_base[e] + (pos >> 4);
        uint lane = pos & 15u;
        tiles[ti].tok[lane] = m;
        tiles[ti].slot[lane] = sl;
    }
}

kernel void moe_routed_amx16_gu(
    device const float*        x       [[buffer(0)]],
    device const ExpertTile16* tiles   [[buffer(1)]],
    device const uint*         Wg      [[buffer(2)]],
    device const ushort*       Sg      [[buffer(3)]],
    device const ushort*       Bg      [[buffer(4)]],
    device const uint*         Wu      [[buffer(5)]],
    device const ushort*       Su      [[buffer(6)]],
    device const ushort*       Bu      [[buffer(7)]],
    device half*               moe_act [[buffer(8)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint2 tid2                         [[thread_position_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 128 threads = 4 SGs -> each SG computes up to 16 tokens x 8 rows!
    ExpertTile16 tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    bool two_halves = (cnt > 8u);
    uint n0  = tg_id.x * 32;

    threadgroup half  sX[16 * 64];  // 2 KB
    threadgroup half  sWg[32 * 64]; // 4 KB
    threadgroup half  sWu[32 * 64]; // 4 KB
    threadgroup float sG[16 * 32];  // 2 KB
    threadgroup float sU[16 * 32];  // 2 KB -> 14 KB total!

    simdgroup_float8x8 Cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_tok = tid >> 3;        // 0..15
    uint x_col = (tid & 7u) * 8u; // 0, 8, ..., 56 (8 floats = 2x float4 per thread)
    uint m_ld  = (x_tok < cnt) ? tile.tok[x_tok] : tile.tok[0];
    device const float* x_row = x + uint64_t(m_ld) * 2560;

    uint w_row = tid >> 2;        // 0..31
    uint w_col = (tid & 3) * 16;  // 0, 16, 32, 48
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (640 * 320) + uint64_t(gn) * 320;
    uint64_t es_row = uint64_t(eid) * (640 * 40)  + uint64_t(gn) * 40;

    for (uint g = 0; g < 40; ++g) {
        uint k_base = g * 64;
        device const float4* xs = (device const float4*)(x_row + k_base + x_col);
        threadgroup half4*   xd = (threadgroup half4*)(sX + x_tok * 64 + x_col);
        xd[0] = half4(xs[0]);
        xd[1] = half4(xs[1]);

        uint wc = g * 8 + (tid & 3) * 2;
        uint2 pg = *(device const uint2*)(Wg + ew_row + wc);
        float scg = bf16_to_f32(Sg[es_row + g]), big = bf16_to_f32(Bg[es_row + g]);
        threadgroup half4* dgw = (threadgroup half4*)(sWg + w_row * 64 + w_col);
        dgw[0] = half4(fma(float4(pg.x & 0xFu, (pg.x >> 4) & 0xFu, (pg.x >> 8) & 0xFu, (pg.x >> 12) & 0xFu), scg, big));
        dgw[1] = half4(fma(float4((pg.x >> 16) & 0xFu, (pg.x >> 20) & 0xFu, (pg.x >> 24) & 0xFu, (pg.x >> 28) & 0xFu), scg, big));
        dgw[2] = half4(fma(float4(pg.y & 0xFu, (pg.y >> 4) & 0xFu, (pg.y >> 8) & 0xFu, (pg.y >> 12) & 0xFu), scg, big));
        dgw[3] = half4(fma(float4((pg.y >> 16) & 0xFu, (pg.y >> 20) & 0xFu, (pg.y >> 24) & 0xFu, (pg.y >> 28) & 0xFu), scg, big));

        uint2 pu = *(device const uint2*)(Wu + ew_row + wc);
        float scu = bf16_to_f32(Su[es_row + g]), biu = bf16_to_f32(Bu[es_row + g]);
        threadgroup half4* duw = (threadgroup half4*)(sWu + w_row * 64 + w_col);
        duw[0] = half4(fma(float4(pu.x & 0xFu, (pu.x >> 4) & 0xFu, (pu.x >> 8) & 0xFu, (pu.x >> 12) & 0xFu), scu, biu));
        duw[1] = half4(fma(float4((pu.x >> 16) & 0xFu, (pu.x >> 20) & 0xFu, (pu.x >> 24) & 0xFu, (pu.x >> 28) & 0xFu), scu, biu));
        duw[2] = half4(fma(float4(pu.y & 0xFu, (pu.y >> 4) & 0xFu, (pu.y >> 8) & 0xFu, (pu.y >> 12) & 0xFu), scu, biu));
        duw[3] = half4(fma(float4((pu.y >> 16) & 0xFu, (pu.y >> 20) & 0xFu, (pu.y >> 24) & 0xFu, (pu.y >> 28) & 0xFu), scu, biu));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A0, Bgm, Bum;
            simdgroup_load(A0,  sX  + kk, 64, ulong2(0), false);
            simdgroup_load(Bgm, sWg + (sg_id * 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(Cg0, A0, Bgm, Cg0);
            simdgroup_load(Bum, sWu + (sg_id * 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(Cu0, A0, Bum, Cu0);
            if (two_halves) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8 * 64 + kk, 64, ulong2(0), false);
                simdgroup_multiply_accumulate(Cg1, A1, Bgm, Cg1);
                simdgroup_multiply_accumulate(Cu1, A1, Bum, Cu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(Cg0, sG + sg_id * 8, 32);
    simdgroup_store(Cu0, sU + sg_id * 8, 32);
    if (two_halves) {
        simdgroup_store(Cg1, sG + 8 * 32 + sg_id * 8, 32);
        simdgroup_store(Cu1, sU + 8 * 32 + sg_id * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_out = cnt * 32u;
    for (uint i = tid; i < total_out; i += 128) {
        uint lk = i >> 5;
        uint lr = i & 31;
        float gv = sG[i];
        float act = (gv / (1.0f + exp(-gv))) * sU[i];
        moe_act[uint64_t(tile.tok[lk]) * (11 * 640) + tile.slot[lk] * 640 + n0 + lr] = half(act);
    }
}

kernel void moe_routed_amx16_down(
    device const half*         moe_act  [[buffer(0)]],
    device const ExpertTile16* tiles    [[buffer(1)]],
    device const float*        top_w    [[buffer(2)]],
    device const uint*         Wd       [[buffer(3)]],
    device const ushort*       Sd       [[buffer(4)]],
    device const ushort*       Bd       [[buffer(5)]],
    device float*              slot_out [[buffer(6)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint2 tid2                          [[thread_position_in_threadgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x; // 128 threads = 4 SGs -> up to 16 tokens x 8 rows!
    ExpertTile16 tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    bool two_halves = (cnt > 8u);
    uint n0  = tg_id.x * 32;

    threadgroup half  sX[16 * 64]; // 2 KB
    threadgroup half  sW[32 * 64]; // 4 KB
    threadgroup float sC[16 * 32]; // 2 KB -> 8 KB total!

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_tok = tid >> 3;        // 0..15
    uint x_col = (tid & 7u) * 8u; // 0, 8, ..., 56
    uint lk_ld = (x_tok < cnt) ? x_tok : 0u;
    device const half* x_row = moe_act + uint64_t(tile.tok[lk_ld]) * (11 * 640) + tile.slot[lk_ld] * 640;

    uint w_row = tid >> 2;
    uint w_col = (tid & 3) * 16;
    uint gn    = n0 + w_row;
    uint64_t ew_row = uint64_t(eid) * (2560 * 80) + uint64_t(gn) * 80;
    uint64_t es_row = uint64_t(eid) * (2560 * 10) + uint64_t(gn) * 10;

    for (uint g = 0; g < 10; ++g) {
        uint k_base = g * 64;
        device const half4* xs = (device const half4*)(x_row + k_base + x_col);
        threadgroup half4*  xd = (threadgroup half4*)(sX + x_tok * 64 + x_col);
        xd[0] = xs[0];
        xd[1] = xs[1];

        uint wc = g * 8 + (tid & 3) * 2;
        uint2 p = *(device const uint2*)(Wd + ew_row + wc);
        float sc = bf16_to_f32(Sd[es_row + g]), bi = bf16_to_f32(Bd[es_row + g]);
        threadgroup half4* dw = (threadgroup half4*)(sW + w_row * 64 + w_col);
        dw[0] = half4(fma(float4(p.x & 0xFu, (p.x >> 4) & 0xFu, (p.x >> 8) & 0xFu, (p.x >> 12) & 0xFu), sc, bi));
        dw[1] = half4(fma(float4((p.x >> 16) & 0xFu, (p.x >> 20) & 0xFu, (p.x >> 24) & 0xFu, (p.x >> 28) & 0xFu), sc, bi));
        dw[2] = half4(fma(float4(p.y & 0xFu, (p.y >> 4) & 0xFu, (p.y >> 8) & 0xFu, (p.y >> 12) & 0xFu), sc, bi));
        dw[3] = half4(fma(float4((p.y >> 16) & 0xFu, (p.y >> 20) & 0xFu, (p.y >> 24) & 0xFu, (p.y >> 28) & 0xFu), sc, bi));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A0, B;
            simdgroup_load(A0, sX + kk, 64, ulong2(0), false);
            simdgroup_load(B,  sW + (sg_id * 8) * 64 + kk, 64, ulong2(0), true);
            simdgroup_multiply_accumulate(C0, A0, B, C0);
            if (two_halves) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8 * 64 + kk, 64, ulong2(0), false);
                simdgroup_multiply_accumulate(C1, A1, B, C1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, sC + sg_id * 8, 32);
    if (two_halves) {
        simdgroup_store(C1, sC + 8 * 32 + sg_id * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_out = cnt * 32u;
    for (uint i = tid; i < total_out; i += 128) {
        uint lk = i >> 5;
        uint lr = i & 31;
        uint m = tile.tok[lk];
        uint sl = tile.slot[lk];
        slot_out[uint64_t(m) * (10 * 2560) + sl * 2560 + n0 + lr] = top_w[m * 10 + sl] * sC[i];
    }
}
