#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../models/acemusic/dsp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
static double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct QuantMat {
    int N, K;
    std::vector<uint32_t> W; // [N, K/4]
    std::vector<uint16_t> S; // [N, K/64]
    std::vector<uint16_t> B; // [N, K/64]
    std::vector<double> F;   // dequantized exact reference [N, K]
};

static QuantMat make_q8(int N, int K, std::mt19937& rng, float scale = 0.05f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    QuantMat q;
    q.N = N; q.K = K;
    q.W.assign((size_t)N * (K / 4), 0);
    q.S.resize((size_t)N * (K / 64));
    q.B.resize((size_t)N * (K / 64));
    q.F.resize((size_t)N * K);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < K / 64; ++g) {
            float vals[64];
            float mn = 1e30f, mx = -1e30f;
            for (int j = 0; j < 64; ++j) {
                vals[j] = dist(rng);
                mn = std::min(mn, vals[j]);
                mx = std::max(mx, vals[j]);
            }
            float sc = (mx - mn) / 255.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            uint16_t sb = f32_to_bf16(sc);
            uint16_t bb = f32_to_bf16(mn);
            float sc_q = bf16_to_f32(sb);
            float bi_q = bf16_to_f32(bb);
            q.S[(size_t)r * (K / 64) + g] = sb;
            q.B[(size_t)r * (K / 64) + g] = bb;
            for (int w = 0; w < 16; ++w) {
                uint32_t packed = 0;
                for (int b = 0; b < 4; ++b) {
                    int idx = w * 4 + b;
                    int qi = std::clamp((int)std::lround((vals[idx] - bi_q) / sc_q), 0, 255);
                    packed |= ((uint32_t)qi << (8 * b));
                    q.F[(size_t)r * K + g * 64 + idx] = (double)qi * (double)sc_q + (double)bi_q;
                }
                q.W[(size_t)r * (K / 4) + g * 16 + w] = packed;
            }
        }
    }
    return q;
}

static std::string read_txt(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    std::string src_str = read_txt("src/models/qwen4/kernels.metal") + "\n" + read_txt("src/models/qwen4/kernels_batch.metal")
                        + "\n" + read_txt("src/models/qwen4/kernels_verify.metal") + "\n" + read_txt("src/models/qwen4/dflash2.metal");
    if (src_str.size() < 100) {
        fprintf(stderr, "Failed to read src/models/qwen4/kernels.metal\n");
        return 1;
    }
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src_str.c_str()]
                                           options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        return 1;
    }
    auto get_pso = [&](const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) { fprintf(stderr, "PSO fail %s: %s\n", name, [[e localizedDescription] UTF8String]); exit(1); }
        return p;
    };
    auto to_buf = [&](const void* data, size_t nbytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 256) options:MTLResourceStorageModeShared];
        if (data && nbytes) std::memcpy([b contents], data, nbytes);
        else std::memset([b contents], 0, [b length]);
        return b;
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    int fails = 0;

    auto check = [&](const char* name, const float* got, const std::vector<double>& ref, double tol) {
        double max_err = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::abs((double)got[i] - ref[i]));
        bool ok = max_err <= tol;
        printf("[%s] %-36s max_err=%.3e (tol=%.1e)\n", ok ? "PASS" : "FAIL", name, max_err, tol);
        if (!ok) fails++;
    };

    // Test 1: qgemv_q8_g64 (N=512, K=2048, x_half!)
    {
        int N = 512, K = 2048;
        auto qm = make_q8(N, K, rng);
        std::vector<float> x(K);
        std::vector<__fp16> xh(K);
        for (int i = 0; i < K; ++i) { x[i] = udist(rng); xh[i] = (__fp16)x[i]; }
        std::vector<double> ref(N, 0.0);
        for (int r = 0; r < N; ++r)
            for (int k = 0; k < K; ++k) ref[r] += qm.F[r * K + k] * (double)x[k];

        id<MTLBuffer> bx = to_buf(xh.data(), K * 2);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bo = to_buf(nullptr, N * 4);
        id<MTLBuffer> bi = to_buf(nullptr, 16);
        uint32_t Nu = N, Ku = K, op = 0;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("qgemv_q8_g64")];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        [enc setBuffer:bi offset:0 atIndex:5];
        [enc setBytes:&Nu length:4 atIndex:6];
        [enc setBytes:&Ku length:4 atIndex:7];
        [enc setBytes:&op length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(N / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        check("qgemv_q8_g64 (512x2048, x_half)", (const float*)[bo contents], ref, 3e-3);
    }

    // Test 2: Hyper-Connections (hc_norm_only + hc_mix_down_and_inj_q8 + hc_mix_up_reduce_q8)
    {
        int D = 2048, D4 = 8192;
        std::vector<float> hc_in(D4);
        std::vector<uint16_t> nw(D4);
        for (int i = 0; i < D4; ++i) { hc_in[i] = udist(rng); nw[i] = f32_to_bf16(0.8f + 0.4f * udist(rng)); }
        auto md = make_q8(260, D4, rng, 0.03f);
        auto mu = make_q8(D4, 256, rng, 0.05f);

        // CPU ref
        std::vector<double> normed(D4);
        for (int s = 0; s < 4; ++s) {
            double ss = 0;
            for (int i = 0; i < D; ++i) ss += (double)hc_in[s * D + i] * hc_in[s * D + i];
            double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int i = 0; i < D; ++i) normed[s * D + i] = hc_in[s * D + i] * inv * bf16_to_f32(nw[s * D + i]);
        }
        std::vector<double> down(256), inj(4);
        for (int r = 0; r < 256; ++r) {
            double acc = 0;
            for (int k = 0; k < D4; ++k) acc += md.F[(size_t)r * D4 + k] * normed[k];
            down[r] = silu_d(acc * 0.25);
        }
        for (int r = 0; r < 4; ++r) {
            double acc = 0;
            for (int k = 0; k < D4; ++k) acc += md.F[(size_t)(256 + r) * D4 + k] * normed[k];
            inj[r] = 2.0 * sig_d(acc * 0.25);
        }
        std::vector<double> out_ref(D, 0.0);
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < D; ++d) {
                int r = s * D + d;
                double acc = 0;
                for (int k = 0; k < 256; ++k) acc += mu.F[(size_t)r * 256 + k] * down[k];
                out_ref[d] += 0.25 * sig_d(acc) * normed[r];
            }
        }

        id<MTLBuffer> bhc = to_buf(hc_in.data(), D4 * 4);
        id<MTLBuffer> bnw = to_buf(nw.data(), D4 * 2);
        id<MTLBuffer> bnm = to_buf(nullptr, D4 * 4);
        id<MTLBuffer> bnmh = to_buf(nullptr, D4 * 2);
        id<MTLBuffer> bdw = to_buf(md.W.data(), md.W.size() * 4);
        id<MTLBuffer> bds = to_buf(md.S.data(), md.S.size() * 2);
        id<MTLBuffer> bdb = to_buf(md.B.data(), md.B.size() * 2);
        id<MTLBuffer> bdnh = to_buf(nullptr, 256 * 2);
        id<MTLBuffer> bij = to_buf(nullptr, 4 * 4);
        id<MTLBuffer> buw = to_buf(mu.W.data(), mu.W.size() * 4);
        id<MTLBuffer> bus = to_buf(mu.S.data(), mu.S.size() * 2);
        id<MTLBuffer> bub = to_buf(mu.B.data(), mu.B.size() * 2);
        id<MTLBuffer> bouth = to_buf(nullptr, D * 2);
        uint32_t Du = D; float eps = 1e-6f;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("hc_norm_only")];
        [enc setBuffer:bhc offset:0 atIndex:0]; [enc setBuffer:bnw offset:0 atIndex:1];
        [enc setBuffer:bnm offset:0 atIndex:2]; [enc setBuffer:bnmh offset:0 atIndex:3];
        [enc setBytes:&Du length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:get_pso("hc_mix_down_and_inj_q8")];
        [enc setBuffer:bnmh offset:0 atIndex:0]; [enc setBuffer:bdw offset:0 atIndex:1];
        [enc setBuffer:bds offset:0 atIndex:2]; [enc setBuffer:bdb offset:0 atIndex:3];
        [enc setBuffer:bdnh offset:0 atIndex:4]; [enc setBuffer:bij offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("hc_mix_up_reduce_q8")];
        [enc setBuffer:bdnh offset:0 atIndex:0]; [enc setBuffer:buw offset:0 atIndex:1];
        [enc setBuffer:bus offset:0 atIndex:2]; [enc setBuffer:bub offset:0 atIndex:3];
        [enc setBuffer:bnm offset:0 atIndex:4]; [enc setBuffer:bouth offset:0 atIndex:5];
        [enc setBytes:&Du length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        std::vector<float> out_f(D);
        const __fp16* oh = (const __fp16*)[bouth contents];
        for (int i = 0; i < D; ++i) out_f[i] = (float)oh[i];
        check("hc_mix_down_and_inj_q8 (inj[4])", (const float*)[bij contents], inj, 1e-3);
        check("hc_mix_up_reduce_q8 (out[2048])", out_f.data(), out_ref, 3e-3);
    }

    // Test 3: Gated DeltaNet recurrent M=1 vs Prefill Scan M=8 (must match!)
    {
        int M = 8;
        std::vector<float> conv_out(M * 8192), z(M * 4096), a(M * 32), b(M * 32);
        std::vector<uint16_t> Alog(32), dtb(32), nw(128);
        for (auto& v : conv_out) v = 0.2f * udist(rng);
        for (auto& v : z) v = udist(rng);
        for (auto& v : a) v = udist(rng);
        for (auto& v : b) v = udist(rng);
        for (auto& v : Alog) v = f32_to_bf16(0.5f * udist(rng));
        for (auto& v : dtb) v = f32_to_bf16(-1.0f + udist(rng));
        for (auto& v : nw) v = f32_to_bf16(0.95f + 0.1f * udist(rng));

        // Run M=1 recurrent step M times
        id<MTLBuffer> st1 = to_buf(nullptr, 32 * 128 * 128 * 4);
        id<MTLBuffer> bA = to_buf(Alog.data(), 64), bdt = to_buf(dtb.data(), 64), bnw = to_buf(nw.data(), 256);
        id<MTLBuffer> by1 = to_buf(nullptr, 4096 * 4);
        std::vector<double> y1_last(4096);
        float eps = 1e-6f;
        for (int m = 0; m < M; ++m) {
            id<MTLBuffer> bc = to_buf(conv_out.data() + m * 8192, 8192 * 4);
            id<MTLBuffer> bz = to_buf(z.data() + m * 4096, 4096 * 4);
            id<MTLBuffer> ba = to_buf(a.data() + m * 32, 32 * 4);
            id<MTLBuffer> bb = to_buf(b.data() + m * 32, 32 * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:get_pso("deltanet_recurrent_fused")];
            [enc setBuffer:bc offset:0 atIndex:0]; [enc setBuffer:bz offset:0 atIndex:1];
            [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBuffer:bA offset:0 atIndex:4]; [enc setBuffer:bdt offset:0 atIndex:5];
            [enc setBuffer:bnw offset:0 atIndex:6]; [enc setBuffer:st1 offset:0 atIndex:7];
            [enc setBuffer:by1 offset:0 atIndex:8]; [enc setBytes:&eps length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const float* p1 = (const float*)[by1 contents];
        for (int i = 0; i < 4096; ++i) y1_last[i] = p1[i];

        // Run batched prefill scan
        id<MTLBuffer> st2 = to_buf(nullptr, 32 * 128 * 128 * 4);
        id<MTLBuffer> bc2 = to_buf(conv_out.data(), M * 8192 * 4);
        id<MTLBuffer> bz2 = to_buf(z.data(), M * 4096 * 4);
        id<MTLBuffer> ba2 = to_buf(a.data(), M * 32 * 4);
        id<MTLBuffer> bb2 = to_buf(b.data(), M * 32 * 4);
        id<MTLBuffer> by2 = to_buf(nullptr, M * 4096 * 4);
        uint32_t Mu = M;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("deltanet_prefill_prep")];
        [enc setBuffer:bc2 offset:0 atIndex:0]; [enc setBuffer:ba2 offset:0 atIndex:1];
        [enc setBuffer:bb2 offset:0 atIndex:2]; [enc setBuffer:bA offset:0 atIndex:3]; [enc setBuffer:bdt offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("deltanet_prefill_scan")];
        [enc setBuffer:bc2 offset:0 atIndex:0]; [enc setBuffer:ba2 offset:0 atIndex:1];
        [enc setBuffer:bb2 offset:0 atIndex:2]; [enc setBuffer:st2 offset:0 atIndex:3];
        [enc setBuffer:by2 offset:0 atIndex:4]; [enc setBytes:&Mu length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("deltanet_prefill_norm_gate")];
        [enc setBuffer:by2 offset:0 atIndex:0]; [enc setBuffer:bz2 offset:0 atIndex:1];
        [enc setBuffer:bnw offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const float* p2 = (const float*)[by2 contents] + (M - 1) * 4096;
        check("deltanet_prefill_scan vs rec (M=8)", p2, y1_last, 2e-5);
    }

    // Test 4: moe_topk8_fast (256 experts, top-8, norm_topk_prob=true)
    {
        std::vector<float> logits(256);
        for (auto& v : logits) v = 2.0f * udist(rng);
        double lmax = *std::max_element(logits.begin(), logits.end());
        std::vector<std::pair<double, int>> probs(256);
        double esum = 0;
        for (int i = 0; i < 256; ++i) { double p = std::exp(logits[i] - lmax); probs[i] = {p, i}; esum += p; }
        for (auto& kv : probs) kv.first /= esum;
        std::sort(probs.begin(), probs.end(), [](auto a, auto b) { return a.first > b.first; });
        double wtot = 0; for (int k = 0; k < 8; ++k) wtot += probs[k].first;
        std::vector<double> wref(8);
        for (int k = 0; k < 8; ++k) wref[k] = probs[k].first / wtot;

        id<MTLBuffer> bl = to_buf(logits.data(), 256 * 4);
        id<MTLBuffer> bi = to_buf(nullptr, 32), bw = to_buf(nullptr, 32);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("moe_topk8_fast")];
        [enc setBuffer:bl offset:0 atIndex:0]; [enc setBuffer:bi offset:0 atIndex:1]; [enc setBuffer:bw offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const uint32_t* gi = (const uint32_t*)[bi contents];
        bool idx_ok = true;
        for (int k = 0; k < 8; ++k) if ((int)gi[k] != probs[k].second) idx_ok = false;
        printf("[%s] %-36s top8 indices match\n", idx_ok ? "PASS" : "FAIL", "moe_topk8_fast (indices)");
        if (!idx_ok) fails++;
        check("moe_topk8_fast (weights)", (const float*)[bw contents], wref, 1e-6);
    }

    // Test 5: qgemm_prefill_sgmm64_q8 (M=37, N=260, K=2048, op_mode=3)
    {
        int M = 37, N = 260, K = 2048;
        auto qm = make_q8(N, K, rng, 0.04f);
        std::vector<float> x(M * K);
        for (auto& v : x) v = udist(rng);
        std::vector<double> d_ref(M * 256), i_ref(M * 4);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                double acc = 0;
                for (int k = 0; k < K; ++k) acc += qm.F[(size_t)r * K + k] * (double)x[(size_t)m * K + k];
                if (r < 256) d_ref[(size_t)m * 256 + r] = silu_d(acc * 0.25);
                else         i_ref[(size_t)m * 4 + (r - 256)] = 2.0 * sig_d(acc * 0.25);
            }
        }
        id<MTLBuffer> bx = to_buf(x.data(), x.size() * 4);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bd = to_buf(nullptr, M * 256 * 4);
        id<MTLBuffer> bi = to_buf(nullptr, M * 4 * 4);
        uint32_t Nu = N, Ku = K, Mu = M, op = 3;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("qgemm_prefill_sgmm64_q8")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bd offset:0 atIndex:4]; [enc setBuffer:bi offset:0 atIndex:5];
        [enc setBytes:&Nu length:4 atIndex:6]; [enc setBytes:&Ku length:4 atIndex:7];
        [enc setBytes:&Mu length:4 atIndex:8]; [enc setBytes:&op length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        check("sgmm64_q8 op_mode=3 (down[37x256])", (const float*)[bd contents], d_ref, 3e-3);
        check("sgmm64_q8 op_mode=3 (inj[37x4])", (const float*)[bi contents], i_ref, 3e-3);
    }

    // Test 6: v9 Small-M Verify AMX8 SplitK4 Q8 GEMM (qgemm_smallm_q8, M=7, N=1024, K=2048)
    {
        int M = 7, N = 1024, K = 2048;
        auto qm = make_q8(N, K, rng, 0.04f);
        std::vector<__fp16> xh((size_t)M * K);
        std::vector<double> ref((size_t)M * N, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) xh[(size_t)m * K + k] = (__fp16)udist(rng);
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += qm.F[(size_t)r * K + k] * (double)(float)xh[(size_t)m * K + k];
                ref[(size_t)m * N + r] = acc;
            }
        }
        id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * N * 4);
        id<MTLBuffer> ba = to_buf(nullptr, 256);
        uint32_t Nu = N, Ku = K, Mu = M, op = 0;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("qgemm_smallm_q8")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4]; [enc setBuffer:ba offset:0 atIndex:5];
        [enc setBytes:&Nu length:4 atIndex:6]; [enc setBytes:&Ku length:4 atIndex:7];
        [enc setBytes:&Mu length:4 atIndex:8]; [enc setBytes:&op length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        check("v9 qgemm_smallm_q8 AMX8_SK4 (M=7)", (const float*)[bo contents], ref, 6e-3);
    }

    // Test 7: v9 Small-M Verify Unroll Q8 GEMM (qgemm_smallm_unroll_q8, M=8, N=260, K=2048, op_mode=3)
    {
        int M = 8, N = 260, K = 2048;
        auto qm = make_q8(N, K, rng, 0.04f);
        std::vector<__fp16> xh((size_t)M * K);
        std::vector<double> d_ref((size_t)M * 256), i_ref((size_t)M * 4);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) xh[(size_t)m * K + k] = (__fp16)udist(rng);
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += qm.F[(size_t)r * K + k] * (double)(float)xh[(size_t)m * K + k];
                if (r < 256) d_ref[(size_t)m * 256 + r] = silu_d(acc * 0.25);
                else         i_ref[(size_t)m * 4 + (r - 256)] = 2.0 * sig_d(acc * 0.25);
            }
        }
        id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bd = to_buf(nullptr, (size_t)M * 256 * 2);
        id<MTLBuffer> bi = to_buf(nullptr, (size_t)M * 4 * 4);
        uint32_t Nu = N, Ku = K, Mu = M, op = 3;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("qgemm_smallm_unroll_q8")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bd offset:0 atIndex:4]; [enc setBuffer:bi offset:0 atIndex:5];
        [enc setBytes:&Nu length:4 atIndex:6]; [enc setBytes:&Ku length:4 atIndex:7];
        [enc setBytes:&Mu length:4 atIndex:8]; [enc setBytes:&op length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        std::vector<float> got_d((size_t)M * 256);
        const __fp16* dh = (const __fp16*)[bd contents];
        for (size_t i = 0; i < got_d.size(); ++i) got_d[i] = (float)dh[i];
        check("v9 qgemm_unroll op=3 (down[8x256])", got_d.data(), d_ref, 3e-3);
        check("v9 qgemm_unroll op=3 (inj[8x4])", (const float*)[bi contents], i_ref, 3e-3);
    }

    // Test 8: v9 DFlash 2 FP16 AMX8 SplitK4 GEMM (df_gemm_f16, M=8, N=512, K=2048)
    {
        int M = 8, N = 512, K = 2048;
        std::vector<__fp16> xh((size_t)M * K), wh((size_t)N * K);
        for (auto& v : xh) v = (__fp16)(0.25f * udist(rng));
        for (auto& v : wh) v = (__fp16)(0.1f * udist(rng));
        std::vector<double> ref((size_t)M * N, 0.0);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)(float)wh[(size_t)r * K + k] * (double)(float)xh[(size_t)m * K + k];
                ref[(size_t)m * N + r] = acc;
            }
        id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
        id<MTLBuffer> bw = to_buf(wh.data(), wh.size() * 2);
        id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * N * 4);
        uint32_t Nu = N, Ku = K, Mu = M, inf = 0;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("df_gemm_f16")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2]; [enc setBytes:&Nu length:4 atIndex:3];
        [enc setBytes:&Ku length:4 atIndex:4]; [enc setBytes:&Mu length:4 atIndex:5];
        [enc setBytes:&inf length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        check("v9 df_gemm_f16 AMX8_SK4 (8x512x2048)", (const float*)[bo contents], ref, 2e-3);
    }

    // Test 9: v9 AMX32 LM Head Stage1 + Stage2 Argmax (M=7, V=4096, K=2048)
    {
        int M = 7, V = 4096, K = 2048;
        auto qm = make_q8(V, K, rng, 0.03f);
        std::vector<__fp16> xh((size_t)M * K);
        std::vector<uint32_t> ref_tok(M, 0);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) xh[(size_t)m * K + k] = (__fp16)udist(rng);
            double best_v = -1e30;
            for (int r = 0; r < V; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += qm.F[(size_t)r * K + k] * (double)(float)xh[(size_t)m * K + k];
                if (acc > best_v) { best_v = acc; ref_tok[m] = (uint32_t)r; }
            }
        }
        uint32_t Vu = V, Mu = M, save_lg = 0, n_blks = (V + 31) / 32;
        id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
        id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
        id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
        id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
        id<MTLBuffer> bdm = to_buf(nullptr, 256);
        id<MTLBuffer> bv = to_buf(nullptr, (size_t)M * n_blks * 4);
        id<MTLBuffer> bi = to_buf(nullptr, (size_t)M * n_blks * 4);
        id<MTLBuffer> bot = to_buf(nullptr, M * 4);
        id<MTLBuffer> bov = to_buf(nullptr, M * 4);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("lm_head_smallm_stage1_q8")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:bdm offset:0 atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
        [enc setBuffer:bi offset:0 atIndex:6]; [enc setBytes:&Vu length:4 atIndex:7];
        [enc setBytes:&Mu length:4 atIndex:8]; [enc setBytes:&save_lg length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:get_pso("lm_head_smallm_stage2")];
        [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:bi offset:0 atIndex:1];
        [enc setBuffer:bot offset:0 atIndex:2]; [enc setBuffer:bov offset:0 atIndex:3];
        [enc setBytes:&n_blks length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const uint32_t* gt = (const uint32_t*)[bot contents];
        bool ok = true;
        for (int m = 0; m < M; ++m) if (gt[m] != ref_tok[m]) ok = false;
        printf("[%s] %-36s %d/%d argmax tokens match\n", ok ? "PASS" : "FAIL", "v9 lm_head AMX32 argmax (M=7)", ok ? M : 0, M);
        if (!ok) fails++;
    }

    // Test 10: oQ4e Q4 Routed MoE Gate+Up+SwiGLU & Down (moe_routed8_gate_up_swiglu_q4 + moe_verify_gu_c1_q4 + moe_verify_dn_q4)
    {
        auto make_q4 = [&](int N, int K, float scale_amp) {
            QuantMat m;
            m.W.assign((size_t)N * (K / 8), 0u);
            m.S.resize((size_t)N * (K / 64));
            m.B.resize((size_t)N * (K / 64));
            m.F.resize((size_t)N * K);
            std::uniform_int_distribution<uint32_t> qd(0, 15);
            for (int r = 0; r < N; ++r) {
                for (int g = 0; g < K / 64; ++g) {
                    uint16_t sb = f32_to_bf16(scale_amp * (0.2f + 0.8f * std::abs(udist(rng))));
                    uint16_t bb = f32_to_bf16(-scale_amp * 7.5f * (0.2f + 0.8f * std::abs(udist(rng))));
                    m.S[(size_t)r * (K / 64) + g] = sb;
                    m.B[(size_t)r * (K / 64) + g] = bb;
                    double sc = bf16_to_f32(sb), bi = bf16_to_f32(bb);
                    for (int j = 0; j < 64; ++j) {
                        uint32_t q = qd(rng);
                        int k = g * 64 + j;
                        m.W[(size_t)r * (K / 8) + (k / 8)] |= (q << ((k & 7) * 4));
                        m.F[(size_t)r * K + k] = (double)q * sc + bi;
                    }
                }
            }
            return m;
        };

        auto qg = make_q4(512, 2048, 0.005f);
        auto qu = make_q4(512, 2048, 0.005f);
        auto qd_m = make_q4(2048, 512, 0.005f);
        std::vector<__fp16> xh(2048);
        for (int k = 0; k < 2048; ++k) xh[k] = (__fp16)udist(rng);

        std::vector<double> act_ref(512), dn_ref(2048);
        for (int r = 0; r < 512; ++r) {
            double gv = 0, uv = 0;
            for (int k = 0; k < 2048; ++k) {
                double xv = (double)(float)xh[k];
                gv += qg.F[(size_t)r * 2048 + k] * xv;
                uv += qu.F[(size_t)r * 2048 + k] * xv;
            }
            act_ref[r] = silu_d(gv) * uv;
        }
        std::vector<__fp16> act_h(9 * 512, (__fp16)0.0f);
        for (int r = 0; r < 512; ++r) act_h[r] = (__fp16)(float)act_ref[r];
        for (int r = 0; r < 2048; ++r) {
            double dv = 0;
            for (int k = 0; k < 512; ++k) dv += qd_m.F[(size_t)r * 512 + k] * (double)(float)act_h[k];
            dn_ref[r] = dv * 0.5;
        }

        struct UniqueExp8T { uint32_t eid, cnt, tok[8], slot[8]; };
        std::vector<UniqueExp8T> tiles(192);
        std::memset(tiles.data(), 0, tiles.size() * sizeof(UniqueExp8T));
        tiles[0].eid = 0; tiles[0].cnt = 1; tiles[0].tok[0] = 0; tiles[0].slot[0] = 0;
        tiles[128].eid = 0; tiles[128].cnt = 1; tiles[128].tok[0] = 0; tiles[128].slot[0] = 0;

        float top_w[8] = {0.5f, 0, 0, 0, 0, 0, 0, 0};
        id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
        id<MTLBuffer> bt = to_buf(tiles.data(), tiles.size() * sizeof(UniqueExp8T));
        id<MTLBuffer> bwg = to_buf(qg.W.data(), qg.W.size() * 4), bsg = to_buf(qg.S.data(), qg.S.size() * 2), bbg = to_buf(qg.B.data(), qg.B.size() * 2);
        id<MTLBuffer> bwu = to_buf(qu.W.data(), qu.W.size() * 4), bsu = to_buf(qu.S.data(), qu.S.size() * 2), bbu = to_buf(qu.B.data(), qu.B.size() * 2);
        id<MTLBuffer> bwd = to_buf(qd_m.W.data(), qd_m.W.size() * 4), bsd = to_buf(qd_m.S.data(), qd_m.S.size() * 2), bbd = to_buf(qd_m.B.data(), qd_m.B.size() * 2);
        id<MTLBuffer> bact = to_buf(nullptr, 9 * 512 * 2);
        id<MTLBuffer> btw = to_buf(top_w, sizeof(top_w));
        id<MTLBuffer> bso = to_buf(nullptr, 8 * 2048 * 4);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("moe_verify_gu_c1_q4")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bt offset:0 atIndex:1];
        [enc setBuffer:bwg offset:0 atIndex:2]; [enc setBuffer:bsg offset:0 atIndex:3]; [enc setBuffer:bbg offset:0 atIndex:4];
        [enc setBuffer:bwu offset:0 atIndex:5]; [enc setBuffer:bsu offset:0 atIndex:6]; [enc setBuffer:bbu offset:0 atIndex:7];
        [enc setBuffer:bact offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:get_pso("moe_verify_dn_q4")];
        [enc setBuffer:bact offset:0 atIndex:0]; [enc setBuffer:bt offset:0 atIndex:1];
        [enc setBuffer:btw offset:0 atIndex:2];
        [enc setBuffer:bwd offset:0 atIndex:3]; [enc setBuffer:bsd offset:0 atIndex:4]; [enc setBuffer:bbd offset:0 atIndex:5];
        [enc setBuffer:bso offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        std::vector<float> got_act(512);
        const __fp16* ah = (const __fp16*)[bact contents];
        for (int r = 0; r < 512; ++r) got_act[r] = (float)ah[r];
        check("oQ4e moe_verify_gu_c1_q4", got_act.data(), act_ref, 3e-3);
        check("oQ4e moe_verify_dn_q4", (const float*)[bso contents], dn_ref, 3e-3);
    }

    // Test 11: oQ4e Q6 LM Head (lm_head_argmax_stage1_q6 + lm_head_smallm_stage1_q6, M=5, V=1024, K=2048)
    {
        int M = 5, V = 1024, K = 2048;
        QuantMat m;
        m.W.assign((size_t)V * 384, 0u);
        m.S.resize((size_t)V * 32);
        m.B.resize((size_t)V * 32);
        m.F.resize((size_t)V * K);
        std::uniform_int_distribution<uint32_t> qd(0, 63);
        for (int r = 0; r < V; ++r) {
            for (int g = 0; g < 32; ++g) {
                uint16_t sb = f32_to_bf16(0.001f * (0.2f + 0.8f * std::abs(udist(rng))));
                uint16_t bb = f32_to_bf16(-0.001f * 31.5f * (0.2f + 0.8f * std::abs(udist(rng))));
                m.S[(size_t)r * 32 + g] = sb;
                m.B[(size_t)r * 32 + g] = bb;
                double sc = bf16_to_f32(sb), bi = bf16_to_f32(bb);
                for (int sub = 0; sub < 4; ++sub) {
                    uint32_t q[16];
                    for (int j = 0; j < 16; ++j) {
                        q[j] = qd(rng);
                        m.F[(size_t)r * K + g * 64 + sub * 16 + j] = (double)q[j] * sc + bi;
                    }
                    uint32_t w0 = q[0] | (q[1] << 6) | (q[2] << 12) | (q[3] << 18) | (q[4] << 24) | ((q[5] & 3u) << 30);
                    uint32_t w1 = (q[5] >> 2) | (q[6] << 4) | (q[7] << 10) | (q[8] << 16) | (q[9] << 22) | ((q[10] & 15u) << 28);
                    uint32_t w2 = (q[10] >> 4) | (q[11] << 2) | (q[12] << 8) | (q[13] << 14) | (q[14] << 20) | (q[15] << 26);
                    size_t wo = (size_t)r * 384 + g * 12 + sub * 3;
                    m.W[wo] = w0; m.W[wo + 1] = w1; m.W[wo + 2] = w2;
                }
            }
        }
        std::vector<__fp16> xh((size_t)M * K);
        std::vector<double> lg_ref((size_t)M * V, 0.0);
        for (int mi = 0; mi < M; ++mi) {
            for (int k = 0; k < K; ++k) xh[(size_t)mi * K + k] = (__fp16)udist(rng);
            for (int r = 0; r < V; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += m.F[(size_t)r * K + k] * (double)(float)xh[(size_t)mi * K + k];
                lg_ref[(size_t)mi * V + r] = acc;
            }
        }
        id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
        id<MTLBuffer> bw = to_buf(m.W.data(), m.W.size() * 4);
        id<MTLBuffer> bs = to_buf(m.S.data(), m.S.size() * 2);
        id<MTLBuffer> bb = to_buf(m.B.data(), m.B.size() * 2);
        id<MTLBuffer> blg1 = to_buf(nullptr, (size_t)V * 4);
        id<MTLBuffer> blgm = to_buf(nullptr, (size_t)M * V * 4);
        id<MTLBuffer> bv = to_buf(nullptr, (size_t)M * 1024 * 4);
        id<MTLBuffer> bi = to_buf(nullptr, (size_t)M * 1024 * 4);
        uint32_t Vu = V, Mu = M, save_lg = 1;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:get_pso("lm_head_argmax_stage1_q6")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:blg1 offset:0 atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
        [enc setBuffer:bi offset:0 atIndex:6]; [enc setBytes:&Vu length:4 atIndex:7];
        [enc setBytes:&save_lg length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((V + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:get_pso("lm_head_smallm_stage1_q6")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:blgm offset:0 atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
        [enc setBuffer:bi offset:0 atIndex:6]; [enc setBytes:&Vu length:4 atIndex:7];
        [enc setBytes:&Mu length:4 atIndex:8]; [enc setBytes:&save_lg length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((V + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        std::vector<double> lg0(lg_ref.begin(), lg_ref.begin() + V);
        check("oQ4e lm_head_argmax_stage1_q6", (const float*)[blg1 contents], lg0, 3e-3);
        check("oQ4e lm_head_smallm_stage1_q6 (M=5)", (const float*)[blgm contents], lg_ref, 3e-3);
    }

    // =========================================================================
    // NemoChonk (Mistral 5 Nano) Metal 3.0 Kernel Parity Tests
    // =========================================================================
    {
        std::string nc_src = read_txt("src/models/nemochonk/kernels.metal");
        NSError* nc_err = nil;
        id<MTLLibrary> nc_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:nc_src.c_str()]
                                                  options:opts error:&nc_err];
        if (!nc_lib) {
            fprintf(stderr, "NemoChonk Metal compile error:\n%s\n", [[nc_err localizedDescription] UTF8String]);
            return 1;
        }
        auto nc_pso = [&](const char* name) {
            id<MTLFunction> fn = [nc_lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) { fprintf(stderr, "NemoChonk PSO fail %s: %s\n", name, [[e localizedDescription] UTF8String]); exit(1); }
            return p;
        };

        // Test 12: Native OCP MXFP4 (E2M1 + UE8M0) Switch-MLP w1 + clamped_squared_relu + w2_reduce
        {
            static const double E2M1[16] = {
                 0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
            };
            auto ue8m0_d = [](uint8_t e) -> double {
                return std::ldexp(1.0, (int)e - 127);
            };
            auto cl_sq_relu = [](double x, double lim) -> double {
                if (lim > 0.0) x = lim * std::tanh(x / lim);
                x = std::max(x, 0.0);
                return x * x;
            };

            const int E = 16, L = 768, H = 256, M = 2; // compact E & H for fast exact FP64 check
            std::uniform_int_distribution<int> nib_d(0, 15);
            std::uniform_int_distribution<int> exp_d(120, 125); // scales 2^-7 .. 2^-2

            std::vector<uint32_t> w1((size_t)E * H * (L / 8));
            std::vector<uint8_t>  s1((size_t)E * H * (L / 32));
            std::vector<double>   f1((size_t)E * H * L);
            for (int e = 0; e < E; ++e)
                for (int r = 0; r < H; ++r)
                    for (int g = 0; g < L / 32; ++g) {
                        uint8_t se = (uint8_t)exp_d(rng);
                        s1[((size_t)e * H + r) * (L / 32) + g] = se;
                        double sc = ue8m0_d(se);
                        for (int w = 0; w < 4; ++w) {
                            uint32_t pack = 0;
                            for (int k = 0; k < 8; ++k) {
                                int n = nib_d(rng);
                                pack |= ((uint32_t)n << (4 * k));
                                f1[((size_t)e * H + r) * L + g * 32 + w * 8 + k] = E2M1[n] * sc;
                            }
                            w1[((size_t)e * H + r) * (L / 8) + g * 4 + w] = pack;
                        }
                    }

            std::vector<uint32_t> w2((size_t)E * L * (H / 8));
            std::vector<uint8_t>  s2((size_t)E * L * (H / 32));
            std::vector<double>   f2((size_t)E * L * H);
            for (int e = 0; e < E; ++e)
                for (int r = 0; r < L; ++r)
                    for (int g = 0; g < H / 32; ++g) {
                        uint8_t se = (uint8_t)exp_d(rng);
                        s2[((size_t)e * L + r) * (H / 32) + g] = se;
                        double sc = ue8m0_d(se);
                        for (int w = 0; w < 4; ++w) {
                            uint32_t pack = 0;
                            for (int k = 0; k < 8; ++k) {
                                int n = nib_d(rng);
                                pack |= ((uint32_t)n << (4 * k));
                                f2[((size_t)e * L + r) * H + g * 32 + w * 8 + k] = E2M1[n] * sc;
                            }
                            w2[((size_t)e * L + r) * (H / 8) + g * 4 + w] = pack;
                        }
                    }

            std::vector<__fp16> lat((size_t)M * L);
            for (auto& v : lat) v = (__fp16)(0.3f * udist(rng));
            std::vector<uint32_t> eidx((size_t)M * 10);
            std::vector<float> esc((size_t)M * 10);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < 10; ++k) {
                    eidx[(size_t)m * 10 + k] = (uint32_t)((m * 5 + k) % E);
                    esc[(size_t)m * 10 + k]  = 0.316f;
                }

            std::vector<double> mid_ref((size_t)M * 10 * H, 0.0);
            std::vector<double> out_ref((size_t)M * L, 0.0);
            for (int m = 0; m < M; ++m) {
                for (int ks = 0; ks < 10; ++ks) {
                    uint32_t eid = eidx[(size_t)m * 10 + ks];
                    for (int r = 0; r < H; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < L; ++k)
                            acc += f1[((size_t)eid * H + r) * L + k] * (double)(float)lat[(size_t)m * L + k];
                        mid_ref[((size_t)m * 10 + ks) * H + r] = cl_sq_relu(acc, 16.0);
                    }
                    for (int r = 0; r < L; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < H; ++k) {
                            double mv = (double)(float)(__fp16)mid_ref[((size_t)m * 10 + ks) * H + k];
                            acc += f2[((size_t)eid * L + r) * H + k] * mv;
                        }
                        out_ref[(size_t)m * L + r] += acc * (double)esc[(size_t)m * 10 + ks];
                    }
                }
            }

            id<MTLBuffer> blat = to_buf(lat.data(), lat.size() * 2);
            id<MTLBuffer> bw1  = to_buf(w1.data(), w1.size() * 4);
            id<MTLBuffer> bs1  = to_buf(s1.data(), s1.size());
            id<MTLBuffer> bw2  = to_buf(w2.data(), w2.size() * 4);
            id<MTLBuffer> bs2  = to_buf(s2.data(), s2.size());
            id<MTLBuffer> bidx = to_buf(eidx.data(), eidx.size() * 4);
            id<MTLBuffer> bsc  = to_buf(esc.data(), esc.size() * 4);
            id<MTLBuffer> bmid = to_buf(nullptr, (size_t)M * 10 * H * 2);
            id<MTLBuffer> bout = to_buf(nullptr, (size_t)M * L * 4);

            uint32_t Hu = H, Lu = L; float cl = 16.0f;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:nc_pso("nc_moe_mxfp4_w1_act")];
            [enc setBuffer:blat offset:0 atIndex:0]; [enc setBuffer:bw1 offset:0 atIndex:1];
            [enc setBuffer:bs1 offset:0 atIndex:2];  [enc setBuffer:bidx offset:0 atIndex:3];
            [enc setBuffer:bmid offset:0 atIndex:4]; [enc setBytes:&Hu length:4 atIndex:5];
            [enc setBytes:&Lu length:4 atIndex:6];   [enc setBytes:&cl length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((H + 1) / 2, 10, M) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:nc_pso("nc_moe_mxfp4_w2_reduce")];
            [enc setBuffer:bmid offset:0 atIndex:0]; [enc setBuffer:bw2 offset:0 atIndex:1];
            [enc setBuffer:bs2 offset:0 atIndex:2];  [enc setBuffer:bidx offset:0 atIndex:3];
            [enc setBuffer:bsc offset:0 atIndex:4];  [enc setBuffer:bout offset:0 atIndex:5];
            [enc setBytes:&Lu length:4 atIndex:6];   [enc setBytes:&Hu length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((L + 1) / 2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            std::vector<float> mid_got((size_t)M * 10 * H);
            std::vector<double> mid_ref_h(mid_ref.size());
            const __fp16* mh = (const __fp16*)[bmid contents];
            for (size_t i = 0; i < mid_got.size(); ++i) {
                mid_got[i] = (float)mh[i];
                mid_ref_h[i] = (double)(float)(__fp16)mid_ref[i];
            }
            check("NemoChonk MXFP4 w1+clamped_sq_relu", mid_got.data(), mid_ref_h, 5e-3);
            check("NemoChonk MXFP4 w2_reduce (M=2)", (const float*)[bout contents], out_ref, 5e-3);
        }

        // Test 13: GDP 3-Householder Recurrent Scan + Zero-Copy MTP Snapshot parity
        {
            const int H = 24, Dk = 128, Dv = 64, R = 3, M = 3;
            const int d_q = H * Dk, d_k = R * H * Dk, conv_dim = d_q + d_k + R * H * Dv;
            std::vector<float> mixed((size_t)M * conv_dim);
            for (auto& v : mixed) v = 0.08f * udist(rng);
            std::vector<float> gtok((size_t)M * H, 0.92f);
            std::vector<float> beta((size_t)M * R * H, 0.25f);
            std::vector<float> st_init((size_t)H * Dv * Dk);
            for (auto& v : st_init) v = 0.05f * udist(rng);

            // FP64 reference
            std::vector<double> st((size_t)H * Dv * Dk);
            for (size_t i = 0; i < st.size(); ++i) st[i] = st_init[i];
            std::vector<double> y_ref((size_t)M * H * Dv, 0.0);
            std::vector<double> snap1_ref;
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < H; ++h) {
                    double g = gtok[(size_t)m * H + h];
                    for (int dv = 0; dv < Dv; ++dv) {
                        double* row = &st[((size_t)h * Dv + dv) * Dk];
                        for (int dk = 0; dk < Dk; ++dk) row[dk] *= g;
                        for (int r = 0; r < R; ++r) {
                            const float* kv = &mixed[(size_t)m * conv_dim + d_q + ((size_t)r * H + h) * Dk];
                            double kv_mem = 0.0;
                            for (int dk = 0; dk < Dk; ++dk) kv_mem += row[dk] * kv[dk];
                            double v_val = mixed[(size_t)m * conv_dim + d_q + d_k + ((size_t)r * H + h) * Dv + dv];
                            double b_val = beta[((size_t)m * R + r) * H + h];
                            double delta = (v_val - kv_mem) * b_val;
                            for (int dk = 0; dk < Dk; ++dk) row[dk] += kv[dk] * delta;
                        }
                        const float* qv = &mixed[(size_t)m * conv_dim + (size_t)h * Dk];
                        double out = 0.0;
                        for (int dk = 0; dk < Dk; ++dk) out += row[dk] * qv[dk];
                        y_ref[((size_t)m * H + h) * Dv + dv] = out;
                    }
                }
                if (m == 1) snap1_ref = st;
            }

            id<MTLBuffer> bmix  = to_buf(mixed.data(), mixed.size() * 4);
            id<MTLBuffer> bg    = to_buf(gtok.data(), gtok.size() * 4);
            id<MTLBuffer> bb    = to_buf(beta.data(), beta.size() * 4);
            id<MTLBuffer> bst   = to_buf(st_init.data(), st_init.size() * 4);
            id<MTLBuffer> bsnap = to_buf(nullptr, (size_t)M * st_init.size() * 4);
            id<MTLBuffer> by    = to_buf(nullptr, y_ref.size() * 4);
            uint32_t Mu = M, smode = 1;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:nc_pso("nc_gdp_householder_scan")];
            [enc setBuffer:bmix offset:0 atIndex:0];  [enc setBuffer:bg offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2];    [enc setBuffer:bst offset:0 atIndex:3];
            [enc setBuffer:bsnap offset:0 atIndex:4]; [enc setBuffer:by offset:0 atIndex:5];
            [enc setBytes:&Mu length:4 atIndex:6];    [enc setBytes:&smode length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Dv / 4, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            check("NemoChonk GDP 3-Householder scan (M=3)", (const float*)[by contents], y_ref, 1e-5);
            check("NemoChonk GDP snap[1] rollback parity",
                  (const float*)[bsnap contents] + st_init.size(), snap1_ref, 1e-5);
        }

        // Test 14: WideResidual Read+RMSNorm & LatentMoE Top-10 Router parity
        {
            const int D = 3072;
            std::vector<float> streams(3 * D);
            std::vector<uint16_t> nw(D);
            for (auto& v : streams) v = udist(rng);
            for (auto& w : nw) w = f32_to_bf16(0.5f + 0.5f * udist(rng));
            float rw[4] = {0.25f, 0.35f, 0.40f, 0.0f};
            std::vector<double> ref(D);
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                double s = streams[d] * rw[0] + streams[D + d] * rw[1] + streams[2 * D + d] * rw[2];
                ref[d] = s;
                ss += s * s;
            }
            double ir = 1.0 / std::sqrt(ss / D + 1e-5);
            for (int d = 0; d < D; ++d) ref[d] = ref[d] * ir * bf16_to_f32(nw[d]);

            id<MTLBuffer> bs = to_buf(streams.data(), streams.size() * 4);
            id<MTLBuffer> bn = to_buf(nw.data(), nw.size() * 2);
            id<MTLBuffer> bh = to_buf(nullptr, D * 2);
            id<MTLBuffer> bf = to_buf(nullptr, D * 4);
            uint32_t Du = D, wf = 1; float eps = 1e-5f;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:nc_pso("nc_wide_read_rms_norm")];
            [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:bn offset:0 atIndex:1];
            [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bf offset:0 atIndex:3];
            [enc setBytes:rw length:16 atIndex:4]; [enc setBytes:&Du length:4 atIndex:5];
            [enc setBytes:&eps length:4 atIndex:6]; [enc setBytes:&wf length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            check("NemoChonk WideResidual read+RMSNorm", (const float*)[bf contents], ref, 1e-5);
        }

        // Test 15: LatentMoE Top-10 Router + LayerNorm + DSA Dense MQA parity
        {
            std::vector<float> logits(512), rbias(512);
            for (int i = 0; i < 512; ++i) { logits[i] = 2.0f * udist(rng); rbias[i] = 0.1f * udist(rng); }
            std::vector<int> perm(512);
            std::iota(perm.begin(), perm.end(), 0);
            std::vector<double> probs(512), sel(512);
            for (int i = 0; i < 512; ++i) {
                probs[i] = sig_d(logits[i]);
                sel[i] = probs[i] + rbias[i];
            }
            std::sort(perm.begin(), perm.end(), [&](int a, int b) { return sel[a] > sel[b]; });
            double sum_p = 0.0;
            for (int k = 0; k < 10; ++k) sum_p += probs[perm[k]];
            std::vector<double> sc_ref(10);
            for (int k = 0; k < 10; ++k) sc_ref[k] = (probs[perm[k]] / (sum_p + 1e-20)) * 3.16;

            id<MTLBuffer> bl = to_buf(logits.data(), 512 * 4);
            id<MTLBuffer> br = to_buf(rbias.data(), 512 * 4);
            id<MTLBuffer> bi = to_buf(nullptr, 10 * 4);
            id<MTLBuffer> bs = to_buf(nullptr, 10 * 4);
            float rscale = 3.16f; uint32_t nw = 1, blg = 0;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:nc_pso("nc_moe_router_topk10")];
            [enc setBuffer:bl offset:0 atIndex:0]; [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:bi offset:0 atIndex:2]; [enc setBuffer:bs offset:0 atIndex:3];
            [enc setBytes:&rscale length:4 atIndex:4]; [enc setBytes:&nw length:4 atIndex:5];
            [enc setBytes:&blg length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const uint32_t* gidx = (const uint32_t*)[bi contents];
            bool idx_ok = true;
            for (int k = 0; k < 10; ++k) if ((int)gidx[k] != perm[k]) idx_ok = false;
            printf("[%s] %-36s %s\n", idx_ok ? "PASS" : "FAIL", "NemoChonk MoE router top10 (indices)",
                   idx_ok ? "top10 indices match" : "MISMATCH");
            if (!idx_ok) ++fails;
            check("NemoChonk MoE router top10 (scores)", (const float*)[bs contents], sc_ref, 1e-5);

            // LayerNorm (D=128)
            std::vector<float> ln_in(128);
            std::vector<uint16_t> ln_w(128), ln_b(128);
            double mean = 0.0;
            for (int i = 0; i < 128; ++i) {
                ln_in[i] = udist(rng);
                ln_w[i] = f32_to_bf16(0.8f + 0.2f * udist(rng));
                ln_b[i] = f32_to_bf16(0.1f * udist(rng));
                mean += ln_in[i];
            }
            mean /= 128.0;
            double var = 0.0;
            for (int i = 0; i < 128; ++i) { double d = ln_in[i] - mean; var += d * d; }
            double istd = 1.0 / std::sqrt(var / 128.0 + 1e-6);
            std::vector<double> ln_ref(128);
            for (int i = 0; i < 128; ++i) ln_ref[i] = (ln_in[i] - mean) * istd * bf16_to_f32(ln_w[i]) + bf16_to_f32(ln_b[i]);
            id<MTLBuffer> blin = to_buf(ln_in.data(), 128 * 4);
            id<MTLBuffer> blw  = to_buf(ln_w.data(), 128 * 2);
            id<MTLBuffer> blb  = to_buf(ln_b.data(), 128 * 2);
            id<MTLBuffer> blo  = to_buf(nullptr, 128 * 2);
            uint32_t Du = 128, ih = 0; float leps = 1e-6f;
            cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:nc_pso("nc_layer_norm")];
            [enc setBuffer:blin offset:0 atIndex:0]; [enc setBuffer:blw offset:0 atIndex:1];
            [enc setBuffer:blb offset:0 atIndex:2];  [enc setBuffer:blo offset:0 atIndex:3];
            [enc setBytes:&Du length:4 atIndex:4];   [enc setBytes:&leps length:4 atIndex:5];
            [enc setBytes:&ih length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            std::vector<float> ln_got(128);
            const __fp16* lh = (const __fp16*)[blo contents];
            for (int i = 0; i < 128; ++i) ln_got[i] = (float)lh[i];
            check("NemoChonk LayerNorm (D=128)", ln_got.data(), ln_ref, 2e-3);
        }

        // Test 16: NemoChonk GPU Exact 32-bit Radix Top-2048 DSA + Small-M Q8/BF16 + Grouped MXFP4 MoE
        {
            // 16a. Small-M Weight-Reuse Q8 GEMV (M=3, N=512, K=768)
            {
                const int M = 3, N = 512, K = 768;
                auto qm = make_q8(N, K, rng, 0.05f);
                std::vector<__fp16> xh((size_t)M * K);
                for (auto& v : xh) v = (__fp16)(2.0f * udist(rng));
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; ++m)
                    for (int r = 0; r < N; ++r)
                        for (int k = 0; k < K; ++k)
                            ref[(size_t)m * N + r] += qm.F[(size_t)r * K + k] * (double)(float)xh[(size_t)m * K + k];

                id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
                id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
                id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
                id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
                id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * N * 4);
                uint32_t Nu = N, Ku = K, Mu = M, op = 0, os = N, oc = 0;
                float cl = 16.0f;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:nc_pso("nc_qgemv_q8_smallm")];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                [enc setBuffer:bo offset:0 atIndex:4]; [enc setBytes:&Nu length:4 atIndex:5];
                [enc setBytes:&Ku length:4 atIndex:6]; [enc setBytes:&Mu length:4 atIndex:7];
                [enc setBytes:&op length:4 atIndex:8]; [enc setBytes:&cl length:4 atIndex:9];
                [enc setBytes:&os length:4 atIndex:10]; [enc setBytes:&oc length:4 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((N + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                check("NemoChonk nc_qgemv_q8_smallm (M=3)", (const float*)[bo contents], ref, 3e-3);
            }

            // 16b. Small-M Weight-Reuse BF16 GEMV (M=3, N=128, K=512)
            {
                const int M = 3, N = 128, K = 512;
                std::vector<__fp16> xh((size_t)M * K);
                std::vector<uint16_t> wb((size_t)N * K);
                for (auto& v : xh) v = (__fp16)udist(rng);
                for (auto& v : wb) v = f32_to_bf16(0.2f * udist(rng));
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; ++m)
                    for (int r = 0; r < N; ++r)
                        for (int k = 0; k < K; ++k)
                            ref[(size_t)m * N + r] += (double)bf16_to_f32(wb[(size_t)r * K + k]) * (double)(float)xh[(size_t)m * K + k];

                id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
                id<MTLBuffer> bw = to_buf(wb.data(), wb.size() * 2);
                id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * N * 4);
                uint32_t Nu = N, Ku = K, Mu = M;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:nc_pso("nc_bf16_gemm_smallm")];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bo offset:0 atIndex:2]; [enc setBytes:&Nu length:4 atIndex:3];
                [enc setBytes:&Ku length:4 atIndex:4]; [enc setBytes:&Mu length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                check("NemoChonk nc_bf16_gemm_smallm (M=3)", (const float*)[bo contents], ref, 3e-3);
            }

            // 16c. Unique-Expert Grouped MXFP4 MoE + Fused Reduce+RMSNorm (M=3 with overlapping experts!)
            {
                const int M = 3, E = 32, L = 768, H = 256;
                static const float e2m1_lut[16] = {
                    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
                };
                auto make_mxfp4 = [&](int rows, int cols, std::vector<uint32_t>& W, std::vector<uint8_t>& S, std::vector<double>& F) {
                    int ng = cols / 32, ku = cols / 8;
                    W.resize((size_t)E * rows * ku);
                    S.resize((size_t)E * rows * ng);
                    F.resize((size_t)E * rows * cols);
                    std::uniform_int_distribution<int> nib(0, 15);
                    std::uniform_int_distribution<int> expd(121, 124);
                    for (int e = 0; e < E; ++e) {
                        for (int r = 0; r < rows; ++r) {
                            for (int g = 0; g < ng; ++g) {
                                uint8_t se = (uint8_t)expd(rng);
                                S[((size_t)e * rows + r) * ng + g] = se;
                                uint32_t sb = (uint32_t)se << 23;
                                float sf; std::memcpy(&sf, &sb, 4);
                                for (int w = 0; w < 4; ++w) {
                                    uint32_t pack = 0;
                                    for (int j = 0; j < 8; ++j) {
                                        int code = nib(rng);
                                        pack |= ((uint32_t)code << (j * 4));
                                        F[((size_t)e * rows + r) * cols + g * 32 + w * 8 + j] = (double)e2m1_lut[code] * (double)sf;
                                    }
                                    W[((size_t)e * rows + r) * ku + g * 4 + w] = pack;
                                }
                            }
                        }
                    }
                };
                std::vector<uint32_t> w1, w2; std::vector<uint8_t> s1, s2; std::vector<double> f1, f2;
                make_mxfp4(H, L, w1, s1, f1);
                make_mxfp4(L, H, w2, s2, f2);
                std::vector<__fp16> lat((size_t)M * L);
                for (auto& v : lat) v = (__fp16)(0.4f * udist(rng));
                std::vector<uint16_t> nw(L);
                for (auto& v : nw) v = f32_to_bf16(0.8f + 0.3f * udist(rng));
                // Deliberate heavy expert overlap across M=3!
                std::vector<uint32_t> eidx = {
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                    0, 1, 2, 3, 10, 11, 12, 13, 14, 15,
                    0, 2, 4, 10, 12, 16, 17, 18, 19, 20
                };
                std::vector<float> esc((size_t)M * 10);
                for (auto& v : esc) v = 0.2f + 0.1f * std::fabs(udist(rng));

                auto cl_sq_relu = [](double x, double lim) {
                    x = lim * std::tanh(x / lim);
                    if (x < 0.0) x = 0.0;
                    return x * x;
                };
                std::vector<double> out_ref((size_t)M * L, 0.0);
                for (int m = 0; m < M; ++m) {
                    std::vector<double> sumv(L, 0.0);
                    for (int ks = 0; ks < 10; ++ks) {
                        uint32_t eid = eidx[(size_t)m * 10 + ks];
                        std::vector<double> mid(H);
                        for (int r = 0; r < H; ++r) {
                            double acc = 0.0;
                            for (int k = 0; k < L; ++k)
                                acc += f1[((size_t)eid * H + r) * L + k] * (double)(float)lat[(size_t)m * L + k];
                            mid[r] = (double)(float)(__fp16)cl_sq_relu(acc, 16.0);
                        }
                        for (int r = 0; r < L; ++r) {
                            double acc = 0.0;
                            for (int k = 0; k < H; ++k) acc += f2[((size_t)eid * L + r) * H + k] * mid[k];
                            sumv[r] += acc * (double)esc[(size_t)m * 10 + ks];
                        }
                    }
                    double ss = 0.0;
                    for (int r = 0; r < L; ++r) ss += sumv[r] * sumv[r];
                    double ir = 1.0 / std::sqrt(ss / L + 1e-5);
                    for (int r = 0; r < L; ++r) out_ref[(size_t)m * L + r] = sumv[r] * ir * bf16_to_f32(nw[r]);
                }

                id<MTLBuffer> blat = to_buf(lat.data(), lat.size() * 2);
                id<MTLBuffer> bw1  = to_buf(w1.data(), w1.size() * 4);
                id<MTLBuffer> bs1  = to_buf(s1.data(), s1.size());
                id<MTLBuffer> bw2  = to_buf(w2.data(), w2.size() * 4);
                id<MTLBuffer> bs2  = to_buf(s2.data(), s2.size());
                id<MTLBuffer> bidx = to_buf(eidx.data(), eidx.size() * 4);
                id<MTLBuffer> bsc  = to_buf(esc.data(), esc.size() * 4);
                id<MTLBuffer> bnw  = to_buf(nw.data(), nw.size() * 2);
                id<MTLBuffer> btil = to_buf(nullptr, 80 * 72);
                id<MTLBuffer> bi1  = to_buf(nullptr, 12);
                id<MTLBuffer> bi2  = to_buf(nullptr, 12);
                id<MTLBuffer> bmid = to_buf(nullptr, (size_t)M * 10 * H * 2);
                id<MTLBuffer> bprt = to_buf(nullptr, (size_t)M * 10 * L * 4);
                id<MTLBuffer> bout = to_buf(nullptr, (size_t)M * L * 2);

                uint32_t Mu = M, Hu = H, Lu = L; float cl = 16.0f, eps = 1e-5f;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:nc_pso("nc_moe_group_unique")];
                [enc setBuffer:bidx offset:0 atIndex:0]; [enc setBuffer:btil offset:0 atIndex:1];
                [enc setBuffer:bi1 offset:0 atIndex:2];  [enc setBuffer:bi2 offset:0 atIndex:3];
                [enc setBytes:&Mu length:4 atIndex:4];   [enc setBytes:&Hu length:4 atIndex:5];
                [enc setBytes:&Lu length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_moe_mxfp4_w1_grouped")];
                [enc setBuffer:blat offset:0 atIndex:0]; [enc setBuffer:bw1 offset:0 atIndex:1];
                [enc setBuffer:bs1 offset:0 atIndex:2];  [enc setBuffer:btil offset:0 atIndex:3];
                [enc setBuffer:bmid offset:0 atIndex:4]; [enc setBytes:&Hu length:4 atIndex:5];
                [enc setBytes:&Lu length:4 atIndex:6];   [enc setBytes:&cl length:4 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:bi1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_moe_mxfp4_w2_grouped")];
                [enc setBuffer:bmid offset:0 atIndex:0]; [enc setBuffer:bw2 offset:0 atIndex:1];
                [enc setBuffer:bs2 offset:0 atIndex:2];  [enc setBuffer:btil offset:0 atIndex:3];
                [enc setBuffer:bprt offset:0 atIndex:4]; [enc setBytes:&Lu length:4 atIndex:5];
                [enc setBytes:&Hu length:4 atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:bi2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_moe_w2_reduce_norm")];
                [enc setBuffer:bprt offset:0 atIndex:0]; [enc setBuffer:bsc offset:0 atIndex:1];
                [enc setBuffer:bnw offset:0 atIndex:2];  [enc setBuffer:bout offset:0 atIndex:3];
                [enc setBytes:&Lu length:4 atIndex:4];   [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                std::vector<float> got((size_t)M * L);
                const __fp16* oh = (const __fp16*)[bout contents];
                for (size_t i = 0; i < got.size(); ++i) got[i] = (float)oh[i];
                check("NemoChonk Grouped MXFP4 MoE+Norm (M=3)", got.data(), out_ref, 5e-3);
            }

            // 16d. GPU Exact 32-bit Radix Top-2048 DSA (M=3, kv_len=8192, including heavy ties!)
            {
                const uint32_t M = 3, pos_base = 8189, kv_stride = pos_base + M, topk = 2048;
                const uint32_t G = 32;
                std::vector<__fp16> q_idx((size_t)M * 4 * 128);
                std::vector<float>  w_idx((size_t)M * 4);
                std::vector<__fp16> k_cache((size_t)kv_stride * 128);
                for (auto& v : q_idx) v = (__fp16)(0.5f * udist(rng));
                for (auto& v : w_idx) v = 0.5f + 0.5f * udist(rng);
                for (uint32_t t = 0; t < kv_stride; ++t) {
                    // Make ~40% of positions exact zero vectors to stress exact tie handling!
                    bool z = (t % 5 == 0 || t % 5 == 1);
                    for (uint32_t d = 0; d < 128; ++d) {
                        k_cache[(size_t)t * 128 + d] = z ? (__fp16)0.0f : (__fp16)(0.5f * udist(rng));
                    }
                }

                id<MTLBuffer> bq = to_buf(q_idx.data(), q_idx.size() * 2);
                id<MTLBuffer> bw = to_buf(w_idx.data(), w_idx.size() * 4);
                id<MTLBuffer> bk = to_buf(k_cache.data(), k_cache.size() * 2);
                id<MTLBuffer> bkeys = to_buf(nullptr, (size_t)M * kv_stride * 4);
                id<MTLBuffer> bh1   = to_buf(nullptr, (size_t)M * 2048 * 4);
                id<MTLBuffer> bh2   = to_buf(nullptr, (size_t)M * 2048 * 4);
                id<MTLBuffer> bh3   = to_buf(nullptr, (size_t)M * 1024 * 4);
                id<MTLBuffer> bst   = to_buf(nullptr, (size_t)M * 64);
                id<MTLBuffer> bout  = to_buf(nullptr, (size_t)M * topk * 4);

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t pb = pos_base, ks = kv_stride, Mu = M, Gu = G, tk = topk;

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_clear")];
                [enc setBuffer:bh1 offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_indexer_scores_hist1")];
                [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bk offset:0 atIndex:2]; [enc setBuffer:bkeys offset:0 atIndex:3];
                [enc setBuffer:bh1 offset:0 atIndex:4]; [enc setBytes:&pb length:4 atIndex:5];
                [enc setBytes:&ks length:4 atIndex:6]; [enc setBytes:&Mu length:4 atIndex:7];
                [enc setBytes:&Gu length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_scan1")];
                [enc setBuffer:bh1 offset:0 atIndex:0]; [enc setBuffer:bh2 offset:0 atIndex:1];
                [enc setBuffer:bst offset:0 atIndex:2]; [enc setBytes:&pb length:4 atIndex:3];
                [enc setBytes:&tk length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_hist2")];
                [enc setBuffer:bkeys offset:0 atIndex:0]; [enc setBuffer:bst offset:0 atIndex:1];
                [enc setBuffer:bh2 offset:0 atIndex:2];   [enc setBytes:&pb length:4 atIndex:3];
                [enc setBytes:&ks length:4 atIndex:4];    [enc setBytes:&tk length:4 atIndex:5];
                [enc setBytes:&Gu length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_scan2")];
                [enc setBuffer:bh2 offset:0 atIndex:0]; [enc setBuffer:bh3 offset:0 atIndex:1];
                [enc setBuffer:bst offset:0 atIndex:2]; [enc setBytes:&pb length:4 atIndex:3];
                [enc setBytes:&tk length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_hist3")];
                [enc setBuffer:bkeys offset:0 atIndex:0]; [enc setBuffer:bst offset:0 atIndex:1];
                [enc setBuffer:bh3 offset:0 atIndex:2];   [enc setBytes:&pb length:4 atIndex:3];
                [enc setBytes:&ks length:4 atIndex:4];    [enc setBytes:&tk length:4 atIndex:5];
                [enc setBytes:&Gu length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_scan3")];
                [enc setBuffer:bh3 offset:0 atIndex:0]; [enc setBuffer:bst offset:0 atIndex:1];
                [enc setBytes:&pb length:4 atIndex:2];  [enc setBytes:&tk length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:nc_pso("nc_dsa_topk_collect")];
                [enc setBuffer:bkeys offset:0 atIndex:0]; [enc setBuffer:bst offset:0 atIndex:1];
                [enc setBuffer:bout offset:0 atIndex:2];  [enc setBytes:&pb length:4 atIndex:3];
                [enc setBytes:&ks length:4 atIndex:4];    [enc setBytes:&tk length:4 atIndex:5];
                [enc setBytes:&Gu length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                // Verify bit-exact top-2048 against GPU keys sorted on CPU!
                const uint32_t* all_keys = (const uint32_t*)[bkeys contents];
                const uint32_t* got_idx  = (const uint32_t*)[bout contents];
                bool topk_ok = true;
                for (uint32_t m = 0; m < M; ++m) {
                    uint32_t kv_len = pos_base + m + 1;
                    std::vector<uint32_t> sorted_keys(all_keys + (size_t)m * kv_stride,
                                                      all_keys + (size_t)m * kv_stride + kv_len);
                    std::nth_element(sorted_keys.begin(), sorted_keys.begin() + topk - 1, sorted_keys.end(), std::greater<uint32_t>());
                    uint32_t kth_key = sorted_keys[topk - 1];
                    uint32_t ref_strict = 0;
                    for (uint32_t t = 0; t < kv_len; ++t) if (all_keys[(size_t)m * kv_stride + t] > kth_key) ++ref_strict;

                    std::vector<uint8_t> seen(kv_len, 0);
                    uint32_t got_strict = 0, got_eq = 0;
                    for (uint32_t j = 0; j < topk; ++j) {
                        uint32_t idx = got_idx[(size_t)m * topk + j];
                        if (idx >= kv_len || seen[idx]) { topk_ok = false; break; }
                        seen[idx] = 1;
                        uint32_t k = all_keys[(size_t)m * kv_stride + idx];
                        if (k > kth_key) ++got_strict;
                        else if (k == kth_key) ++got_eq;
                        else { topk_ok = false; break; }
                    }
                    if (got_strict != ref_strict || got_strict + got_eq != topk) topk_ok = false;
                }
                printf("[%s] %-36s %s\n", topk_ok ? "PASS" : "FAIL", "NemoChonk GPU Radix Top-2048 (M=3)",
                       topk_ok ? "bit-exact 2048/2048 unique & threshold match" : "MISMATCH");
                if (!topk_ok) ++fails;
            }

            // 16e. Fused LM-Head Argmax (M=1 4-row/SG & M=3 AMX32)
            {
                const int V = 4096, K = 512, M = 3;
                auto qm = make_q8(V, K, rng, 0.05f);
                std::vector<__fp16> xh((size_t)M * K);
                for (auto& v : xh) v = (__fp16)(0.8f * udist(rng));
                std::vector<int> ref_tok(M, 0);
                for (int m = 0; m < M; ++m) {
                    double best_v = -1e30;
                    for (int r = 0; r < V; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k) acc += qm.F[(size_t)r * K + k] * (double)(float)xh[(size_t)m * K + k];
                        if (acc > best_v) { best_v = acc; ref_tok[m] = r; }
                    }
                }
                id<MTLBuffer> bx = to_buf(xh.data(), xh.size() * 2);
                id<MTLBuffer> bw = to_buf(qm.W.data(), qm.W.size() * 4);
                id<MTLBuffer> bs = to_buf(qm.S.data(), qm.S.size() * 2);
                id<MTLBuffer> bb = to_buf(qm.B.data(), qm.B.size() * 2);
                id<MTLBuffer> blog = to_buf(nullptr, (size_t)M * V * 4);
                id<MTLBuffer> bv = to_buf(nullptr, (size_t)M * (V / 8) * 4);
                id<MTLBuffer> bi = to_buf(nullptr, (size_t)M * (V / 8) * 4);
                id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * 4);
                uint32_t Vu = V, Ku = K, Mu = M, sl = 0, nb1 = V / 8, nb3 = V / 32;

                // Test M=1 fused argmax
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:nc_pso("nc_lm_head_argmax_m1_q8")];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                [enc setBuffer:blog offset:0 atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
                [enc setBuffer:bi offset:0 atIndex:6]; [enc setBytes:&Vu length:4 atIndex:7];
                [enc setBytes:&Ku length:4 atIndex:8]; [enc setBytes:&sl length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(nb1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setComputePipelineState:nc_pso("nc_lm_head_argmax_stage2")];
                [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:bi offset:0 atIndex:1];
                [enc setBuffer:bo offset:0 atIndex:2]; [enc setBytes:&nb1 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                int got1 = ((const int*)[bo contents])[0];
                bool ok1 = (got1 == ref_tok[0]);
                printf("[%s] %-36s %s\n", ok1 ? "PASS" : "FAIL", "NemoChonk Fused LM-Head M=1 argmax",
                       ok1 ? "exact token match" : "MISMATCH");
                if (!ok1) ++fails;

                // Test M=3 fused AMX32 argmax
                cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:nc_pso("nc_lm_head_smallm_q8")];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                [enc setBuffer:blog offset:0 atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
                [enc setBuffer:bi offset:0 atIndex:6]; [enc setBytes:&Vu length:4 atIndex:7];
                [enc setBytes:&Ku length:4 atIndex:8]; [enc setBytes:&Mu length:4 atIndex:9];
                [enc setBytes:&sl length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(nb3, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:nc_pso("nc_lm_head_argmax_stage2")];
                [enc setBuffer:bv offset:0 atIndex:0]; [enc setBuffer:bi offset:0 atIndex:1];
                [enc setBuffer:bo offset:0 atIndex:2]; [enc setBytes:&nb3 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const int* got3 = (const int*)[bo contents];
                bool ok3 = (got3[0] == ref_tok[0] && got3[1] == ref_tok[1] && got3[2] == ref_tok[2]);
                printf("[%s] %-36s %s\n", ok3 ? "PASS" : "FAIL", "NemoChonk Fused LM-Head AMX32 (M=3)",
                       ok3 ? "3/3 exact argmax match" : "MISMATCH");
                if (!ok3) ++fails;
            }
        }
    }

    // =========================================================================
    // ACE-Music-V1-Flash Metal Kernels & DSP Parity Tests
    // =========================================================================
    {
        printf("\n=== ACE-Music-V1-Flash Metal + DSP Parity Tests ===\n");
        std::string ace_src;
        {
            std::ifstream af("src/models/acemusic/kernels.metal");
            if (af) ace_src.assign((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>());
        }
        if (ace_src.empty()) {
            printf("[FAIL] Could not read src/models/acemusic/kernels.metal\n");
            ++fails;
        } else {
            MTLCompileOptions* aopts = [[MTLCompileOptions alloc] init];
            aopts.mathMode = MTLMathModeFast;
            NSError* aerr = nil;
            id<MTLLibrary> alib = [dev newLibraryWithSource:[NSString stringWithUTF8String:ace_src.c_str()]
                                                       options:aopts error:&aerr];
            if (!alib) {
                printf("[FAIL] ACE-Music Metal compile failed: %s\n", [[aerr localizedDescription] UTF8String]);
                ++fails;
            } else {
                auto ace_pso = [&](const char* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [alib newFunctionWithName:[NSString stringWithUTF8String:name]];
                    NSError* e = nil;
                    return fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
                };

                // Test A1: Threefry2x32-20 Seeded Noise statistics & reproducibility
                {
                    auto n1 = baremetal::acemusic::mlx_seeded_normal(16384, 42);
                    auto n2 = baremetal::acemusic::mlx_seeded_normal(16384, 42);
                    double sum = 0.0, sq = 0.0;
                    bool exact_eq = true;
                    for (size_t i = 0; i < n1.size(); ++i) {
                        if (n1[i] != n2[i]) exact_eq = false;
                        sum += n1[i];
                        sq += (double)n1[i] * n1[i];
                    }
                    double mean = sum / n1.size();
                    double var = sq / n1.size() - mean * mean;
                    bool ok = exact_eq && std::fabs(mean) < 0.05 && std::fabs(var - 1.0) < 0.08;
                    printf("[%s] %-36s mean=%.4f var=%.4f\n", ok ? "PASS" : "FAIL",
                           "ACE Threefry2x32-20 seeded normal", mean, var);
                    if (!ok) ++fails;
                }

                // Test A2: Accelerate vDSP FastISTFT vs exact double-precision naive IDFT + Hann OLA
                {
                    const int N = 256, hop = 64, frames = 6, bins = N / 2;
                    const int samples = (frames - 1) * hop;
                    std::vector<float> spec((size_t)frames * bins * 2);
                    for (int t = 0; t < frames; ++t) {
                        for (int k = 0; k < bins; ++k) {
                            spec[((size_t)t * bins + k) * 2 + 0] = (float)(0.5 * udist(rng));
                            spec[((size_t)t * bins + k) * 2 + 1] = (k == 0) ? 0.0f : (float)(0.5 * udist(rng));
                        }
                    }
                    baremetal::acemusic::FastISTFT istft;
                    istft.init(N, hop);
                    std::vector<float> got(samples, 0.0f);
                    istft.run_interleaved(spec.data(), frames, samples, got.data(), 1);

                    // Exact double-precision reference IDFT + periodic Hann overlap-add (center=True)
                    const double pi = std::acos(-1.0);
                    std::vector<double> win(N), sum_buf((size_t)N + (frames - 1) * hop, 0.0), env_buf((size_t)N + (frames - 1) * hop, 0.0);
                    for (int n = 0; n < N; ++n) win[n] = 0.5 - 0.5 * std::cos(2.0 * pi * n / N);
                    for (int t = 0; t < frames; ++t) {
                        for (int n = 0; n < N; ++n) {
                            double val = spec[(size_t)t * bins * 2 + 0]; // DC
                            for (int k = 1; k < bins; ++k) {
                                double ang = 2.0 * pi * k * n / N;
                                double re = spec[((size_t)t * bins + k) * 2 + 0];
                                double im = spec[((size_t)t * bins + k) * 2 + 1];
                                val += 2.0 * (re * std::cos(ang) - im * std::sin(ang));
                            }
                            val /= (double)N;
                            sum_buf[(size_t)t * hop + n] += val * win[n];
                            env_buf[(size_t)t * hop + n] += win[n] * win[n];
                        }
                    }
                    double max_err = 0.0;
                    for (int i = 0; i < samples; ++i) {
                        double ref = (env_buf[i + N / 2] > 1e-12) ? (sum_buf[i + N / 2] / env_buf[i + N / 2]) : 0.0;
                        max_err = std::max(max_err, std::fabs((double)got[i] - ref));
                    }
                    bool ok = max_err < 1e-5;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL",
                           "ACE Accelerate vDSP FastISTFT", max_err);
                    if (!ok) ++fails;
                }

                // Test A3: Loop Boundary (orthoinj, first visit + second visit)
                {
                    const uint32_t T = 3, D = 2048, start_pos = 5;
                    const float oeps = 1e-6f;
                    std::vector<float> hidden((size_t)T * D), proj((size_t)T * D), scale(D), decay(D);
                    std::vector<uint16_t> init_st((size_t)16 * D);
                    for (auto& v : hidden) v = (float)(0.5 * udist(rng));
                    for (auto& v : proj)   v = (float)(0.5 * udist(rng));
                    for (auto& v : scale)  v = (float)(0.3 + 0.5 * std::fabs(udist(rng)));
                    for (auto& v : decay)  v = (float)(0.2 + 0.6 * std::fabs(udist(rng)));
                    for (auto& v : init_st) v = f32_to_bf16((float)(0.4 * udist(rng)));

                    // CPU reference: visit 0 then visit 1
                    std::vector<float> ref_h = hidden, ref_w((size_t)T * D);
                    for (int visit = 0; visit < 2; ++visit) {
                        for (uint32_t t = 0; t < T; ++t) {
                            double va = 0.0, aa = 0.0;
                            for (uint32_t d = 0; d < D; ++d) {
                                size_t idx = (size_t)t * D + d;
                                float wv = (visit == 0) ? (proj[idx] * scale[d]) : ref_w[idx];
                                if (visit == 0) ref_w[idx] = wv;
                                float st = (visit == 0) ? bf16_to_f32(init_st[(size_t)(start_pos + t) * D + d]) : ref_h[idx];
                                float ret = st * decay[d];
                                va += (double)ret * wv;
                                aa += (double)wv * wv;
                            }
                            double coeff = va / (aa + oeps);
                            for (uint32_t d = 0; d < D; ++d) {
                                size_t idx = (size_t)t * D + d;
                                float wv = ref_w[idx];
                                float st = (visit == 0) ? bf16_to_f32(init_st[(size_t)(start_pos + t) * D + d]) : ref_h[idx];
                                float ret = st * decay[d];
                                ref_h[idx] = (float)((ret - coeff * wv) + wv);
                            }
                        }
                    }

                    id<MTLBuffer> bh = to_buf(hidden.data(), hidden.size() * 4);
                    id<MTLBuffer> bp = to_buf(proj.data(), proj.size() * 4);
                    id<MTLBuffer> bw = to_buf(nullptr, hidden.size() * 4);
                    id<MTLBuffer> bi = to_buf(init_st.data(), init_st.size() * 2);
                    id<MTLBuffer> bs = to_buf(scale.data(), scale.size() * 4);
                    id<MTLBuffer> bd = to_buf(decay.data(), decay.size() * 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ace_pso("ace_loop_boundary")];
                    for (uint32_t is_first : {1u, 0u}) {
                        [enc setBuffer:bh offset:0 atIndex:0]; [enc setBuffer:bp offset:0 atIndex:1];
                        [enc setBuffer:bw offset:0 atIndex:2]; [enc setBuffer:bi offset:0 atIndex:3];
                        [enc setBuffer:bs offset:0 atIndex:4]; [enc setBuffer:bd offset:0 atIndex:5];
                        [enc setBytes:&D length:4 atIndex:6]; [enc setBytes:&start_pos length:4 atIndex:7];
                        [enc setBytes:&is_first length:4 atIndex:8]; [enc setBytes:&oeps length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[bh contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < ref_h.size(); ++i) max_err = std::max(max_err, std::fabs((double)got[i] - (double)ref_h[i]));
                    bool ok = max_err < 1e-4;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL",
                           "ACE Loop Boundary (orthoinj v0+v1)", max_err);
                    if (!ok) ++fails;
                }

                // Test A4: Bidirectional Qwen3.5 GDN (reverse scan + refiner_q capture)
                {
                    const uint32_t T = 6, valid_len = 5;
                    const float eps = 1e-6f;
                    std::vector<float> qkv((size_t)T * 6144), a_in((size_t)T * 16), b_in((size_t)T * 16), z_in((size_t)T * 2048);
                    std::vector<uint16_t> conv_w(6144 * 4), A_log(16), dt_bias(16), norm_w(128);
                    for (auto& v : qkv) v = (float)(0.3 * udist(rng));
                    for (auto& v : a_in) v = (float)(0.2 * udist(rng));
                    for (auto& v : b_in) v = (float)(0.2 * udist(rng));
                    for (auto& v : z_in) v = (float)(0.5 * udist(rng));
                    for (auto& v : conv_w) v = f32_to_bf16((float)(0.3 * udist(rng)));
                    for (auto& v : A_log) v = f32_to_bf16((float)(-1.0 + 0.3 * udist(rng)));
                    for (auto& v : dt_bias) v = f32_to_bf16((float)(0.1 * udist(rng)));
                    for (auto& v : norm_w) v = f32_to_bf16((float)(0.8 + 0.2 * udist(rng)));

                    // Exact CPU reference for reverse GDN over valid_len=5
                    auto map_pos = [&](int idx) { return (idx < (int)valid_len) ? ((int)valid_len - 1 - idx) : idx; };
                    std::vector<double> c_out((size_t)T * 6144, 0.0), ref_rq((size_t)T * 2048, 0.0);
                    for (uint32_t st = 0; st < T; ++st) {
                        for (uint32_t ch = 0; ch < 6144; ++ch) {
                            double acc = 0.0;
                            for (int tap = 0; tap < 4; ++tap) {
                                int src_st = (int)st - (3 - tap);
                                if (src_st >= 0) acc += qkv[(size_t)map_pos(src_st) * 6144 + ch] * bf16_to_f32(conv_w[ch * 4 + tap]);
                            }
                            double sv = silu_d(acc);
                            c_out[(size_t)st * 6144 + ch] = sv;
                            if (ch < 2048) ref_rq[(size_t)map_pos((int)st) * 2048 + ch] = sv;
                        }
                    }
                    std::vector<double> ref_y((size_t)T * 2048, 0.0);
                    for (int h = 0; h < 16; ++h) {
                        std::vector<double> S(128 * 128, 0.0);
                        for (uint32_t st = 0; st < T; ++st) {
                            int sp = map_pos((int)st);
                            double q2 = 0.0, k2 = 0.0;
                            for (int d = 0; d < 128; ++d) {
                                double qv = c_out[(size_t)st * 6144 + h * 128 + d];
                                double kv = c_out[(size_t)st * 6144 + 2048 + h * 128 + d];
                                q2 += qv * qv; k2 += kv * kv;
                            }
                            double qs = 1.0 / std::sqrt(q2 + 1e-6) / std::sqrt(128.0);
                            double ks = 1.0 / std::sqrt(k2 + 1e-6);
                            double av = a_in[(size_t)sp * 16 + h] + bf16_to_f32(dt_bias[h]);
                            double g = std::exp(-std::exp((double)bf16_to_f32(A_log[h])) * std::log1p(std::exp(av)));
                            double beta = sig_d(b_in[(size_t)sp * 16 + h]);
                            std::vector<double> yh(128, 0.0);
                            for (int dv = 0; dv < 128; ++dv) {
                                double km = 0.0;
                                for (int dk = 0; dk < 128; ++dk) {
                                    S[dv * 128 + dk] *= g;
                                    km += S[dv * 128 + dk] * (c_out[(size_t)st * 6144 + 2048 + h * 128 + dk] * ks);
                                }
                                double delta = (c_out[(size_t)st * 6144 + 4096 + h * 128 + dv] - km) * beta;
                                double o = 0.0;
                                for (int dk = 0; dk < 128; ++dk) {
                                    S[dv * 128 + dk] += delta * (c_out[(size_t)st * 6144 + 2048 + h * 128 + dk] * ks);
                                    o += S[dv * 128 + dk] * (c_out[(size_t)st * 6144 + h * 128 + dk] * qs);
                                }
                                yh[dv] = o;
                            }
                            double y2 = 0.0;
                            for (int d = 0; d < 128; ++d) y2 += yh[d] * yh[d];
                            double irms = 1.0 / std::sqrt(y2 / 128.0 + eps);
                            for (int d = 0; d < 128; ++d) {
                                ref_y[(size_t)sp * 2048 + h * 128 + d] = yh[d] * irms * bf16_to_f32(norm_w[d]) * silu_d(z_in[(size_t)sp * 2048 + h * 128 + d]);
                            }
                        }
                    }

                    id<MTLBuffer> bqkv = to_buf(qkv.data(), qkv.size() * 4);
                    id<MTLBuffer> ba = to_buf(a_in.data(), a_in.size() * 4);
                    id<MTLBuffer> bb = to_buf(b_in.data(), b_in.size() * 4);
                    id<MTLBuffer> bz = to_buf(z_in.data(), z_in.size() * 4);
                    id<MTLBuffer> bcw = to_buf(conv_w.data(), conv_w.size() * 2);
                    id<MTLBuffer> bal = to_buf(A_log.data(), A_log.size() * 2);
                    id<MTLBuffer> bdt = to_buf(dt_bias.data(), dt_bias.size() * 2);
                    id<MTLBuffer> bnw = to_buf(norm_w.data(), norm_w.size() * 2);
                    id<MTLBuffer> bco = to_buf(nullptr, qkv.size() * 4);
                    id<MTLBuffer> brq = to_buf(nullptr, z_in.size() * 4);
                    id<MTLBuffer> bqn = to_buf(nullptr, z_in.size() * 4);
                    id<MTLBuffer> bkn = to_buf(nullptr, z_in.size() * 4);
                    id<MTLBuffer> bgb = to_buf(nullptr, (size_t)T * 32 * 4);
                    id<MTLBuffer> byr = to_buf(nullptr, z_in.size() * 4);
                    id<MTLBuffer> byh = to_buf(nullptr, z_in.size() * 2);
                    id<MTLBuffer> bdm = to_buf(nullptr, 16);
                    uint32_t z0 = 0, u1 = 1;
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ace_pso("ace_gdn_conv_silu_seq")];
                    [enc setBuffer:bqkv offset:0 atIndex:0]; [enc setBuffer:bdm offset:0 atIndex:1];
                    [enc setBuffer:bcw offset:0 atIndex:2]; [enc setBuffer:bco offset:0 atIndex:3];
                    [enc setBuffer:brq offset:0 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
                    [enc setBytes:&valid_len length:4 atIndex:6]; [enc setBytes:&z0 length:4 atIndex:7];
                    [enc setBytes:&u1 length:4 atIndex:8]; [enc setBytes:&u1 length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(6144 / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:ace_pso("ace_gdn_prep_scan")];
                    [enc setBuffer:bco offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                    [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bal offset:0 atIndex:3];
                    [enc setBuffer:bdt offset:0 atIndex:4]; [enc setBuffer:bqn offset:0 atIndex:5];
                    [enc setBuffer:bkn offset:0 atIndex:6]; [enc setBuffer:bgb offset:0 atIndex:7];
                    [enc setBytes:&valid_len length:4 atIndex:8]; [enc setBytes:&u1 length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:ace_pso("ace_gdn_scan_seq")];
                    [enc setBuffer:bqn offset:0 atIndex:0]; [enc setBuffer:bkn offset:0 atIndex:1];
                    [enc setBuffer:bco offset:0 atIndex:2]; [enc setBuffer:bgb offset:0 atIndex:3];
                    [enc setBuffer:bdm offset:0 atIndex:4]; [enc setBuffer:byr offset:0 atIndex:5];
                    [enc setBytes:&T length:4 atIndex:6]; [enc setBytes:&valid_len length:4 atIndex:7];
                    [enc setBytes:&u1 length:4 atIndex:8]; [enc setBytes:&z0 length:4 atIndex:9];
                    [enc setBytes:&u1 length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:ace_pso("ace_gdn_norm_gate_seq")];
                    [enc setBuffer:byr offset:0 atIndex:0]; [enc setBuffer:bz offset:0 atIndex:1];
                    [enc setBuffer:bnw offset:0 atIndex:2]; [enc setBuffer:byh offset:0 atIndex:3];
                    [enc setBytes:&eps length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const __fp16* got_y = (const __fp16*)[byh contents];
                    const float* got_rq = (const float*)[brq contents];
                    double err_y = 0.0, err_rq = 0.0;
                    for (size_t i = 0; i < ref_y.size(); ++i) err_y = std::max(err_y, std::fabs((double)(float)got_y[i] - ref_y[i]));
                    for (size_t i = 0; i < ref_rq.size(); ++i) err_rq = std::max(err_rq, std::fabs((double)got_rq[i] - ref_rq[i]));
                    bool ok = (err_y < 5e-3 && err_rq < 1e-5);
                    printf("[%s] %-36s y_err=%.2e rq_err=%.2e\n", ok ? "PASS" : "FAIL",
                           "ACE Bidir Reverse GDN + RefinerQ", err_y, err_rq);
                    if (!ok) ++fails;
                }

                // Test A5: 16-Slot Audio Refiner SDPA (GDN H=16 D=128 + Attn H=8 D=256)
                {
                    const uint32_t total = 8, audio_start = 3, valid_audio = 4;
                    const float rscale = 0.37f;
                    bool all_ok = true;
                    double worst = 0.0;
                    for (uint32_t hd : {128u, 256u}) {
                        uint32_t heads = 2048u / hd;
                        std::vector<float> q((size_t)total * 2048), upd((size_t)total * 2048);
                        std::vector<float> rk((size_t)heads * 16 * hd), rv((size_t)heads * 16 * hd);
                        for (auto& v : q) v = (float)(0.4 * udist(rng));
                        for (auto& v : upd) v = (float)(0.3 * udist(rng));
                        for (auto& v : rk) v = (float)(0.4 * udist(rng));
                        for (auto& v : rv) v = (float)(0.4 * udist(rng));
                        std::vector<float> ref = upd;
                        for (uint32_t a = 0; a < valid_audio; ++a) {
                            uint32_t pos = audio_start + a;
                            for (uint32_t h = 0; h < heads; ++h) {
                                double sc[16], mx = -1e30, sm = 0.0;
                                for (uint32_t s = 0; s < 16; ++s) {
                                    double dp = 0.0;
                                    for (uint32_t d = 0; d < hd; ++d) dp += (double)q[pos * 2048 + h * hd + d] * rk[(h * 16 + s) * hd + d];
                                    sc[s] = dp / std::sqrt((double)hd);
                                    mx = std::max(mx, sc[s]);
                                }
                                for (uint32_t s = 0; s < 16; ++s) { sc[s] = std::exp(sc[s] - mx); sm += sc[s]; }
                                for (uint32_t d = 0; d < hd; ++d) {
                                    double acc = 0.0;
                                    for (uint32_t s = 0; s < 16; ++s) acc += (sc[s] / sm) * rv[(h * 16 + s) * hd + d];
                                    ref[pos * 2048 + h * hd + d] += (float)(acc * rscale);
                                }
                            }
                        }
                        id<MTLBuffer> bq = to_buf(q.data(), q.size() * 4);
                        id<MTLBuffer> bk = to_buf(rk.data(), rk.size() * 4);
                        id<MTLBuffer> bv = to_buf(rv.data(), rv.size() * 4);
                        id<MTLBuffer> bu = to_buf(upd.data(), upd.size() * 4);
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ace_pso("ace_dit_refiner")];
                        [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bk offset:0 atIndex:1];
                        [enc setBuffer:bv offset:0 atIndex:2]; [enc setBuffer:bu offset:0 atIndex:3];
                        [enc setBytes:&audio_start length:4 atIndex:4]; [enc setBytes:&hd length:4 atIndex:5];
                        [enc setBytes:&rscale length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(heads, valid_audio, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const float* got = (const float*)[bu contents];
                        for (size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::fabs((double)got[i] - ref[i]));
                        if (worst > 1e-4) all_ok = false;
                    }
                    printf("[%s] %-36s max_err=%.2e\n", all_ok ? "PASS" : "FAIL",
                           "ACE DiT 16-Slot Refiner (H=16 & H=8)", worst);
                    if (!all_ok) ++fails;
                }

                // Test A6: Audio Decoder Phase-Decomposed Transposed Conv (stride (1,4), 3x8 kernel) vs Naive ConvTranspose2d
                {
                    struct Conv2dP {
                        uint32_t T_in, F_in, C_in, C_out, N_total, KT, KF, pad_t, pad_f, st, sf, n_tp, n_fp, mode;
                        uint32_t t_phases[4], f_phases[4];
                    };
                    const int T_in = 4, F_in = 6, C_in = 64, C_out = 64, KT = 3, KF = 8, st = 1, sf = 4;
                    const int pad_t = (KT - st) / 2, pad_f = (KF - sf) / 2;
                    const int T_out = T_in * st, F_out = F_in * sf;

                    std::vector<__fp16> x_h((size_t)T_in * F_in * C_in), sc_h((size_t)T_in * F_in * C_out);
                    std::vector<float> tw((size_t)C_out * KT * KF * C_in);
                    for (auto& v : x_h) v = (__fp16)(0.3f * udist(rng));
                    for (auto& v : sc_h) v = (__fp16)(0.2f * udist(rng));
                    for (auto& v : tw) v = (float)(0.15 * udist(rng));

                    // Naive PyTorch ConvTranspose2d reference + nearest-neighbor shortcut
                    std::vector<double> ref((size_t)T_out * F_out * C_out, 0.0);
                    for (int t = 0; t < T_in; ++t)
                        for (int f = 0; f < F_in; ++f)
                            for (int tp = 0; tp < st; ++tp)
                                for (int fp = 0; fp < sf; ++fp)
                                    for (int oc = 0; oc < C_out; ++oc)
                                        ref[((size_t)(t * st + tp) * F_out + (f * sf + fp)) * C_out + oc] =
                                            (double)(float)sc_h[((size_t)t * F_in + f) * C_out + oc];
                    for (int t = 0; t < T_in; ++t) {
                        for (int f = 0; f < F_in; ++f) {
                            for (int kt = 0; kt < KT; ++kt) {
                                int to = t * st + kt - pad_t;
                                if (to < 0 || to >= T_out) continue;
                                for (int kf = 0; kf < KF; ++kf) {
                                    int fo = f * sf + kf - pad_f;
                                    if (fo < 0 || fo >= F_out) continue;
                                    for (int oc = 0; oc < C_out; ++oc) {
                                        double acc = 0.0;
                                        for (int ic = 0; ic < C_in; ++ic) {
                                            acc += (double)(float)x_h[((size_t)t * F_in + f) * C_in + ic] *
                                                   (double)tw[(((size_t)oc * KT + kt) * KF + kf) * C_in + ic];
                                        }
                                        ref[((size_t)to * F_out + fo) * C_out + oc] += acc;
                                    }
                                }
                            }
                        }
                    }

                    // Decompose into phase groups exactly like weights.mm
                    struct AG { int low; std::vector<int> ph; std::vector<std::vector<int>> taps; };
                    auto mk_ph = [](int K, int S) {
                        int p = (K - S) / 2, c = K / S;
                        std::map<std::pair<int,int>, AG> g;
                        for (int ph = 0; ph < S; ++ph) {
                            int sh = (ph + p) / S, fi = (ph + p) % S;
                            auto& e = g[{c - 1 - sh, sh}];
                            e.low = c - 1 - sh;
                            e.ph.push_back(ph);
                            std::vector<int> t(c);
                            for (int i = 0; i < c; ++i) t[i] = S * (c - 1 - i) + fi;
                            e.taps.push_back(t);
                        }
                        std::vector<AG> out;
                        for (auto& kv : g) out.push_back(kv.second);
                        return out;
                    };
                    auto tg = mk_ph(KT, st), fg = mk_ph(KF, sf);
                    id<MTLBuffer> bx = to_buf(x_h.data(), x_h.size() * 2);
                    id<MTLBuffer> bsc = to_buf(sc_h.data(), sc_h.size() * 2);
                    id<MTLBuffer> by = to_buf(nullptr, ref.size() * 2);
                    id<MTLBuffer> bdm = to_buf(nullptr, 256);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ace_pso("ace_dec_conv2d_amx")];
                    std::vector<id<MTLBuffer>> keep_w;
                    for (const auto& tgrp : tg) {
                        for (const auto& fgrp : fg) {
                            int ktp = (int)tgrp.taps[0].size(), kfp = (int)fgrp.taps[0].size();
                            int ntp = (int)tgrp.ph.size(), nfp = (int)fgrp.ph.size();
                            int N_tot = ntp * nfp * C_out, K_in = ktp * kfp * C_in;
                            std::vector<__fp16> pw((size_t)N_tot * K_in);
                            for (int ti = 0; ti < ntp; ++ti)
                                for (int fi = 0; fi < nfp; ++fi)
                                    for (int oc = 0; oc < C_out; ++oc) {
                                        int row = (ti * nfp + fi) * C_out + oc;
                                        for (int dt = 0; dt < ktp; ++dt)
                                            for (int df = 0; df < kfp; ++df)
                                                for (int ic = 0; ic < C_in; ++ic)
                                                    pw[(size_t)row * K_in + (dt * kfp + df) * C_in + ic] =
                                                        (__fp16)tw[(((size_t)oc * KT + tgrp.taps[ti][dt]) * KF + fgrp.taps[fi][df]) * C_in + ic];
                                    }
                            id<MTLBuffer> bw = to_buf(pw.data(), pw.size() * 2);
                            keep_w.push_back(bw);
                            Conv2dP cp{};
                            cp.T_in = T_in; cp.F_in = F_in; cp.C_in = C_in; cp.C_out = C_out; cp.N_total = N_tot;
                            cp.KT = ktp; cp.KF = kfp; cp.pad_t = tgrp.low; cp.pad_f = fgrp.low;
                            cp.st = st; cp.sf = sf; cp.n_tp = ntp; cp.n_fp = nfp; cp.mode = 1;
                            for (int k = 0; k < ntp; ++k) cp.t_phases[k] = tgrp.ph[k];
                            for (int k = 0; k < nfp; ++k) cp.f_phases[k] = fgrp.ph[k];
                            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                            [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:bdm offset:0 atIndex:3];
                            [enc setBuffer:bdm offset:0 atIndex:4]; [enc setBuffer:bsc offset:0 atIndex:5];
                            [enc setBuffer:by offset:0 atIndex:6]; [enc setBytes:&cp length:sizeof(cp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((N_tot + 31) / 32, (T_in * F_in + 31) / 32, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const __fp16* got = (const __fp16*)[by contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs((double)(float)got[i] - ref[i]));
                    bool ok = max_err < 2e-2;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL",
                           "ACE Decoder Phase-TConv2D (s=1x4)", max_err);
                    if (!ok) ++fails;
                }
            }
        }
    }

    // =========================================================================
    // Muse-Glimmer-1.5-30B Metal 3.0 Parity Tests
    // =========================================================================
    printf("\n=== Muse-Glimmer-1.5-30B Metal 3.0 Parity Tests ===\n");
    {
        std::string mg_src;
        {
            std::ifstream mf("src/models/muse_glimmer/kernels.metal");
            if (mf) mg_src.assign((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        }
        if (mg_src.empty()) {
            printf("[FAIL] Could not load src/models/muse_glimmer/kernels.metal\n");
            ++fails;
        } else {
            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeFast;
            id<MTLLibrary> mg_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:mg_src.c_str()]
                                                      options:opts error:&err];
            if (!mg_lib) {
                printf("[FAIL] Muse-Glimmer Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
                ++fails;
            } else {
                auto mg_pso = [&](const char* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [mg_lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                    NSError* pe = nil;
                    return fn ? [dev newComputePipelineStateWithFunction:fn error:&pe] : nil;
                };
                auto to_buf = [&](const void* p, size_t n) -> id<MTLBuffer> {
                    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n, 256) options:MTLResourceStorageModeShared];
                    if (p && n) std::memcpy([b contents], p, n);
                    return b;
                };
                auto f32_to_bf16 = [](float f) -> uint16_t {
                    uint32_t u; std::memcpy(&u, &f, 4);
                    u += 0x7FFFu + ((u >> 16) & 1u);
                    return (uint16_t)(u >> 16);
                };
                auto bf16_to_f32 = [](uint16_t b) -> float {
                    uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f;
                };
                std::mt19937 rng(20261219);
                std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

                // 1. mg_qgemm_q8_amx16 (M=16, N=128, K=512)
                {
                    const uint32_t M = 16, N = 128, K = 512, NG = K / 64, KU = K / 4;
                    std::vector<__fp16> x_h((size_t)M * K);
                    for (auto& v : x_h) v = (__fp16)(ud(rng) * 0.5f);
                    std::vector<uint32_t> W((size_t)N * KU);
                    std::vector<uint16_t> S((size_t)N * NG), B((size_t)N * NG);
                    for (uint32_t r = 0; r < N; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            S[r * NG + g] = f32_to_bf16(0.004f + 0.002f * std::fabs(ud(rng)));
                            B[r * NG + g] = f32_to_bf16(-0.5f * ud(rng));
                        }
                        for (uint32_t u = 0; u < KU; ++u) W[r * KU + u] = rng();
                    }
                    std::vector<double> ref((size_t)M * N, 0.0);
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t r = 0; r < N; ++r) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                uint32_t q = (W[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                double wv = (double)q * bf16_to_f32(S[r * NG + (k >> 6)]) + bf16_to_f32(B[r * NG + (k >> 6)]);
                                acc += wv * (double)(float)x_h[m * K + k];
                            }
                            ref[m * N + r] = acc;
                        }
                    id<MTLBuffer> bx = to_buf(x_h.data(), x_h.size() * 2);
                    id<MTLBuffer> bw = to_buf(W.data(), W.size() * 4);
                    id<MTLBuffer> bs = to_buf(S.data(), S.size() * 2);
                    id<MTLBuffer> bb = to_buf(B.data(), B.size() * 2);
                    id<MTLBuffer> bo = to_buf(nullptr, M * N * 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mg_pso("mg_qgemm_q8_amx16")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                    [enc setBuffer:bo offset:0 atIndex:4];
                    [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6]; [enc setBytes:&M length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[bo contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs((double)got[i] - ref[i]));
                    bool ok = max_err < 3e-3;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer Q8 AMX16 (M=16, 128x512)", max_err);
                    if (!ok) ++fails;
                }

                // 2. mg_post_norm_res_next_norm (fused sandwich centered RMSNorms)
                {
                    const uint32_t M = 4, H = 512, do_next = 1;
                    const float post_eps = 1e-8f, next_eps = 1e-5f, off = 1.0f;
                    std::vector<float> x(M * H), sub(M * H);
                    std::vector<uint16_t> pw(H), nw(H);
                    for (auto& v : x) v = ud(rng);
                    for (auto& v : sub) v = ud(rng) * 0.5f;
                    for (uint32_t i = 0; i < H; ++i) { pw[i] = f32_to_bf16(ud(rng) * 0.3f); nw[i] = f32_to_bf16(ud(rng) * 0.3f); }
                    std::vector<double> ref_x(M * H), ref_nh(M * H);
                    for (uint32_t m = 0; m < M; ++m) {
                        double ss1 = 0.0;
                        for (uint32_t i = 0; i < H; ++i) ss1 += (double)sub[m * H + i] * sub[m * H + i];
                        double inv1 = 1.0 / std::sqrt(ss1 / H + post_eps);
                        double ss2 = 0.0;
                        for (uint32_t i = 0; i < H; ++i) {
                            double nx = (double)x[m * H + i] + (double)sub[m * H + i] * inv1 * (1.0 + bf16_to_f32(pw[i]));
                            ref_x[m * H + i] = nx;
                            ss2 += nx * nx;
                        }
                        double inv2 = 1.0 / std::sqrt(ss2 / H + next_eps);
                        for (uint32_t i = 0; i < H; ++i) {
                            ref_nh[m * H + i] = ref_x[m * H + i] * inv2 * (1.0 + bf16_to_f32(nw[i]));
                        }
                    }
                    id<MTLBuffer> bx = to_buf(x.data(), x.size() * 4);
                    id<MTLBuffer> bsub = to_buf(sub.data(), sub.size() * 4);
                    id<MTLBuffer> bpw = to_buf(pw.data(), pw.size() * 2);
                    id<MTLBuffer> bnw = to_buf(nw.data(), nw.size() * 2);
                    id<MTLBuffer> bnh = to_buf(nullptr, M * H * 2);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mg_pso("mg_post_norm_res_next_norm")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bsub offset:0 atIndex:1];
                    [enc setBuffer:bpw offset:0 atIndex:2]; [enc setBuffer:bnw offset:0 atIndex:3];
                    [enc setBuffer:bnh offset:0 atIndex:4]; [enc setBytes:&H length:4 atIndex:5];
                    [enc setBytes:&post_eps length:4 atIndex:6]; [enc setBytes:&off length:4 atIndex:7];
                    [enc setBytes:&next_eps length:4 atIndex:8]; [enc setBytes:&off length:4 atIndex:9];
                    [enc setBytes:&do_next length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* gx = (const float*)[bx contents];
                    const __fp16* gnh = (const __fp16*)[bnh contents];
                    double err_x = 0.0, err_nh = 0.0;
                    for (size_t i = 0; i < ref_x.size(); ++i) {
                        err_x = std::max(err_x, std::fabs((double)gx[i] - ref_x[i]));
                        err_nh = std::max(err_nh, std::fabs((double)(float)gnh[i] - ref_nh[i]));
                    }
                    bool ok = (err_x < 1e-5) && (err_nh < 2e-3);
                    printf("[%s] %-36s x_err=%.2e nh_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer Fused Sandwich RMSNorm", err_x, err_nh);
                    if (!ok) ++fails;
                }

                // 3. mg_qk_norm_rope_store + mg_gqa_attn_gated (weightless QK-norm, qk_scale=3.87, RoPE, sigmoid gate)
                {
                    const uint32_t M = 4, n_q = 4, n_kv = 2, HD = 128, pos0 = 0, cap = 64, use_ring = 1, win = 64;
                    const float theta = 500000.0f, eps = 1e-5f, qk_sc = 3.87f;
                    std::vector<float> q_raw(M * n_q * HD), k_raw(M * n_kv * HD), v_raw(M * n_kv * HD), g_raw(M * n_q * HD);
                    for (auto& v : q_raw) v = ud(rng);
                    for (auto& v : k_raw) v = ud(rng);
                    for (auto& v : v_raw) v = ud(rng);
                    for (auto& v : g_raw) v = ud(rng);

                    // CPU reference
                    std::vector<double> q_rot(M * n_q * HD), k_rot(M * n_kv * HD);
                    auto norm_rope = [&](const float* in, double* out, uint32_t nh, double mult) {
                        for (uint32_t m = 0; m < M; ++m)
                            for (uint32_t h = 0; h < nh; ++h) {
                                const float* s = in + (m * nh + h) * HD;
                                double ss = 0.0;
                                for (uint32_t d = 0; d < HD; ++d) ss += (double)s[d] * s[d];
                                double inv = mult / std::sqrt(ss / HD + eps);
                                double tmp[128];
                                for (uint32_t d = 0; d < HD; ++d) tmp[d] = (double)s[d] * inv;
                                double* dst = out + (m * nh + h) * HD;
                                for (uint32_t d = 0; d < 64; ++d) {
                                    double ang = (double)(pos0 + m) / std::pow((double)theta, (double)(2 * d) / 128.0);
                                    dst[d]      = tmp[d] * std::cos(ang) - tmp[d + 64] * std::sin(ang);
                                    dst[d + 64] = tmp[d + 64] * std::cos(ang) + tmp[d] * std::sin(ang);
                                }
                            }
                    };
                    norm_rope(q_raw.data(), q_rot.data(), n_q, qk_sc);
                    norm_rope(k_raw.data(), k_rot.data(), n_kv, 1.0);
                    std::vector<double> ref_out(M * n_q * HD, 0.0);
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t h = 0; h < n_q; ++h) {
                            uint32_t kvh = h / (n_q / n_kv);
                            double scores[4], mx = -1e30;
                            for (uint32_t kp = 0; kp <= m; ++kp) {
                                double dot = 0.0;
                                for (uint32_t d = 0; d < HD; ++d)
                                    dot += q_rot[(m * n_q + h) * HD + d] * k_rot[(kp * n_kv + kvh) * HD + d];
                                scores[kp] = dot / std::sqrt(128.0);
                                if (scores[kp] > mx) mx = scores[kp];
                            }
                            double l = 0.0;
                            for (uint32_t kp = 0; kp <= m; ++kp) { scores[kp] = std::exp(scores[kp] - mx); l += scores[kp]; }
                            for (uint32_t d = 0; d < HD; ++d) {
                                double o = 0.0;
                                for (uint32_t kp = 0; kp <= m; ++kp) o += (scores[kp] / l) * v_raw[(kp * n_kv + kvh) * HD + d];
                                double sig = 1.0 / (1.0 + std::exp(-(double)g_raw[(m * n_q + h) * HD + d]));
                                ref_out[(m * n_q + h) * HD + d] = o * sig;
                            }
                        }

                    id<MTLBuffer> bq = to_buf(q_raw.data(), q_raw.size() * 4);
                    id<MTLBuffer> bk = to_buf(k_raw.data(), k_raw.size() * 4);
                    id<MTLBuffer> bv = to_buf(v_raw.data(), v_raw.size() * 4);
                    id<MTLBuffer> bg = to_buf(g_raw.data(), g_raw.size() * 4);
                    id<MTLBuffer> bqr = to_buf(nullptr, q_raw.size() * 4);
                    id<MTLBuffer> bkvk = to_buf(nullptr, n_kv * cap * HD * 2);
                    id<MTLBuffer> bkvv = to_buf(nullptr, n_kv * cap * HD * 2);
                    id<MTLBuffer> bout = to_buf(nullptr, q_raw.size() * 2);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mg_pso("mg_qk_norm_rope_store")];
                    [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bk offset:0 atIndex:1];
                    [enc setBuffer:bv offset:0 atIndex:2]; [enc setBuffer:bqr offset:0 atIndex:3];
                    [enc setBuffer:bkvk offset:0 atIndex:4]; [enc setBuffer:bkvv offset:0 atIndex:5];
                    [enc setBytes:&pos0 length:4 atIndex:6]; [enc setBytes:&cap length:4 atIndex:7];
                    [enc setBytes:&use_ring length:4 atIndex:8]; [enc setBytes:&theta length:4 atIndex:9];
                    [enc setBytes:&eps length:4 atIndex:10]; [enc setBytes:&qk_sc length:4 atIndex:11];
                    [enc setBytes:&n_kv length:4 atIndex:12]; [enc setBytes:&n_q length:4 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(n_kv + n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:mg_pso("mg_gqa_attn_gated")];
                    [enc setBuffer:bqr offset:0 atIndex:0]; [enc setBuffer:bg offset:0 atIndex:1];
                    [enc setBuffer:bkvk offset:0 atIndex:2]; [enc setBuffer:bkvv offset:0 atIndex:3];
                    [enc setBuffer:bout offset:0 atIndex:4]; [enc setBytes:&pos0 length:4 atIndex:5];
                    [enc setBytes:&win length:4 atIndex:6]; [enc setBytes:&cap length:4 atIndex:7];
                    [enc setBytes:&use_ring length:4 atIndex:8]; [enc setBytes:&n_q length:4 atIndex:9];
                    [enc setBytes:&n_kv length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const __fp16* got = (const __fp16*)[bout contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < ref_out.size(); ++i) max_err = std::max(max_err, std::fabs((double)(float)got[i] - ref_out[i]));
                    bool ok = max_err < 3e-3;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer QK-Norm+RoPE+Gated GQA", max_err);
                    if (!ok) ++fails;
                }

                // 4. mg_lm_head_smallm_q8 (M=16 softcapped logits + exact argmax!)
                {
                    const uint32_t M = 16, V = 2048, H = 256, NG = H / 64, KU = H / 4, save_lg = 1;
                    const uint32_t n_blks = (V + 31) / 32;
                    const float out_m = 0.196116135f, scap = 20.0f;
                    std::vector<__fp16> x_h((size_t)M * H);
                    for (auto& v : x_h) v = (__fp16)(ud(rng) * 0.5f);
                    std::vector<uint32_t> W((size_t)V * KU);
                    std::vector<uint16_t> S((size_t)V * NG), B((size_t)V * NG);
                    for (uint32_t r = 0; r < V; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            S[r * NG + g] = f32_to_bf16(0.01f);
                            B[r * NG + g] = f32_to_bf16(-1.28f);
                        }
                        for (uint32_t u = 0; u < KU; ++u) W[r * KU + u] = rng();
                    }
                    std::vector<uint32_t> ref_arg(M, 0);
                    std::vector<double> ref_lg((size_t)M * V, 0.0);
                    for (uint32_t m = 0; m < M; ++m) {
                        double bv = -1e30; uint32_t bi = 0;
                        for (uint32_t r = 0; r < V; ++r) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < H; ++k) {
                                uint32_t q = (W[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                double wv = (double)q * bf16_to_f32(S[r * NG + (k >> 6)]) + bf16_to_f32(B[r * NG + (k >> 6)]);
                                acc += wv * (double)(float)x_h[m * H + k];
                            }
                            double lg = scap * std::tanh((acc * out_m) / scap);
                            ref_lg[m * V + r] = lg;
                            if (lg > bv) { bv = lg; bi = r; }
                        }
                        ref_arg[m] = bi;
                    }
                    id<MTLBuffer> bx = to_buf(x_h.data(), x_h.size() * 2);
                    id<MTLBuffer> bw = to_buf(W.data(), W.size() * 4);
                    id<MTLBuffer> bs = to_buf(S.data(), S.size() * 2);
                    id<MTLBuffer> bb = to_buf(B.data(), B.size() * 2);
                    id<MTLBuffer> blg = to_buf(nullptr, M * V * 4);
                    id<MTLBuffer> bbv = to_buf(nullptr, M * n_blks * 4);
                    id<MTLBuffer> bbi = to_buf(nullptr, M * n_blks * 4);
                    id<MTLBuffer> bot = to_buf(nullptr, M * 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mg_pso("mg_lm_head_smallm_q8")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                    [enc setBuffer:blg offset:0 atIndex:4]; [enc setBuffer:bbv offset:0 atIndex:5];
                    [enc setBuffer:bbi offset:0 atIndex:6]; [enc setBytes:&V length:4 atIndex:7];
                    [enc setBytes:&H length:4 atIndex:8]; [enc setBytes:&M length:4 atIndex:9];
                    [enc setBytes:&out_m length:4 atIndex:10]; [enc setBytes:&scap length:4 atIndex:11];
                    [enc setBytes:&save_lg length:4 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:mg_pso("mg_argmax_reduce")];
                    [enc setBuffer:bbv offset:0 atIndex:0]; [enc setBuffer:bbi offset:0 atIndex:1];
                    [enc setBuffer:bot offset:0 atIndex:2]; [enc setBytes:&n_blks length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* glg = (const float*)[blg contents];
                    const uint32_t* got = (const uint32_t*)[bot contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < ref_lg.size(); ++i) max_err = std::max(max_err, std::fabs((double)glg[i] - ref_lg[i]));
                    int match = 0;
                    for (uint32_t m = 0; m < M; ++m) if (got[m] == ref_arg[m]) ++match;
                    bool ok = (match == (int)M) && (max_err < 3e-3);
                    printf("[%s] %-36s %d/%u argmax, max_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer LM-Head AMX16+Softcap", match, M, max_err);
                    if (!ok) ++fails;
                }

                // Helper for Q8 GEMV/GEMM tests
                auto test_q8_matmul = [&](const char* kname, const char* label,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          MTLSize grid, MTLSize tpg, bool pass_M, double tol) {
                    const uint32_t NG = K / 64, KU = K / 4;
                    std::vector<__fp16> x_h((size_t)M * K);
                    for (auto& v : x_h) v = (__fp16)(ud(rng) * 0.5f);
                    std::vector<uint32_t> W((size_t)N * KU);
                    std::vector<uint16_t> S((size_t)N * NG), B((size_t)N * NG);
                    for (uint32_t r = 0; r < N; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            S[r * NG + g] = f32_to_bf16(0.004f + 0.002f * std::fabs(ud(rng)));
                            B[r * NG + g] = f32_to_bf16(-0.5f * ud(rng));
                        }
                        for (uint32_t u = 0; u < KU; ++u) W[r * KU + u] = rng();
                    }
                    std::vector<double> ref((size_t)M * N, 0.0);
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t r = 0; r < N; ++r) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                uint32_t q = (W[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                double wv = (double)q * bf16_to_f32(S[r * NG + (k >> 6)]) + bf16_to_f32(B[r * NG + (k >> 6)]);
                                acc += wv * (double)(float)x_h[m * K + k];
                            }
                            ref[m * N + r] = acc;
                        }
                    id<MTLBuffer> bx = to_buf(x_h.data(), x_h.size() * 2);
                    id<MTLBuffer> bw = to_buf(W.data(), W.size() * 4);
                    id<MTLBuffer> bs = to_buf(S.data(), S.size() * 2);
                    id<MTLBuffer> bb = to_buf(B.data(), B.size() * 2);
                    id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * N * 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mg_pso(kname)];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                    [enc setBuffer:bo offset:0 atIndex:4];
                    [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                    if (pass_M) [enc setBytes:&M length:4 atIndex:7];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[bo contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs((double)got[i] - ref[i]));
                    bool ok = max_err < tol;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", label, max_err);
                    if (!ok) ++fails;
                };

                // 5. mg_qgemv_q8_g64 (M=1, N=256, K=512, 64t)
                test_q8_matmul("mg_qgemv_q8_g64", "MuseGlimmer Q8 GEMV (M=1, 256x512)",
                               1, 256, 512, MTLSizeMake((256 + 3) / 4, 1, 1), MTLSizeMake(64, 1, 1), false, 3e-3);

                // 6. mg_qgemm_q8_amx32_m8 (M=8, N=128, K=512)
                test_q8_matmul("mg_qgemm_q8_amx32_m8", "MuseGlimmer Q8 AMX32 M8 (8, 128x512)",
                               8, 128, 512, MTLSizeMake((128 + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1), true, 3e-3);

                // 7. mg_qgemm_q8_amx32_m16 (M=16, N=128, K=512)
                test_q8_matmul("mg_qgemm_q8_amx32_m16", "MuseGlimmer Q8 AMX32 M16 (16,128x512)",
                               16, 128, 512, MTLSizeMake((128 + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1), true, 3e-3);

                // 8. mg_qgemm_prefill_64x64_q8 (M=75, N=192, K=512 — interior & boundary tiles!)
                //    Note: FP16 weight staging in sB matches FP16-dequantized reference to ~2e-5 (max_err vs FP64 ~5e-3 on |out|~3)
                test_q8_matmul("mg_qgemm_prefill_64x64_q8", "MuseGlimmer Q8 Prefill64 (75,192x512)",
                               75, 192, 512, MTLSizeMake((192 + 63) / 64, (75 + 63) / 64, 1), MTLSizeMake(128, 1, 1), true, 8e-3);

                // 9. mg_qgemm_q8_amx16n_sk4 & sk2 (M=8, N=256, K=512 — 16 rows/TG)
                test_q8_matmul("mg_qgemm_q8_amx16n_sk4", "MuseGlimmer Q8 AMX16N SK4 (8,256x512)",
                               8, 256, 512, MTLSizeMake((256 + 15) / 16, 1, 1), MTLSizeMake(128, 1, 1), true, 3e-3);
                test_q8_matmul("mg_qgemm_q8_amx16n_sk2", "MuseGlimmer Q8 AMX16N SK2 (8,256x512)",
                               8, 256, 512, MTLSizeMake((256 + 15) / 16, 1, 1), MTLSizeMake(64, 1, 1), true, 3e-3);

                // 9b. Fused Gate+Up+SwiGLU (M=1 GEMV & M=8 AMX8 SK4)
                {
                    const uint32_t N = 256, K = 512, NG = K / 64, KU = K / 4;
                    std::vector<uint32_t> Wg(N * KU), Wu(N * KU);
                    std::vector<uint16_t> Sg(N * NG), Bg(N * NG), Su(N * NG), Bu(N * NG);
                    for (uint32_t r = 0; r < N; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            Sg[r * NG + g] = f32_to_bf16(0.01f); Bg[r * NG + g] = f32_to_bf16(-1.28f);
                            Su[r * NG + g] = f32_to_bf16(0.01f); Bu[r * NG + g] = f32_to_bf16(-1.28f);
                        }
                        for (uint32_t u = 0; u < KU; ++u) { Wg[r * KU + u] = rng(); Wu[r * KU + u] = rng(); }
                    }
                    auto make_buf = [&](const void* data, size_t sz) {
                        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                        std::memcpy([b contents], data, sz);
                        return b;
                    };
                    id<MTLBuffer> bWg = make_buf(Wg.data(), Wg.size() * 4), bSg = make_buf(Sg.data(), Sg.size() * 2), bBg = make_buf(Bg.data(), Bg.size() * 2);
                    id<MTLBuffer> bWu = make_buf(Wu.data(), Wu.size() * 4), bSu = make_buf(Su.data(), Su.size() * 2), bBu = make_buf(Bu.data(), Bu.size() * 2);

                    for (uint32_t M : {1u, 8u}) {
                        std::vector<__fp16> x_h(M * K);
                        for (auto& v : x_h) v = (__fp16)(ud(rng) * 0.5f);
                        id<MTLBuffer> bX = make_buf(x_h.data(), x_h.size() * 2);
                        id<MTLBuffer> bOut = [dev newBufferWithLength:M * N * 2 options:MTLResourceStorageModeShared];
                        const char* kname = (M == 1u) ? "mg_qgemv_q8_g64_gate_up_swiglu" : "mg_qgemm_q8_amx8_gate_up_swiglu";
                        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[mg_lib newFunctionWithName:[NSString stringWithUTF8String:kname]] error:nil];
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:bX offset:0 atIndex:0];
                        [enc setBuffer:bWg offset:0 atIndex:1]; [enc setBuffer:bSg offset:0 atIndex:2]; [enc setBuffer:bBg offset:0 atIndex:3];
                        [enc setBuffer:bWu offset:0 atIndex:4]; [enc setBuffer:bSu offset:0 atIndex:5]; [enc setBuffer:bBu offset:0 atIndex:6];
                        [enc setBuffer:bOut offset:0 atIndex:7];
                        [enc setBytes:&N length:4 atIndex:8]; [enc setBytes:&K length:4 atIndex:9];
                        if (M == 1u) {
                            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            [enc setBytes:&M length:4 atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const __fp16* got = (const __fp16*)[bOut contents];
                        double max_err = 0.0;
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t r = 0; r < N; ++r) {
                                double gv = 0.0, uv = 0.0;
                                for (uint32_t g = 0; g < NG; ++g) {
                                    double sg = bf16_to_f32(Sg[r * NG + g]), bg = bf16_to_f32(Bg[r * NG + g]);
                                    double su = bf16_to_f32(Su[r * NG + g]), bu = bf16_to_f32(Bu[r * NG + g]);
                                    for (uint32_t c = 0; c < 64; ++c) {
                                        uint32_t k = g * 64 + c;
                                        double xv = (double)x_h[m * K + k];
                                        uint32_t wg_b = (Wg[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                        uint32_t wu_b = (Wu[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                        gv += xv * (wg_b * sg + bg);
                                        uv += xv * (wu_b * su + bu);
                                    }
                                }
                                double ref = (gv / (1.0 + std::exp(-gv))) * uv;
                                double scale_ref = std::max(1.0, std::abs(ref) + std::abs(gv) + std::abs(uv));
                                double rel = std::abs((double)got[m * N + r] - ref) / scale_ref;
                                max_err = std::max(max_err, rel);
                            }
                        }
                        bool ok = (max_err < (M == 1u ? 5e-3 : 8e-3));
                        printf("[%s] %-36s rel_err=%.2e\n", ok ? "PASS" : "FAIL",
                               M == 1u ? "MuseGlimmer Fused GU+SwiGLU (M=1)" : "MuseGlimmer Fused GU+SwiGLU (M=8)", max_err);
                        if (!ok) ++fails;
                    }
                }

                // 9c. AMX 8x64 Tile-Swizzled Q8 Kernels (M=1, M=8, M=16, Prefill M=75)
                {
                    const uint32_t N = 256, K = 512, NG = K / 64, KU = K / 4;
                    std::vector<uint32_t> W(N * KU);
                    std::vector<uint16_t> S(N * NG), B(N * NG);
                    for (uint32_t r = 0; r < N; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            S[r * NG + g] = f32_to_bf16(0.01f); B[r * NG + g] = f32_to_bf16(-1.28f);
                        }
                        for (uint32_t u = 0; u < KU; ++u) W[r * KU + u] = rng();
                    }
                    auto make_buf = [&](const void* data, size_t sz) {
                        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                        std::memcpy([b contents], data, sz);
                        return b;
                    };
                    id<MTLBuffer> bW0 = make_buf(W.data(), W.size() * 4);
                    id<MTLBuffer> bS0 = make_buf(S.data(), S.size() * 2);
                    id<MTLBuffer> bB0 = make_buf(B.data(), B.size() * 2);
                    id<MTLBuffer> bWs = [dev newBufferWithLength:W.size() * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bSs = [dev newBufferWithLength:S.size() * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bBs = [dev newBufferWithLength:B.size() * 2 options:MTLResourceStorageModeShared];
                    {
                        id<MTLComputePipelineState> psw = [dev newComputePipelineStateWithFunction:[mg_lib newFunctionWithName:@"mg_swizzle_q8_w"] error:nil];
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:psw];
                        [enc setBuffer:bW0 offset:0 atIndex:0]; [enc setBuffer:bS0 offset:0 atIndex:1]; [enc setBuffer:bB0 offset:0 atIndex:2];
                        [enc setBuffer:bWs offset:0 atIndex:3]; [enc setBuffer:bSs offset:0 atIndex:4]; [enc setBuffer:bBs offset:0 atIndex:5];
                        [enc setBytes:&K length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(N >> 3, K >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }

                    auto run_swiz = [&](const char* kname, const char* lbl, uint32_t M, MTLSize grid, bool hasM, double tol) {
                        std::vector<__fp16> x_h(M * K);
                        for (auto& v : x_h) v = (__fp16)(ud(rng) * 0.5f);
                        id<MTLBuffer> bX = make_buf(x_h.data(), x_h.size() * 2);
                        id<MTLBuffer> bOut = [dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
                        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[mg_lib newFunctionWithName:[NSString stringWithUTF8String:kname]] error:nil];
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:bX offset:0 atIndex:0];
                        [enc setBuffer:bWs offset:0 atIndex:1]; [enc setBuffer:bSs offset:0 atIndex:2]; [enc setBuffer:bBs offset:0 atIndex:3];
                        [enc setBuffer:bOut offset:0 atIndex:4];
                        [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                        if (hasM) [enc setBytes:&M length:4 atIndex:7];
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const float* got = (const float*)[bOut contents];
                        double max_err = 0.0;
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t r = 0; r < N; ++r) {
                                double acc = 0.0;
                                for (uint32_t g = 0; g < NG; ++g) {
                                    double sc = bf16_to_f32(S[r * NG + g]), bi = bf16_to_f32(B[r * NG + g]);
                                    for (uint32_t c = 0; c < 64; ++c) {
                                        uint32_t k = g * 64 + c;
                                        uint32_t wb = (W[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                        acc += (double)x_h[m * K + k] * (wb * sc + bi);
                                    }
                                }
                                max_err = std::max(max_err, std::abs((double)got[m * N + r] - acc));
                            }
                        }
                        bool ok = (max_err < tol);
                        printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", lbl, max_err);
                        if (!ok) ++fails;
                    };
                    run_swiz("mg_qgemv_q8_swiz_sk4",         "MuseGlimmer Q8 Swiz GEMV (M=1)",      1,  MTLSizeMake(N >> 3, 1, 1), false, 3e-3);
                    run_swiz("mg_qgemm_q8_amx8_swiz",        "MuseGlimmer Q8 Swiz AMX8 (M=8)",      8,  MTLSizeMake(N >> 3, 1, 1), true,  8e-3);
                    run_swiz("mg_qgemm_q8_amx16_swiz",       "MuseGlimmer Q8 Swiz AMX16 (M=16)",    16, MTLSizeMake(N >> 3, 1, 1), true,  8e-3);
                    run_swiz("mg_qgemm_prefill_64x64_q8_swiz","MuseGlimmer Q8 Swiz Prefill (M=75)", 75, MTLSizeMake((N+63)/64, (75+63)/64, 1), true, 8e-3);
                }

                // 10. mg_lm_head_m1_q8 (V=2048, H=256, 64t, softcap + exact argmax!)
                {
                    const uint32_t V = 2048, H = 256, NG = H / 64, KU = H / 4, save_lg = 1;
                    const uint32_t n_blks = (V + 7) / 8;
                    const float out_m = 0.196116135f, scap = 20.0f;
                    std::vector<__fp16> x_h(H);
                    for (auto& v : x_h) v = (__fp16)(ud(rng) * 0.5f);
                    std::vector<uint32_t> W((size_t)V * KU);
                    std::vector<uint16_t> S((size_t)V * NG), B((size_t)V * NG);
                    for (uint32_t r = 0; r < V; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            S[r * NG + g] = f32_to_bf16(0.01f);
                            B[r * NG + g] = f32_to_bf16(-1.28f);
                        }
                        for (uint32_t u = 0; u < KU; ++u) W[r * KU + u] = rng();
                    }
                    double bv = -1e30; uint32_t ref_arg = 0;
                    std::vector<double> ref_lg(V, 0.0);
                    for (uint32_t r = 0; r < V; ++r) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < H; ++k) {
                            uint32_t q = (W[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                            double wv = (double)q * bf16_to_f32(S[r * NG + (k >> 6)]) + bf16_to_f32(B[r * NG + (k >> 6)]);
                            acc += wv * (double)(float)x_h[k];
                        }
                        double lg = scap * std::tanh((acc * out_m) / scap);
                        ref_lg[r] = lg;
                        if (lg > bv) { bv = lg; ref_arg = r; }
                    }
                    id<MTLBuffer> bx = to_buf(x_h.data(), x_h.size() * 2);
                    id<MTLBuffer> bw = to_buf(W.data(), W.size() * 4);
                    id<MTLBuffer> bs = to_buf(S.data(), S.size() * 2);
                    id<MTLBuffer> bb = to_buf(B.data(), B.size() * 2);
                    id<MTLBuffer> blg = to_buf(nullptr, V * 4);
                    id<MTLBuffer> bbv = to_buf(nullptr, n_blks * 4);
                    id<MTLBuffer> bbi = to_buf(nullptr, n_blks * 4);
                    id<MTLBuffer> bot = to_buf(nullptr, 4);
                    uint32_t M1 = 1;
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mg_pso("mg_lm_head_m1_q8")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                    [enc setBuffer:blg offset:0 atIndex:4]; [enc setBuffer:bbv offset:0 atIndex:5];
                    [enc setBuffer:bbi offset:0 atIndex:6]; [enc setBytes:&V length:4 atIndex:7];
                    [enc setBytes:&H length:4 atIndex:8]; [enc setBytes:&out_m length:4 atIndex:9];
                    [enc setBytes:&scap length:4 atIndex:10]; [enc setBytes:&save_lg length:4 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:mg_pso("mg_argmax_reduce")];
                    [enc setBuffer:bbv offset:0 atIndex:0]; [enc setBuffer:bbi offset:0 atIndex:1];
                    [enc setBuffer:bot offset:0 atIndex:2]; [enc setBytes:&n_blks length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* glg = (const float*)[blg contents];
                    const uint32_t got_arg = *(const uint32_t*)[bot contents];
                    double max_err = 0.0;
                    for (uint32_t r = 0; r < V; ++r) max_err = std::max(max_err, std::fabs((double)glg[r] - ref_lg[r]));
                    bool ok = (got_arg == ref_arg) && (max_err < 3e-3);
                    printf("[%s] %-36s argmax=%s, max_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer LM-Head M1+Softcap", got_arg == ref_arg ? "exact" : "DIFF", max_err);
                    if (!ok) ++fails;
                }

                // 11. mg_gqa_splitkv_gqa_stage1 + mg_gqa_splitkv_reduce (32Q/2KV, M=4, seq=512, SWA ring vs mg_gqa_attn_gated!)
                {
                    const uint32_t M = 4, n_q = 32, n_kv = 2, HD = 128, pos0 = 512, cap = 600, use_ring = 1, win = 512, nsp = 8;
                    std::vector<float> q_rot((size_t)M * n_q * HD), g_raw((size_t)M * n_q * HD);
                    std::vector<__fp16> kv_k((size_t)n_kv * cap * HD), kv_v((size_t)n_kv * cap * HD);
                    for (auto& v : q_rot) v = ud(rng) * 0.5f;
                    for (auto& v : g_raw) v = ud(rng);
                    for (auto& v : kv_k) v = (__fp16)(ud(rng) * 0.5f);
                    for (auto& v : kv_v) v = (__fp16)(ud(rng) * 0.5f);

                    id<MTLBuffer> bqr = to_buf(q_rot.data(), q_rot.size() * 4);
                    id<MTLBuffer> bg  = to_buf(g_raw.data(), g_raw.size() * 4);
                    id<MTLBuffer> bkk = to_buf(kv_k.data(), kv_k.size() * 2);
                    id<MTLBuffer> bkv = to_buf(kv_v.data(), kv_v.size() * 2);
                    id<MTLBuffer> bpo = to_buf(nullptr, (size_t)M * n_q * nsp * HD * 4);
                    id<MTLBuffer> bpm = to_buf(nullptr, (size_t)M * n_q * nsp * 2 * 4);
                    id<MTLBuffer> bo_ref = to_buf(nullptr, (size_t)M * n_q * HD * 2);
                    id<MTLBuffer> bo_gqa = to_buf(nullptr, (size_t)M * n_q * HD * 2);

                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    // Reference: mg_gqa_attn_gated
                    [enc setComputePipelineState:mg_pso("mg_gqa_attn_gated")];
                    [enc setBuffer:bqr offset:0 atIndex:0]; [enc setBuffer:bg offset:0 atIndex:1];
                    [enc setBuffer:bkk offset:0 atIndex:2]; [enc setBuffer:bkv offset:0 atIndex:3];
                    [enc setBuffer:bo_ref offset:0 atIndex:4]; [enc setBytes:&pos0 length:4 atIndex:5];
                    [enc setBytes:&win length:4 atIndex:6]; [enc setBytes:&cap length:4 atIndex:7];
                    [enc setBytes:&use_ring length:4 atIndex:8]; [enc setBytes:&n_q length:4 atIndex:9];
                    [enc setBytes:&n_kv length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // GQA-Grouped Split-KV Stage 1 + Stage 2
                    [enc setComputePipelineState:mg_pso("mg_gqa_splitkv_gqa_stage1")];
                    [enc setBuffer:bqr offset:0 atIndex:0]; [enc setBuffer:bkk offset:0 atIndex:1];
                    [enc setBuffer:bkv offset:0 atIndex:2]; [enc setBuffer:bpo offset:0 atIndex:3];
                    [enc setBuffer:bpm offset:0 atIndex:4]; [enc setBytes:&pos0 length:4 atIndex:5];
                    [enc setBytes:&win length:4 atIndex:6]; [enc setBytes:&cap length:4 atIndex:7];
                    [enc setBytes:&use_ring length:4 atIndex:8]; [enc setBytes:&n_q length:4 atIndex:9];
                    [enc setBytes:&n_kv length:4 atIndex:10]; [enc setBytes:&nsp length:4 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, nsp, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:mg_pso("mg_gqa_splitkv_reduce")];
                    [enc setBuffer:bpo offset:0 atIndex:0]; [enc setBuffer:bpm offset:0 atIndex:1];
                    [enc setBuffer:bg offset:0 atIndex:2]; [enc setBuffer:bo_gqa offset:0 atIndex:3];
                    [enc setBytes:&n_q length:4 atIndex:4]; [enc setBytes:&nsp length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const __fp16* r_out = (const __fp16*)[bo_ref contents];
                    const __fp16* g_out = (const __fp16*)[bo_gqa contents];
                    double max_err = 0.0;
                    for (size_t i = 0; i < (size_t)M * n_q * HD; ++i)
                        max_err = std::max(max_err, std::fabs((double)(float)g_out[i] - (double)(float)r_out[i]));
                    bool ok = max_err < 1e-3;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer GQA Split-KV (32Q/2KV)", max_err);
                    if (!ok) ++fails;
                }
                // 12. Tiled Hardware AMX FlashAttention-2 Prefill GQA (Full + SWA ring parity vs mg_gqa_attn_gated)
                {
                    const uint32_t M = 53, n_q = 32, n_kv = 2, HD = 128, pos0 = 200, cap = 320;
                    std::vector<float> q_rot((size_t)M * n_q * HD), g_raw((size_t)M * n_q * HD);
                    std::vector<__fp16> kv_k((size_t)n_kv * cap * HD), kv_v((size_t)n_kv * cap * HD);
                    for (auto& v : q_rot) v = ud(rng) * 0.6f;
                    for (auto& v : g_raw) v = ud(rng);
                    for (auto& v : kv_k) v = (__fp16)(ud(rng) * 0.6f);
                    for (auto& v : kv_v) v = (__fp16)(ud(rng) * 0.5f);

                    id<MTLBuffer> bqr = to_buf(q_rot.data(), q_rot.size() * 4);
                    id<MTLBuffer> bg  = to_buf(g_raw.data(), g_raw.size() * 4);
                    id<MTLBuffer> bkk = to_buf(kv_k.data(), kv_k.size() * 2);
                    id<MTLBuffer> bkv = to_buf(kv_v.data(), kv_v.size() * 2);
                    id<MTLBuffer> bo_ref = to_buf(nullptr, (size_t)M * n_q * HD * 2);
                    id<MTLBuffer> bo_amx = to_buf(nullptr, (size_t)M * n_q * HD * 2);

                    double worst_err = 0.0;
                    for (uint32_t mode = 0; mode < 2u; ++mode) {
                        uint32_t win = (mode == 0u) ? 0u : 128u;
                        uint32_t use_ring = mode;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:mg_pso("mg_gqa_attn_gated")];
                        [enc setBuffer:bqr offset:0 atIndex:0]; [enc setBuffer:bg offset:0 atIndex:1];
                        [enc setBuffer:bkk offset:0 atIndex:2]; [enc setBuffer:bkv offset:0 atIndex:3];
                        [enc setBuffer:bo_ref offset:0 atIndex:4]; [enc setBytes:&pos0 length:4 atIndex:5];
                        [enc setBytes:&win length:4 atIndex:6]; [enc setBytes:&cap length:4 atIndex:7];
                        [enc setBytes:&use_ring length:4 atIndex:8]; [enc setBytes:&n_q length:4 atIndex:9];
                        [enc setBytes:&n_kv length:4 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:mg_pso("mg_gqa_prefill_amx")];
                        [enc setBuffer:bqr offset:0 atIndex:0]; [enc setBuffer:bg offset:0 atIndex:1];
                        [enc setBuffer:bkk offset:0 atIndex:2]; [enc setBuffer:bkv offset:0 atIndex:3];
                        [enc setBuffer:bo_amx offset:0 atIndex:4]; [enc setBytes:&pos0 length:4 atIndex:5];
                        [enc setBytes:&win length:4 atIndex:6]; [enc setBytes:&cap length:4 atIndex:7];
                        [enc setBytes:&use_ring length:4 atIndex:8]; [enc setBytes:&n_q length:4 atIndex:9];
                        [enc setBytes:&n_kv length:4 atIndex:10]; [enc setBytes:&M length:4 atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, (M + 15u) >> 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const __fp16* r_out = (const __fp16*)[bo_ref contents];
                        const __fp16* a_out = (const __fp16*)[bo_amx contents];
                        for (size_t i = 0; i < (size_t)M * n_q * HD; ++i)
                            worst_err = std::max(worst_err, std::fabs((double)(float)a_out[i] - (double)(float)r_out[i]));
                    }
                    bool ok = worst_err < 2e-3;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MuseGlimmer Prefill AMX FA2 (Full+SWA)", worst_err);
                    if (!ok) ++fails;
                }
            }
        }

        // ================================================================
        // MiniCPM-o 5.5 Metal Kernel Parity Tests (LLM Q8 + Omni BF16)
        // ================================================================
        {
            printf("\n--- MiniCPM-o 5.5 Kernel Parity Tests ---\n");
            NSError* mc_err = nil;
            NSString* mc_src = [NSString stringWithContentsOfFile:@"src/models/minicpmo/kernels.metal" encoding:NSUTF8StringEncoding error:&mc_err];
            MTLCompileOptions* mc_opts = [MTLCompileOptions new];
            mc_opts.mathMode = MTLMathModeFast;
            id<MTLLibrary> mc_lib = mc_src ? [dev newLibraryWithSource:mc_src options:mc_opts error:&mc_err] : nil;
            if (!mc_lib) {
                printf("[FAIL] MiniCPM-o kernels.metal compile: %s\n", mc_err ? [[mc_err localizedDescription] UTF8String] : "?");
                ++fails;
            } else {
                std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
                auto mc_pso = [&](const char* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [mc_lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                    NSError* e = nil;
                    return fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
                };

                // 1. mc_rmsnorm_m1 (D=2048, centered 1+w RMSNorm)
                {
                    const uint32_t D = 2048;
                    const float eps = 1e-6f, norm_off = 1.0f;
                    std::vector<float> x(D);
                    std::vector<uint16_t> w(D);
                    for (uint32_t i = 0; i < D; ++i) { x[i] = ud(rng); w[i] = f32_to_bf16(ud(rng) * 0.2f); }
                    double ss = 0.0;
                    for (float v : x) ss += (double)v * v;
                    double inv = 1.0 / std::sqrt(ss / D + eps);
                    std::vector<double> ref(D);
                    for (uint32_t i = 0; i < D; ++i) ref[i] = (double)x[i] * inv * ((double)bf16_to_f32(w[i]) + 1.0);

                    id<MTLBuffer> bx = to_buf(x.data(), D * 4);
                    id<MTLBuffer> bw = to_buf(w.data(), D * 2);
                    id<MTLBuffer> bo = to_buf(nullptr, D * 4);
                    id<MTLBuffer> boh = to_buf(nullptr, D * 2);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mc_pso("mc_rmsnorm_m1")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bo offset:0 atIndex:2]; [enc setBuffer:boh offset:0 atIndex:3];
                    [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                    [enc setBytes:&norm_off length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[bo contents];
                    double max_err = 0.0;
                    for (uint32_t i = 0; i < D; ++i) max_err = std::max(max_err, std::fabs((double)got[i] - ref[i]));
                    bool ok = max_err < 1e-4;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MiniCPM-o Centered RMSNorm (1+w)", max_err);
                    if (!ok) ++fails;
                }

                // 2. mc_qgemm_prefill_sgmm64_q8 (M=37, N=128, K=256)
                {
                    const uint32_t M = 37, N = 128, K = 256, NG = K / 64, KU = K / 4, op = 0;
                    std::vector<float> x((size_t)M * K);
                    for (auto& v : x) v = ud(rng) * 0.5f;
                    std::vector<uint32_t> W((size_t)N * KU);
                    std::vector<uint16_t> S((size_t)N * NG), B((size_t)N * NG);
                    for (uint32_t r = 0; r < N; ++r) {
                        for (uint32_t g = 0; g < NG; ++g) {
                            S[r * NG + g] = f32_to_bf16(0.01f);
                            B[r * NG + g] = f32_to_bf16(-1.28f);
                        }
                        for (uint32_t u = 0; u < KU; ++u) W[r * KU + u] = rng();
                    }
                    id<MTLBuffer> bx = to_buf(x.data(), x.size() * 4);
                    id<MTLBuffer> bw = to_buf(W.data(), W.size() * 4);
                    id<MTLBuffer> bs = to_buf(S.data(), S.size() * 2);
                    id<MTLBuffer> bb = to_buf(B.data(), B.size() * 2);
                    id<MTLBuffer> bo = to_buf(nullptr, (size_t)M * N * 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mc_pso("mc_qgemm_prefill_sgmm64_q8")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bs offset:0 atIndex:2]; [enc setBuffer:bb offset:0 atIndex:3];
                    [enc setBuffer:bo offset:0 atIndex:4]; [enc setBytes:&N length:4 atIndex:5];
                    [enc setBytes:&K length:4 atIndex:6]; [enc setBytes:&M length:4 atIndex:7];
                    [enc setBytes:&op length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[bo contents];
                    double max_err = 0.0;
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t r = 0; r < N; ++r) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                uint32_t q = (W[r * KU + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu;
                                double wv = q * bf16_to_f32(S[r * NG + (k >> 6)]) + bf16_to_f32(B[r * NG + (k >> 6)]);
                                acc += (double)x[m * K + k] * wv;
                            }
                            max_err = std::max(max_err, std::fabs((double)got[m * N + r] - acc));
                        }
                    }
                    bool ok = max_err < 1e-2;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MiniCPM-o AMX Q8 Prefill GEMM", max_err);
                    if (!ok) ++fails;
                }

                // 3. mc_bf16_gemm (Omni Vision/Audio/TTS AMX BF16 GEMM + bias + GELU-tanh)
                {
                    struct P { uint32_t M, N, K, has_bias, act_mode, add_res, w_is_f32; };
                    P p{29, 96, 128, 1, 1, 0, 0};
                    std::vector<float> x((size_t)p.M * p.K);
                    std::vector<uint16_t> W((size_t)p.N * p.K), b(p.N);
                    for (auto& v : x) v = ud(rng) * 0.5f;
                    for (auto& v : W) v = f32_to_bf16(ud(rng) * 0.2f);
                    for (auto& v : b) v = f32_to_bf16(ud(rng) * 0.1f);
                    id<MTLBuffer> bx = to_buf(x.data(), x.size() * 4);
                    id<MTLBuffer> bw = to_buf(W.data(), W.size() * 2);
                    id<MTLBuffer> bb = to_buf(b.data(), b.size() * 2);
                    id<MTLBuffer> bo = to_buf(nullptr, (size_t)p.M * p.N * 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mc_pso("mc_bf16_gemm")];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bo offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((p.N + 31) / 32, (p.M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* got = (const float*)[bo contents];
                    double max_err = 0.0;
                    for (uint32_t m = 0; m < p.M; ++m) {
                        for (uint32_t r = 0; r < p.N; ++r) {
                            double acc = bf16_to_f32(b[r]);
                            for (uint32_t k = 0; k < p.K; ++k) acc += (double)x[m * p.K + k] * bf16_to_f32(W[r * p.K + k]);
                            double ref = 0.5 * acc * (1.0 + std::tanh(0.7978845608 * (acc + 0.044715 * acc * acc * acc)));
                            max_err = std::max(max_err, std::fabs((double)got[m * p.N + r] - ref));
                        }
                    }
                    bool ok = max_err < 3e-3;
                    printf("[%s] %-36s max_err=%.2e\n", ok ? "PASS" : "FAIL", "MiniCPM-o Omni BF16 AMX GEMM+GELU", max_err);
                    if (!ok) ++fails;
                }
            }
        }
    }

    printf("\n=== SUMMARY: %s (%d failures) ===\n", fails == 0 ? "ALL TESTS PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}
