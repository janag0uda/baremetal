#import "omni.hpp"
#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace baremetal::minicpmo {

namespace {

static double now_ms() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

static inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float read_raw_elem(const RawTensor& t, size_t idx) {
    if (!t.host_ptr) return 0.0f;
    if (t.is_f32) return ((const float*)t.host_ptr)[idx];
    return bf16_u16_to_f32(((const uint16_t*)t.host_ptr)[idx]);
}

struct Bf16GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
    uint32_t act_mode;
    uint32_t add_res;
    uint32_t w_is_f32;
};

struct MhaParams {
    uint32_t M_q;
    uint32_t M_kv;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t causal;
    uint32_t pos_offset;
    float scale;
};

// Decode PNG/JPEG/WebP -> 448x448 RGB float normalized to [-1, 1]
static bool decode_image_rgb_448(const uint8_t* data, size_t len, int img_size, std::vector<float>& rgb_out) {
    if (!data || len == 0) return false;
    CFDataRef cf_data = CFDataCreate(kCFAllocatorDefault, data, (CFIndex)len);
    if (!cf_data) return false;
    CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
    CFRelease(cf_data);
    if (!src) return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return false;

    std::vector<uint8_t> rgba((size_t)img_size * img_size * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), (size_t)img_size, (size_t)img_size, 8, (size_t)img_size * 4, cs,
        (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) { CGImageRelease(img); return false; }

    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, img_size, img_size));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, img_size, img_size), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    rgb_out.resize((size_t)img_size * img_size * 3);
    for (int i = 0; i < img_size * img_size; ++i) {
        rgb_out[i * 3 + 0] = (rgba[i * 4 + 0] / 255.0f - 0.5f) / 0.5f;
        rgb_out[i * 3 + 1] = (rgba[i * 4 + 1] / 255.0f - 0.5f) / 0.5f;
        rgb_out[i * 3 + 2] = (rgba[i * 4 + 2] / 255.0f - 0.5f) / 0.5f;
    }
    return true;
}

// Parse WAV (16-bit PCM or 32-bit float) and linear-resample to 16 kHz mono
static bool decode_wav_to_16k(const uint8_t* data, size_t len, std::vector<float>& pcm16k) {
    if (!data || len < 44) return false;
    int sample_rate = 16000;
    int channels = 1;
    int bits_per_sample = 16;
    int audio_format = 1;
    const uint8_t* pcm_ptr = data;
    size_t pcm_bytes = len;

    if (memcmp(data, "RIFF", 4) == 0 && memcmp(data + 8, "WAVE", 4) == 0) {
        size_t pos = 12;
        bool found_data = false;
        while (pos + 8 <= len) {
            uint32_t chunk_sz = 0;
            memcpy(&chunk_sz, data + pos + 4, 4);
            if (memcmp(data + pos, "fmt ", 4) == 0 && pos + 8 + 16 <= len) {
                uint16_t af = 0, ch = 0, bps = 0;
                uint32_t sr = 0;
                memcpy(&af, data + pos + 8, 2);
                memcpy(&ch, data + pos + 10, 2);
                memcpy(&sr, data + pos + 12, 4);
                memcpy(&bps, data + pos + 22, 2);
                audio_format = af;
                channels = std::max(1, (int)ch);
                sample_rate = std::max(8000, (int)sr);
                bits_per_sample = bps;
            } else if (memcmp(data + pos, "data", 4) == 0) {
                pcm_ptr = data + pos + 8;
                pcm_bytes = std::min((size_t)chunk_sz, len - (pos + 8));
                found_data = true;
                break;
            }
            pos += 8 + chunk_sz + (chunk_sz & 1u);
        }
        if (!found_data) return false;
    }

    std::vector<float> mono;
    if (audio_format == 3 && bits_per_sample == 32) {
        size_t n_frames = pcm_bytes / (4 * channels);
        mono.resize(n_frames);
        const float* fp = (const float*)pcm_ptr;
        for (size_t i = 0; i < n_frames; ++i) {
            float s = 0.0f;
            for (int c = 0; c < channels; ++c) s += fp[i * channels + c];
            mono[i] = s / channels;
        }
    } else {
        size_t n_frames = pcm_bytes / (2 * channels);
        mono.resize(n_frames);
        const int16_t* ip = (const int16_t*)pcm_ptr;
        for (size_t i = 0; i < n_frames; ++i) {
            float s = 0.0f;
            for (int c = 0; c < channels; ++c) s += ip[i * channels + c] / 32768.0f;
            mono[i] = s / channels;
        }
    }
    if (mono.empty()) return false;

    if (sample_rate == 16000) {
        pcm16k = std::move(mono);
        return true;
    }
    double ratio = (double)sample_rate / 16000.0;
    size_t out_n = std::max<size_t>(1, (size_t)std::floor(mono.size() / ratio));
    pcm16k.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        double src = i * ratio;
        size_t i0 = (size_t)src;
        size_t i1 = std::min(i0 + 1, mono.size() - 1);
        float frac = (float)(src - i0);
        pcm16k[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
    }
    return true;
}

// Whisper 80-bin log-mel spectrogram (n_fft=400, hop=160, 16kHz)
static void compute_whisper_log_mel(const std::vector<float>& pcm16k,
                                    std::vector<float>& mel_out, int& n_frames) {
    constexpr int n_fft = 400;
    constexpr int hop = 160;
    constexpr int n_mels = 80;
    constexpr int n_bins = n_fft / 2 + 1; // 201
    constexpr float sr = 16000.0f;

    // Pad reflect/zero by n_fft/2 on both sides
    int pad = n_fft / 2;
    std::vector<float> padded(pcm16k.size() + 2 * pad, 0.0f);
    memcpy(padded.data() + pad, pcm16k.data(), pcm16k.size() * sizeof(float));

    n_frames = std::max(1, (int)((padded.size() - n_fft) / hop));
    // Cap at 3000 frames (30s Whisper max)
    n_frames = std::min(n_frames, 3000);

    // Hann window
    std::vector<float> win(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / n_fft));
    }

    // Slaney mel filterbank [80, 201]
    auto hz_to_mel = [](float hz) { return 2595.0f * log10f(1.0f + hz / 700.0f); };
    auto mel_to_hz = [](float m) { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); };
    float mel_lo = hz_to_mel(0.0f);
    float mel_hi = hz_to_mel(sr * 0.5f);
    std::vector<float> mel_pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        mel_pts[i] = mel_to_hz(mel_lo + (mel_hi - mel_lo) * i / (n_mels + 1));
    }
    std::vector<float> fb(n_mels * n_bins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        float f_l = mel_pts[m], f_c = mel_pts[m + 1], f_r = mel_pts[m + 2];
        float enorm = 2.0f / std::max(f_r - f_l, 1e-6f);
        for (int b = 0; b < n_bins; ++b) {
            float f = b * (sr / n_fft);
            if (f >= f_l && f <= f_c) fb[m * n_bins + b] = ((f - f_l) / std::max(f_c - f_l, 1e-6f)) * enorm;
            else if (f > f_c && f <= f_r) fb[m * n_bins + b] = ((f_r - f) / std::max(f_r - f_c, 1e-6f)) * enorm;
        }
    }

    // DFT basis (400-point real DFT via precomputed cos/sin table — 201x400 = 80k floats, fast via vDSP_dotpr)
    std::vector<float> cos_tab(n_bins * n_fft), sin_tab(n_bins * n_fft);
    for (int b = 0; b < n_bins; ++b) {
        for (int n = 0; n < n_fft; ++n) {
            float ang = 2.0f * (float)M_PI * b * n / n_fft;
            cos_tab[b * n_fft + n] = cosf(ang);
            sin_tab[b * n_fft + n] = -sinf(ang);
        }
    }

    mel_out.assign((size_t)n_frames * n_mels, 0.0f);
    std::vector<float> frame(n_fft), mag2(n_bins);
    float max_log = -1e30f;

    for (int t = 0; t < n_frames; ++t) {
        const float* src = padded.data() + t * hop;
        vDSP_vmul(src, 1, win.data(), 1, frame.data(), 1, n_fft);
        for (int b = 0; b < n_bins; ++b) {
            float re = 0.0f, im = 0.0f;
            vDSP_dotpr(frame.data(), 1, cos_tab.data() + b * n_fft, 1, &re, n_fft);
            vDSP_dotpr(frame.data(), 1, sin_tab.data() + b * n_fft, 1, &im, n_fft);
            mag2[b] = re * re + im * im;
        }
        for (int m = 0; m < n_mels; ++m) {
            float e = 0.0f;
            vDSP_dotpr(mag2.data(), 1, fb.data() + m * n_bins, 1, &e, n_bins);
            float lv = log10f(std::max(e, 1e-10f));
            mel_out[t * n_mels + m] = lv;
            if (lv > max_log) max_log = lv;
        }
    }
    for (float& v : mel_out) {
        v = (std::max(v, max_log - 8.0f) + 4.0f) / 4.0f;
    }
}

// 1D causal convolution helper on CPU (used for Whisper conv1/conv2 and CausalHiFT)
// x: [T, Cin], W: [Cout, Cin, K] (PyTorch) or [Cout, K, Cin] (MLX)
static void conv1d_cpu(const std::vector<float>& x, int T, int Cin,
                       const std::vector<float>& w_out_k_in, const std::vector<float>& bias,
                       int Cout, int K, int stride, int dilation, int pad_left, int pad_right,
                       std::vector<float>& y, int& T_out) {
    int eff_k = (K - 1) * dilation + 1;
    T_out = (T + pad_left + pad_right - eff_k) / stride + 1;
    if (T_out <= 0) { y.clear(); T_out = 0; return; }
    y.assign((size_t)T_out * Cout, 0.0f);

    for (int t = 0; t < T_out; ++t) {
        int in_base = t * stride - pad_left;
        float* yp = y.data() + (size_t)t * Cout;
        if (!bias.empty()) memcpy(yp, bias.data(), (size_t)Cout * sizeof(float));
        for (int k = 0; k < K; ++k) {
            int ti = in_base + k * dilation;
            if (ti < 0 || ti >= T) continue;
            const float* xp = x.data() + (size_t)ti * Cin;
            for (int o = 0; o < Cout; ++o) {
                const float* wp = w_out_k_in.data() + ((size_t)o * K + k) * Cin;
                float dot = 0.0f;
                vDSP_dotpr(xp, 1, wp, 1, &dot, Cin);
                yp[o] += dot;
            }
        }
    }
}

static void extract_conv_w_oki(const RawTensor& t, int Cout, int Cin, int K,
                               std::vector<float>& out_oki) {
    out_oki.assign((size_t)Cout * K * Cin, 0.0f);
    if (!t.valid() || !t.host_ptr) return;
    // Detect layout: PyTorch [Cout, Cin, K] vs MLX [Cout, K, Cin]
    bool is_pytorch = ((int)t.dim1 == Cin && (int)t.dim2 == K && Cin != K);
    for (int o = 0; o < Cout; ++o) {
        for (int k = 0; k < K; ++k) {
            for (int i = 0; i < Cin; ++i) {
                size_t src = is_pytorch
                    ? (((size_t)o * Cin + i) * K + k)
                    : (((size_t)o * K + k) * Cin + i);
                out_oki[((size_t)o * K + k) * Cin + i] = read_raw_elem(t, src);
            }
        }
    }
}

static void extract_vec(const RawTensor& t, int N, std::vector<float>& out) {
    out.assign(N, 0.0f);
    if (!t.valid() || !t.host_ptr) return;
    for (int i = 0; i < N; ++i) out[i] = read_raw_elem(t, i);
}

static inline float gelu_exact_cpu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

} // namespace

struct OmniModules::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    const ModelWeights* W = nullptr;

    id<MTLComputePipelineState> pso_gemm = nil;
    id<MTLComputePipelineState> pso_ln = nil;
    id<MTLComputePipelineState> pso_mha = nil;
    id<MTLComputePipelineState> pso_tts_rms = nil;
    id<MTLComputePipelineState> pso_tts_rope = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;

    id<MTLBuffer> dummy_buf = nil;

    // Helper: dispatch mc_bf16_gemm
    void dispatch_gemm(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_buf, uint64_t x_off,
                       const RawTensor& w, const RawTensor& b,
                       id<MTLBuffer> out_buf, uint64_t out_off,
                       uint32_t M, uint32_t N, uint32_t K,
                       uint32_t act_mode = 0, uint32_t add_res = 0) {
        Bf16GemmParams p{M, N, K, b.valid() ? 1u : 0u, act_mode, add_res, w.is_f32 ? 1u : 0u};
        [enc setComputePipelineState:pso_gemm];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.buf offset:w.off atIndex:1];
        [enc setBuffer:(b.valid() ? b.buf : dummy_buf) offset:(b.valid() ? b.off : 0) atIndex:2];
        [enc setBuffer:out_buf offset:out_off atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_ln(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x_buf, const RawTensor& w, const RawTensor& b,
                     id<MTLBuffer> out_buf, uint32_t M, uint32_t D, float eps) {
        uint32_t is_f32 = w.is_f32 ? 1u : 0u;
        [enc setComputePipelineState:pso_ln];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:w.buf offset:w.off atIndex:1];
        [enc setBuffer:b.buf offset:b.off atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&D length:sizeof(D) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        [enc setBytes:&is_f32 length:sizeof(is_f32) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_mha(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> q_buf, id<MTLBuffer> k_buf, id<MTLBuffer> v_buf, id<MTLBuffer> o_buf,
                      uint32_t M_q, uint32_t M_kv, uint32_t n_heads, uint32_t head_dim,
                      bool causal, uint32_t pos_offset) {
        MhaParams p{M_q, M_kv, n_heads, head_dim, causal ? 1u : 0u, pos_offset, 1.0f / sqrtf((float)head_dim)};
        [enc setComputePipelineState:pso_mha];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:k_buf offset:0 atIndex:1];
        [enc setBuffer:v_buf offset:0 atIndex:2];
        [enc setBuffer:o_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, M_q, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // CausalHiFT weight-norm helper: resolves `<prefix>.weight` or `<prefix>.parametrizations.weight.original{0,1}`
    bool load_hift_conv(const std::string& prefix, int Cout, int Cin, int K,
                        std::vector<float>& w_oki, std::vector<float>& b) {
        const auto& hm = W->hift_map;
        auto it_b = hm.find(prefix + ".bias");
        if (it_b != hm.end()) extract_vec(it_b->second, Cout, b);
        else b.clear();

        auto it_w = hm.find(prefix + ".weight");
        if (it_w != hm.end()) {
            extract_conv_w_oki(it_w->second, Cout, Cin, K, w_oki);
            return true;
        }
        auto it_g = hm.find(prefix + ".parametrizations.weight.original0");
        auto it_v = hm.find(prefix + ".parametrizations.weight.original1");
        if (it_g == hm.end() || it_v == hm.end()) return false;

        std::vector<float> v_oki;
        extract_conv_w_oki(it_v->second, Cout, Cin, K, v_oki);
        w_oki.resize((size_t)Cout * K * Cin);
        for (int o = 0; o < Cout; ++o) {
            float g = read_raw_elem(it_g->second, o);
            float sq = 0.0f;
            const float* vp = v_oki.data() + (size_t)o * K * Cin;
            vDSP_svesq(vp, 1, &sq, (size_t)K * Cin);
            float scale = g / std::max(sqrtf(sq), 1e-12f);
            float* wp = w_oki.data() + (size_t)o * K * Cin;
            vDSP_vsmul(vp, 1, &scale, wp, 1, (size_t)K * Cin);
        }
        return true;
    }

    void run_hift_resblock(const std::string& prefix, int C, int K,
                           std::vector<float>& x, int T) {
        const int dilations[3] = {1, 3, 5};
        for (int d_idx = 0; d_idx < 3; ++d_idx) {
            int dil = dilations[d_idx];
            std::vector<float> a1, a2, w1, b1, w2, b2;
            auto it_a1 = W->hift_map.find(prefix + ".activations1." + std::to_string(d_idx) + ".alpha");
            auto it_a2 = W->hift_map.find(prefix + ".activations2." + std::to_string(d_idx) + ".alpha");
            if (it_a1 != W->hift_map.end()) extract_vec(it_a1->second, C, a1); else a1.assign(C, 1.0f);
            if (it_a2 != W->hift_map.end()) extract_vec(it_a2->second, C, a2); else a2.assign(C, 1.0f);

            std::vector<float> h(x.size());
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < C; ++c) {
                    float v = x[t * C + c];
                    float s = sinf(v * a1[c]);
                    h[t * C + c] = v + (s * s) / std::max(a1[c], 1e-6f);
                }
            }
            if (!load_hift_conv(prefix + ".convs1." + std::to_string(d_idx), C, C, K, w1, b1)) continue;
            std::vector<float> h1;
            int T1 = 0;
            conv1d_cpu(h, T, C, w1, b1, C, K, 1, dil, (K - 1) * dil, 0, h1, T1);

            for (int t = 0; t < T1; ++t) {
                for (int c = 0; c < C; ++c) {
                    float v = h1[t * C + c];
                    float s = sinf(v * a2[c]);
                    h1[t * C + c] = v + (s * s) / std::max(a2[c], 1e-6f);
                }
            }
            if (!load_hift_conv(prefix + ".convs2." + std::to_string(d_idx), C, C, K, w2, b2)) continue;
            std::vector<float> h2;
            int T2 = 0;
            conv1d_cpu(h1, T1, C, w2, b2, C, K, 1, 1, K - 1, 0, h2, T2);
            if (T2 == T) {
                vDSP_vadd(x.data(), 1, h2.data(), 1, x.data(), 1, x.size());
            }
        }
    }
};

OmniModules::OmniModules() : impl_(new Impl()) {}
OmniModules::~OmniModules() { delete impl_; }

bool OmniModules::init(MtlDevHandle dev, MtlQueueHandle queue, MtlLibHandle lib, const ModelWeights* weights) {
    impl_->dev = dev;
    impl_->queue = queue;
    impl_->W = weights;

    auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { fprintf(stderr, "[minicpmo/omni] Missing kernel %s\n", name); return nil; }
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) fprintf(stderr, "[minicpmo/omni] PSO error (%s): %s\n", name, err ? [[err localizedDescription] UTF8String] : "?");
        return p;
    };

    impl_->pso_gemm     = make_pso("mc_bf16_gemm");
    impl_->pso_ln       = make_pso("mc_layernorm_bf16");
    impl_->pso_mha      = make_pso("mc_mha_sdpa");
    impl_->pso_tts_rms  = make_pso("mc_tts_rmsnorm");
    impl_->pso_tts_rope = make_pso("mc_tts_rope_inplace");
    impl_->pso_swiglu   = make_pso("mc_swiglu_mul");
    impl_->dummy_buf    = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    return impl_->pso_gemm && impl_->pso_ln && impl_->pso_mha &&
           impl_->pso_tts_rms && impl_->pso_tts_rope && impl_->pso_swiglu;
}

bool OmniModules::encode_image(const uint8_t* data, size_t len,
                               std::vector<float>& out_emb, int& out_tokens,
                               double* out_ms) {
    if (!impl_->W || !impl_->W->cfg.has_vision) return false;
    double t0 = now_ms();

    const auto& cfg = impl_->W->cfg;
    const auto& vw = impl_->W->vision;
    const int S = cfg.vis_image_size; // 448
    const int P = cfg.vis_patch;      // 14
    const int G = S / P;              // 32
    const int N = G * G;              // 1024 patches
    const int H = cfg.vis_hidden;     // 1152
    const int FF = cfg.vis_inter;     // 4304
    const int n_heads = cfg.vis_heads;// 16
    const int hd = H / n_heads;       // 72

    std::vector<float> rgb;
    if (!decode_image_rgb_448(data, len, S, rgb)) return false;

    // Extract patches [N, 3 * P * P] (PyTorch CHW patch order: [c, py, px])
    const int patch_dim = 3 * P * P; // 588
    id<MTLBuffer> buf_patch = [impl_->dev newBufferWithLength:(size_t)N * patch_dim * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
    float* pp = (float*)buf_patch.contents;
    bool pw_nhwc = (vw.patch_w.dim3 == 3); // MLX Conv2d [Cout, Kh, Kw, Cin] vs PyTorch [Cout, Cin, Kh, Kw]
    for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
            float* dst = pp + (size_t)(gy * G + gx) * patch_dim;
            for (int py = 0; py < P; ++py) {
                for (int px = 0; px < P; ++px) {
                    int y = gy * P + py, x = gx * P + px;
                    for (int c = 0; c < 3; ++c) {
                        int idx = pw_nhwc ? ((py * P + px) * 3 + c) : ((c * P + py) * P + px);
                        dst[idx] = rgb[(y * S + x) * 3 + c];
                    }
                }
            }
        }
    }

    // Allocate GPU scratch
    id<MTLBuffer> buf_h   = [impl_->dev newBufferWithLength:(size_t)N * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_n   = [impl_->dev newBufferWithLength:(size_t)N * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_q   = [impl_->dev newBufferWithLength:(size_t)N * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_k   = [impl_->dev newBufferWithLength:(size_t)N * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_v   = [impl_->dev newBufferWithLength:(size_t)N * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_att = [impl_->dev newBufferWithLength:(size_t)N * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_mlp = [impl_->dev newBufferWithLength:(size_t)N * FF * sizeof(float) options:MTLResourceStorageModeShared];

    auto run_siglip_layers = [&](int l_start, int l_end, int n_tok) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int l = l_start; l < l_end; ++l) {
                const auto& ly = vw.layers[l];
                if (!ly.q_w.valid()) continue;
                impl_->dispatch_ln(enc, buf_h, ly.ln1_w, ly.ln1_b, buf_n, n_tok, H, cfg.vis_eps);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.q_w, ly.q_b, buf_q, 0, n_tok, H, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.k_w, ly.k_b, buf_k, 0, n_tok, H, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.v_w, ly.v_b, buf_v, 0, n_tok, H, H, 0, 0);
                impl_->dispatch_mha(enc, buf_q, buf_k, buf_v, buf_att, n_tok, n_tok, n_heads, hd, false, 0);
                impl_->dispatch_gemm(enc, buf_att, 0, ly.o_w, ly.o_b, buf_h, 0, n_tok, H, H, 0, 1);

                impl_->dispatch_ln(enc, buf_h, ly.ln2_w, ly.ln2_b, buf_n, n_tok, H, cfg.vis_eps);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.fc1_w, ly.fc1_b, buf_mlp, 0, n_tok, FF, H, 1, 0); // gelu_tanh
                impl_->dispatch_gemm(enc, buf_mlp, 0, ly.fc2_w, ly.fc2_b, buf_h, 0, n_tok, H, FF, 0, 1);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    };

    auto concat_2x2 = [&](const float* src, int grid_sz, float* dst) {
        int g2 = grid_sz / 2;
        for (int by = 0; by < g2; ++by) {
            for (int bx = 0; bx < g2; ++bx) {
                float* out_p = dst + (size_t)(by * g2 + bx) * (4 * H);
                int idx = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const float* in_p = src + (size_t)((by * 2 + dy) * grid_sz + (bx * 2 + dx)) * H;
                        memcpy(out_p + idx * H, in_p, (size_t)H * sizeof(float));
                        idx++;
                    }
                }
            }
        }
    };

    // 1. Patch projection: [1024, 588] -> [1024, 1152]
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl_->dispatch_gemm(enc, buf_patch, 0, vw.patch_w, vw.patch_b, buf_h, 0, N, H, patch_dim, 0, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // 2. Add 2D-interpolated position_embedding (70x70 -> 32x32)
    if (vw.pos_emb.valid() && vw.pos_emb.host_ptr) {
        float* hp = (float*)buf_h.contents;
        int src_g = (int)std::round(std::sqrt((double)vw.pos_emb.dim0)); // 70
        for (int gy = 0; gy < G; ++gy) {
            float sy = (G > 1) ? (float)gy * (src_g - 1) / (float)(G - 1) : 0.0f;
            int y0 = std::clamp((int)floorf(sy), 0, src_g - 1);
            int y1 = std::min(y0 + 1, src_g - 1);
            float wy = sy - y0;
            for (int gx = 0; gx < G; ++gx) {
                float sx = (G > 1) ? (float)gx * (src_g - 1) / (float)(G - 1) : 0.0f;
                int x0 = std::clamp((int)floorf(sx), 0, src_g - 1);
                int x1 = std::min(x0 + 1, src_g - 1);
                float wx = sx - x0;
                float w00 = (1 - wy) * (1 - wx), w01 = (1 - wy) * wx;
                float w10 = wy * (1 - wx),       w11 = wy * wx;
                size_t i00 = (size_t)(y0 * src_g + x0) * H;
                size_t i01 = (size_t)(y0 * src_g + x1) * H;
                size_t i10 = (size_t)(y1 * src_g + x0) * H;
                size_t i11 = (size_t)(y1 * src_g + x1) * H;
                float* dst = hp + (size_t)(gy * G + gx) * H;
                for (int d = 0; d < H; ++d) {
                    dst[d] += w00 * read_raw_elem(vw.pos_emb, i00 + d)
                            + w01 * read_raw_elem(vw.pos_emb, i01 + d)
                            + w10 * read_raw_elem(vw.pos_emb, i10 + d)
                            + w11 * read_raw_elem(vw.pos_emb, i11 + d);
                }
            }
        }
    }

    // 3. SigLIP layers 0..vis_insert_layer-1 (0..5) on 32x32 = 1024 tokens
    int cur_g = G;
    int cur_n = N;
    int insert_l = (vw.vm_l1_w.valid() && cfg.vis_insert_layer > 0 && cfg.vis_insert_layer < cfg.vis_layers)
                       ? cfg.vis_insert_layer
                       : cfg.vis_layers;
    run_siglip_layers(0, insert_l, cur_n);

    // 4. vit_merger at layer 6: LN1 -> MHA + res -> 2x2 concat (1024->256, 4608) -> pre_norm -> L1(17216, gelu) -> L2(1152)
    if (insert_l < cfg.vis_layers && vw.vm_l1_w.valid() && vw.vm_l2_w.valid()) {
        if (vw.vm_q_w.valid()) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->dispatch_ln(enc, buf_h, vw.vm_ln1_w, vw.vm_ln1_b, buf_n, cur_n, H, cfg.vis_eps);
                impl_->dispatch_gemm(enc, buf_n, 0, vw.vm_q_w, vw.vm_q_b, buf_q, 0, cur_n, H, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, vw.vm_k_w, vw.vm_k_b, buf_k, 0, cur_n, H, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, vw.vm_v_w, vw.vm_v_b, buf_v, 0, cur_n, H, H, 0, 0);
                impl_->dispatch_mha(enc, buf_q, buf_k, buf_v, buf_att, cur_n, cur_n, n_heads, hd, false, 0);
                impl_->dispatch_gemm(enc, buf_att, 0, vw.vm_o_w, vw.vm_o_b, buf_h, 0, cur_n, H, H, 0, 1);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        int next_g = cur_g / 2;       // 16
        int next_n = next_g * next_g; // 256
        int vm_in = 4 * H;            // 4608
        int vm_mid = (int)vw.vm_l1_w.dim0; // 17216
        id<MTLBuffer> buf_vm_in  = [impl_->dev newBufferWithLength:(size_t)next_n * vm_in * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_vm_n   = [impl_->dev newBufferWithLength:(size_t)next_n * vm_in * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_vm_mid = [impl_->dev newBufferWithLength:(size_t)next_n * vm_mid * sizeof(float) options:MTLResourceStorageModeShared];
        concat_2x2((const float*)buf_h.contents, cur_g, (float*)buf_vm_in.contents);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            id<MTLBuffer> l1_src = buf_vm_in;
            if (vw.vm_pre_w.valid()) {
                impl_->dispatch_ln(enc, buf_vm_in, vw.vm_pre_w, vw.vm_pre_b, buf_vm_n, next_n, vm_in, cfg.vis_eps);
                l1_src = buf_vm_n;
            }
            impl_->dispatch_gemm(enc, l1_src, 0, vw.vm_l1_w, vw.vm_l1_b, buf_vm_mid, 0, next_n, vm_mid, vm_in, 1, 0);
            impl_->dispatch_gemm(enc, buf_vm_mid, 0, vw.vm_l2_w, vw.vm_l2_b, buf_h, 0, next_n, H, vm_mid, 0, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        cur_g = next_g;
        cur_n = next_n;

        // 5. SigLIP layers 6..26 on 16x16 = 256 tokens (4x faster!)
        run_siglip_layers(insert_l, cfg.vis_layers, cur_n);
    }

    // 6. post_layernorm
    if (vw.post_ln_w.valid()) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->dispatch_ln(enc, buf_h, vw.post_ln_w, vw.post_ln_b, buf_n, cur_n, H, cfg.vis_eps);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // 7. merger.mlp.0: 2x2 concat (256 -> 64 tokens, 4608) -> pre_norm -> linear_1(4608, gelu) -> linear_2(2048)
    const int G_out = cur_g / 2;       // 8
    const int N_out = G_out * G_out;   // 64
    const int llm_H = cfg.hidden_size; // 2048
    const int m_in_dim = 4 * H;        // 4608
    const int m_mid_dim = vw.m_l1_w.valid() ? (int)vw.m_l1_w.dim0 : 4608;

    const float* feat = (const float*)(vw.post_ln_w.valid() ? buf_n.contents : buf_h.contents);
    id<MTLBuffer> buf_pool = [impl_->dev newBufferWithLength:(size_t)N_out * m_in_dim * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_pn   = [impl_->dev newBufferWithLength:(size_t)N_out * m_in_dim * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_m1   = [impl_->dev newBufferWithLength:(size_t)N_out * m_mid_dim * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out  = [impl_->dev newBufferWithLength:(size_t)N_out * llm_H * sizeof(float) options:MTLResourceStorageModeShared];
    concat_2x2(feat, cur_g, (float*)buf_pool.contents);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (vw.m_l1_w.valid() && vw.m_l2_w.valid()) {
            id<MTLBuffer> m_src = buf_pool;
            if (vw.m_pre_w.valid()) {
                impl_->dispatch_ln(enc, buf_pool, vw.m_pre_w, vw.m_pre_b, buf_pn, N_out, m_in_dim, cfg.vis_eps);
                m_src = buf_pn;
            }
            impl_->dispatch_gemm(enc, m_src, 0, vw.m_l1_w, vw.m_l1_b, buf_m1, 0, N_out, m_mid_dim, m_in_dim, 2, 0);
            impl_->dispatch_gemm(enc, buf_m1, 0, vw.m_l2_w, vw.m_l2_b, buf_out, 0, N_out, llm_H, m_mid_dim, 0, 0);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    out_tokens = N_out;
    out_emb.resize((size_t)N_out * llm_H);
    memcpy(out_emb.data(), buf_out.contents, out_emb.size() * sizeof(float));
    if (out_ms) *out_ms = now_ms() - t0;
    return true;
}

bool OmniModules::encode_audio(const uint8_t* data, size_t len,
                               std::vector<float>& out_emb, int& out_tokens,
                               double* out_ms) {
    if (!impl_->W || !impl_->W->cfg.has_audio) return false;
    double t0 = now_ms();

    const auto& cfg = impl_->W->cfg;
    const auto& aw = impl_->W->audio;
    const int H = cfg.aud_hidden;     // 1024
    const int FF = cfg.aud_inter;     // 4096
    const int n_heads = cfg.aud_heads;// 16
    const int hd = H / n_heads;       // 64
    const int llm_H = cfg.hidden_size;// 2048

    std::vector<float> pcm16k;
    if (!decode_wav_to_16k(data, len, pcm16k)) return false;

    std::vector<float> mel;
    int T_mel = 0;
    compute_whisper_log_mel(pcm16k, mel, T_mel);

    // Conv1 (80->1024, k=3, s=1, pad=1) + GELU, Conv2 (1024->1024, k=3, s=2, pad=1) + GELU
    std::vector<float> w1, b1, w2, b2, c1, c2;
    extract_conv_w_oki(aw.conv1_w, H, cfg.aud_mel_bins, 3, w1);
    extract_vec(aw.conv1_b, H, b1);
    int T1 = 0;
    conv1d_cpu(mel, T_mel, cfg.aud_mel_bins, w1, b1, H, 3, 1, 1, 1, 1, c1, T1);
    for (float& v : c1) v = gelu_exact_cpu(v);

    extract_conv_w_oki(aw.conv2_w, H, H, 3, w2);
    extract_vec(aw.conv2_b, H, b2);
    int T2 = 0;
    conv1d_cpu(c1, T1, H, w2, b2, H, 3, 2, 1, 1, 1, c2, T2);
    for (float& v : c2) v = gelu_exact_cpu(v);
    T2 = std::min(T2, cfg.aud_max_pos);
    if (T2 <= 0) return false;

    // Add Whisper sinusoidal/learned embed_positions
    if (aw.embed_positions.valid() && aw.embed_positions.host_ptr) {
        for (int t = 0; t < T2; ++t) {
            for (int d = 0; d < H; ++d) {
                c2[t * H + d] += read_raw_elem(aw.embed_positions, (size_t)t * H + d);
            }
        }
    }

    // Upload to Metal and run 24 Whisper layers
    id<MTLBuffer> buf_h   = [impl_->dev newBufferWithBytes:c2.data() length:(size_t)T2 * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_n   = [impl_->dev newBufferWithLength:(size_t)T2 * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_q   = [impl_->dev newBufferWithLength:(size_t)T2 * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_k   = [impl_->dev newBufferWithLength:(size_t)T2 * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_v   = [impl_->dev newBufferWithLength:(size_t)T2 * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_att = [impl_->dev newBufferWithLength:(size_t)T2 * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_mlp = [impl_->dev newBufferWithLength:(size_t)T2 * FF * sizeof(float) options:MTLResourceStorageModeShared];
    RawTensor no_bias;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int l = 0; l < cfg.aud_layers; ++l) {
            const auto& ly = aw.layers[l];
            if (!ly.q_w.valid()) continue;
            impl_->dispatch_ln(enc, buf_h, ly.sa_ln_w, ly.sa_ln_b, buf_n, T2, H, 1e-5f);
            impl_->dispatch_gemm(enc, buf_n, 0, ly.q_w, ly.q_b, buf_q, 0, T2, H, H, 0, 0);
            impl_->dispatch_gemm(enc, buf_n, 0, ly.k_w, no_bias, buf_k, 0, T2, H, H, 0, 0);
            impl_->dispatch_gemm(enc, buf_n, 0, ly.v_w, ly.v_b, buf_v, 0, T2, H, H, 0, 0);
            impl_->dispatch_mha(enc, buf_q, buf_k, buf_v, buf_att, T2, T2, n_heads, hd, false, 0);
            impl_->dispatch_gemm(enc, buf_att, 0, ly.o_w, ly.o_b, buf_h, 0, T2, H, H, 0, 1);

            impl_->dispatch_ln(enc, buf_h, ly.fin_ln_w, ly.fin_ln_b, buf_n, T2, H, 1e-5f);
            impl_->dispatch_gemm(enc, buf_n, 0, ly.fc1_w, ly.fc1_b, buf_mlp, 0, T2, FF, H, 2, 0); // gelu_exact
            impl_->dispatch_gemm(enc, buf_mlp, 0, ly.fc2_w, ly.fc2_b, buf_h, 0, T2, H, FF, 0, 1);
        }
        if (aw.layer_norm_w.valid()) {
            impl_->dispatch_ln(enc, buf_h, aw.layer_norm_w, aw.layer_norm_b, buf_n, T2, H, 1e-5f);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // 5x average pool -> audio_projection_layer -> [N_aud, 2048]
    const int step = std::max(1, cfg.aud_pool_step);
    const int N_aud = (T2 + step - 1) / step;
    const float* feat = (const float*)(aw.layer_norm_w.valid() ? buf_n.contents : buf_h.contents);

    id<MTLBuffer> buf_pool = [impl_->dev newBufferWithLength:(size_t)N_aud * H * sizeof(float) options:MTLResourceStorageModeShared];
    float* pl = (float*)buf_pool.contents;
    for (int i = 0; i < N_aud; ++i) {
        int s0 = i * step;
        int s1 = std::min(T2, s0 + step);
        float inv = 1.0f / std::max(1, s1 - s0);
        float* dst = pl + (size_t)i * H;
        memset(dst, 0, (size_t)H * sizeof(float));
        for (int s = s0; s < s1; ++s) {
            const float* src = feat + (size_t)s * H;
            for (int d = 0; d < H; ++d) dst[d] += inv * src[d];
        }
    }

    int p1_out = aw.proj_l1_w.valid() ? (int)aw.proj_l1_w.dim0 : llm_H;
    id<MTLBuffer> buf_p1  = [impl_->dev newBufferWithLength:(size_t)N_aud * p1_out * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out = [impl_->dev newBufferWithLength:(size_t)N_aud * llm_H * sizeof(float) options:MTLResourceStorageModeShared];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (aw.proj_l1_w.valid() && aw.proj_l2_w.valid()) {
            impl_->dispatch_gemm(enc, buf_pool, 0, aw.proj_l1_w, aw.proj_l1_b, buf_p1, 0, N_aud, p1_out, H, 2, 0);
            impl_->dispatch_gemm(enc, buf_p1, 0, aw.proj_l2_w, aw.proj_l2_b, buf_out, 0, N_aud, llm_H, p1_out, 0, 0);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    out_tokens = N_aud;
    out_emb.resize((size_t)N_aud * llm_H);
    memcpy(out_emb.data(), buf_out.contents, out_emb.size() * sizeof(float));
    if (out_ms) *out_ms = now_ms() - t0;
    return true;
}

bool OmniModules::generate_speech_tokens(const std::vector<int32_t>& text_tokens,
                                         int max_speech_tokens,
                                         float temperature,
                                         std::vector<int32_t>& out_tokens,
                                         double* out_ms) {
    if (!impl_->W || !impl_->W->cfg.has_tts || text_tokens.empty()) return false;
    double t0 = now_ms();

    const auto& cfg = impl_->W->cfg;
    const auto& tw = impl_->W->tts;
    const int H = cfg.tts_hidden;       // 768
    const int FF = cfg.tts_inter;       // 3072
    const int nL = cfg.tts_layers;      // 20
    const int nH = cfg.tts_heads;       // 12
    const int hd = cfg.tts_head_dim;    // 64
    const int V = cfg.tts_audio_vocab;  // 6562
    const int eos_code = V - 1;         // 6561

    int max_seq = (int)text_tokens.size() + max_speech_tokens + 4;
    std::vector<id<MTLBuffer>> k_cache(nL), v_cache(nL);
    for (int l = 0; l < nL; ++l) {
        k_cache[l] = [impl_->dev newBufferWithLength:(size_t)max_seq * H * sizeof(float) options:MTLResourceStorageModeShared];
        v_cache[l] = [impl_->dev newBufferWithLength:(size_t)max_seq * H * sizeof(float) options:MTLResourceStorageModeShared];
    }

    int init_M = (int)text_tokens.size();
    id<MTLBuffer> buf_x    = [impl_->dev newBufferWithLength:(size_t)init_M * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_n    = [impl_->dev newBufferWithLength:(size_t)init_M * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_q    = [impl_->dev newBufferWithLength:(size_t)init_M * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_k    = [impl_->dev newBufferWithLength:(size_t)init_M * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_v    = [impl_->dev newBufferWithLength:(size_t)init_M * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_att  = [impl_->dev newBufferWithLength:(size_t)init_M * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_g    = [impl_->dev newBufferWithLength:(size_t)init_M * FF * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_u    = [impl_->dev newBufferWithLength:(size_t)init_M * FF * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_log  = [impl_->dev newBufferWithLength:(size_t)V * sizeof(float) options:MTLResourceStorageModeShared];

    // Embed text tokens via emb_text
    float* xp = (float*)buf_x.contents;
    int max_tv = std::max(1, (int)tw.emb_text.dim0);
    for (int m = 0; m < init_M; ++m) {
        int tid = std::clamp(text_tokens[m], 0, max_tv - 1);
        for (int d = 0; d < H; ++d) {
            xp[m * H + d] = read_raw_elem(tw.emb_text, (size_t)tid * H + d);
        }
    }

    RawTensor no_bias;
    auto run_steps = [&](int M, int start_pos) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t uH = H, uNH = nH, uHD = hd, uSP = start_pos;
            float eps = cfg.tts_eps, theta = cfg.tts_rope_theta;

            for (int l = 0; l < nL; ++l) {
                const auto& ly = tw.layers[l];
                if (!ly.q_w.valid()) continue;
                uint32_t f32_in = ly.in_ln_w.is_f32 ? 1u : 0u;
                [enc setComputePipelineState:impl_->pso_tts_rms];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:ly.in_ln_w.buf offset:ly.in_ln_w.off atIndex:1];
                [enc setBuffer:buf_n offset:0 atIndex:2];
                [enc setBytes:&uH length:sizeof(uH) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc setBytes:&f32_in length:sizeof(f32_in) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->dispatch_gemm(enc, buf_n, 0, ly.q_w, no_bias, buf_q, 0, M, H, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.k_w, no_bias, buf_k, 0, M, H, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.v_w, no_bias, buf_v, 0, M, H, H, 0, 0);

                [enc setComputePipelineState:impl_->pso_tts_rope];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:buf_k offset:0 atIndex:1];
                [enc setBytes:&uSP length:sizeof(uSP) atIndex:2];
                [enc setBytes:&uNH length:sizeof(uNH) atIndex:3];
                [enc setBytes:&uHD length:sizeof(uHD) atIndex:4];
                [enc setBytes:&theta length:sizeof(theta) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(hd / 2, nH, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];

                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                uint64_t dst_off = (uint64_t)start_pos * H * sizeof(float);
                uint64_t cp_bytes = (uint64_t)M * H * sizeof(float);
                [blit copyFromBuffer:buf_k sourceOffset:0 toBuffer:k_cache[l] destinationOffset:dst_off size:cp_bytes];
                [blit copyFromBuffer:buf_v sourceOffset:0 toBuffer:v_cache[l] destinationOffset:dst_off size:cp_bytes];
                [blit endEncoding];

                enc = [cb computeCommandEncoder];
                impl_->dispatch_mha(enc, buf_q, k_cache[l], v_cache[l], buf_att, M, start_pos + M, nH, hd, true, start_pos);
                impl_->dispatch_gemm(enc, buf_att, 0, ly.o_w, no_bias, buf_x, 0, M, H, H, 0, 1);

                uint32_t f32_post = ly.post_ln_w.is_f32 ? 1u : 0u;
                [enc setComputePipelineState:impl_->pso_tts_rms];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:ly.post_ln_w.buf offset:ly.post_ln_w.off atIndex:1];
                [enc setBuffer:buf_n offset:0 atIndex:2];
                [enc setBytes:&uH length:sizeof(uH) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc setBytes:&f32_post length:sizeof(f32_post) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->dispatch_gemm(enc, buf_n, 0, ly.gate_w, no_bias, buf_g, 0, M, FF, H, 0, 0);
                impl_->dispatch_gemm(enc, buf_n, 0, ly.up_w, no_bias, buf_u, 0, M, FF, H, 0, 0);

                uint32_t n_el = M * FF;
                [enc setComputePipelineState:impl_->pso_swiglu];
                [enc setBuffer:buf_g offset:0 atIndex:0];
                [enc setBuffer:buf_u offset:0 atIndex:1];
                [enc setBuffer:buf_g offset:0 atIndex:2];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->dispatch_gemm(enc, buf_g, 0, ly.down_w, no_bias, buf_x, 0, M, H, FF, 0, 1);
            }

            // Final norm on last token + head_code projection -> logits[V]
            uint32_t f32_fin = tw.final_norm.is_f32 ? 1u : 0u;
            [enc setComputePipelineState:impl_->pso_tts_rms];
            [enc setBuffer:buf_x offset:(uint64_t)(M - 1) * H * sizeof(float) atIndex:0];
            [enc setBuffer:tw.final_norm.buf offset:tw.final_norm.off atIndex:1];
            [enc setBuffer:buf_n offset:0 atIndex:2];
            [enc setBytes:&uH length:sizeof(uH) atIndex:3];
            [enc setBytes:&eps length:sizeof(eps) atIndex:4];
            [enc setBytes:&f32_fin length:sizeof(f32_fin) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->dispatch_gemm(enc, buf_n, 0, tw.head_code, no_bias, buf_log, 0, 1, V, H, 0, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    };

    std::mt19937 rng(42);
    auto sample_code = [&]() -> int32_t {
        const float* lg = (const float*)buf_log.contents;
        if (temperature <= 0.0f) {
            int best = 0;
            for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
            return best;
        }
        float mx = lg[0];
        for (int i = 1; i < V; ++i) if (lg[i] > mx) mx = lg[i];
        std::vector<float> probs(V);
        float sum = 0.0f;
        for (int i = 0; i < V; ++i) {
            probs[i] = expf((lg[i] - mx) / temperature);
            sum += probs[i];
        }
        std::uniform_real_distribution<float> dist(0.0f, sum);
        float r = dist(rng), acc = 0.0f;
        for (int i = 0; i < V; ++i) {
            acc += probs[i];
            if (acc >= r) return i;
        }
        return V - 1;
    };

    // Prefill text
    run_steps(init_M, 0);
    int cur_pos = init_M;
    out_tokens.clear();

    for (int step = 0; step < max_speech_tokens; ++step) {
        int32_t code = sample_code();
        if (code == eos_code) break;
        out_tokens.push_back(code);

        // Embed code via emb_code -> buf_x[0..H-1]
        for (int d = 0; d < H; ++d) {
            xp[d] = read_raw_elem(tw.emb_code, (size_t)code * H + d);
        }
        run_steps(1, cur_pos);
        cur_pos++;
    }

    if (out_ms) *out_ms = now_ms() - t0;
    return true;
}

bool OmniModules::vocode_mel_to_pcm(const std::vector<float>& mel_frames, int n_frames,
                                    std::vector<float>& out_pcm,
                                    double* out_ms) {
    if (!impl_->W || !impl_->W->has_hift || n_frames <= 0) return false;
    double t0 = now_ms();

    constexpr int HOP = 480;
    constexpr int HARMONICS = 9;
    constexpr int SR = 24000;
    constexpr int N_FFT = 16;
    constexpr int STFT_HOP = 4;
    constexpr int N_FREQ = N_FFT / 2 + 1; // 9

    // 1. PitchPredictor (f0_predictor.condnet.{0,2,4,6,8} + classifier)
    std::vector<float> f0_h = mel_frames;
    int T_f0 = n_frames;
    for (int i = 0; i <= 8; i += 2) {
        std::vector<float> w, b, nxt;
        int cin = (i == 0) ? 80 : 512;
        int k = (i == 0) ? 4 : 3;
        int pad_l = (i == 0) ? 0 : 2;
        int pad_r = (i == 0) ? 3 : 0;
        if (!impl_->load_hift_conv("f0_predictor.condnet." + std::to_string(i), 512, cin, k, w, b)) {
            return false;
        }
        int T_next = 0;
        conv1d_cpu(f0_h, T_f0, cin, w, b, 512, k, 1, 1, pad_l, pad_r, nxt, T_next);
        for (float& v : nxt) v = (v > 0.0f) ? v : (expf(v) - 1.0f); // ELU
        f0_h = std::move(nxt);
        T_f0 = T_next;
    }

    std::vector<float> f0(T_f0, 0.0f);
    auto it_cw = impl_->W->hift_map.find("f0_predictor.classifier.weight");
    auto it_cb = impl_->W->hift_map.find("f0_predictor.classifier.bias");
    if (it_cw != impl_->W->hift_map.end()) {
        std::vector<float> cw;
        extract_vec(it_cw->second, 512, cw);
        float cb = (it_cb != impl_->W->hift_map.end()) ? read_raw_elem(it_cb->second, 0) : 0.0f;
        for (int t = 0; t < T_f0; ++t) {
            float dot = 0.0f;
            vDSP_dotpr(f0_h.data() + (size_t)t * 512, 1, cw.data(), 1, &dot, 512);
            f0[t] = fabsf(dot + cb);
        }
    }

    // 2. Source signal (9 harmonics + noise via m_source.l_linear)
    int n_samples = n_frames * HOP;
    std::vector<float> source(n_samples, 0.0f);
    std::vector<float> ms_w(HARMONICS, 1.0f / HARMONICS);
    float ms_b = 0.0f;
    auto it_sw = impl_->W->hift_map.find("m_source.l_linear.weight");
    auto it_sb = impl_->W->hift_map.find("m_source.l_linear.bias");
    if (it_sw != impl_->W->hift_map.end()) extract_vec(it_sw->second, HARMONICS, ms_w);
    if (it_sb != impl_->W->hift_map.end()) ms_b = read_raw_elem(it_sb->second, 0);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    float phase[HARMONICS] = {};
    for (int t = 0; t < n_frames; ++t) {
        float f0_t = (t < T_f0) ? f0[t] : 0.0f;
        float voiced = (f0_t > 10.0f) ? 1.0f : 0.0f;
        float hiss_amp = voiced * 0.003f + (1.0f - voiced) * (0.1f / 3.0f);
        float tone[HARMONICS];
        for (int h = 0; h < HARMONICS; ++h) {
            float step = f0_t * (h + 1) / (float)SR;
            step -= floorf(step);
            phase[h] = fmodf(phase[h] + step * HOP, 1.0f);
            tone[h] = 0.1f * sinf(2.0f * (float)M_PI * phase[h]) * voiced;
        }
        for (int s = 0; s < HOP; ++s) {
            float acc = ms_b;
            for (int h = 0; h < HARMONICS; ++h) {
                acc += (tone[h] + udist(rng) * hiss_amp) * ms_w[h];
            }
            source[t * HOP + s] = tanhf(acc);
        }
    }

    // 3. STFT of source (n_fft=16, hop=4, periodic Hann window) -> [T_stft, 18]
    float hann[N_FFT];
    for (int i = 0; i < N_FFT; ++i) hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / N_FFT));
    int T_stft = n_samples / STFT_HOP + 1;
    std::vector<float> spec((size_t)T_stft * (2 * N_FREQ), 0.0f);
    for (int t = 0; t < T_stft; ++t) {
        int center = t * STFT_HOP;
        float frame[N_FFT];
        for (int i = 0; i < N_FFT; ++i) {
            int idx = center - N_FFT / 2 + i;
            if (idx < 0) idx = -idx;
            if (idx >= n_samples) idx = 2 * n_samples - 2 - idx;
            idx = std::clamp(idx, 0, n_samples - 1);
            frame[i] = source[idx] * hann[i];
        }
        for (int k = 0; k < N_FREQ; ++k) {
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < N_FFT; ++i) {
                float ang = 2.0f * (float)M_PI * k * i / N_FFT;
                re += frame[i] * cosf(ang);
                im -= frame[i] * sinf(ang);
            }
            spec[t * 18 + k] = re;
            spec[t * 18 + N_FREQ + k] = im;
        }
    }

    // 4. CausalHiFT Decoder: conv_pre -> 3 upsample stages -> conv_post
    std::vector<float> w, b, x;
    int T = 0;
    if (!impl_->load_hift_conv("conv_pre", 512, 80, 5, w, b)) return false;
    conv1d_cpu(mel_frames, n_frames, 80, w, b, 512, 5, 1, 1, 0, 4, x, T);

    const int rates[3] = {8, 5, 3};
    const int kernels[3] = {16, 11, 7};
    const int ch[4] = {512, 256, 128, 64};
    const int s_strides[3] = {15, 3, 1};
    const int s_kernels[3] = {7, 7, 11};
    const int r_kernels[3] = {3, 7, 11};

    for (int i = 0; i < 3; ++i) {
        // LeakyReLU(0.1) + nearest repeat upsampling
        int T_up = T * rates[i];
        std::vector<float> up_in((size_t)T_up * ch[i]);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < rates[i]; ++r) {
                float* dst = up_in.data() + (size_t)(t * rates[i] + r) * ch[i];
                const float* src = x.data() + (size_t)t * ch[i];
                for (int c = 0; c < ch[i]; ++c) dst[c] = (src[c] > 0.0f) ? src[c] : 0.1f * src[c];
            }
        }
        if (!impl_->load_hift_conv("ups." + std::to_string(i), ch[i + 1], ch[i], kernels[i], w, b)) return false;
        conv1d_cpu(up_in, T_up, ch[i], w, b, ch[i + 1], kernels[i], 1, 1, kernels[i] - 1, 0, x, T);
        if (i == 2 && T > 1) {
            // CausalHiFT stage 2 prepends x[:, 1:2] to align with STFT length
            std::vector<float> x_pad((size_t)(T + 1) * ch[i + 1]);
            memcpy(x_pad.data(), x.data() + ch[i + 1], (size_t)ch[i + 1] * sizeof(float));
            memcpy(x_pad.data() + ch[i + 1], x.data(), (size_t)T * ch[i + 1] * sizeof(float));
            x = std::move(x_pad);
            T += 1;
        }

        // Source path
        int s_k = (s_strides[i] > 1) ? (2 * s_strides[i]) : 1;
        std::vector<float> sd_w, sd_b, sx;
        int Ts = 0;
        if (impl_->load_hift_conv("source_downs." + std::to_string(i), ch[i + 1], 18, s_k, sd_w, sd_b)) {
            conv1d_cpu(spec, T_stft, 18, sd_w, sd_b, ch[i + 1], s_k, s_strides[i], 1, s_strides[i] - 1, 0, sx, Ts);
            impl_->run_hift_resblock("source_resblocks." + std::to_string(i), ch[i + 1], s_kernels[i], sx, Ts);
            int T_min = std::min(T, Ts);
            for (int t = 0; t < T_min; ++t) {
                vDSP_vadd(x.data() + (size_t)t * ch[i + 1], 1,
                          sx.data() + (size_t)t * ch[i + 1], 1,
                          x.data() + (size_t)t * ch[i + 1], 1, ch[i + 1]);
            }
        }

        // 3 parallel ResBlocks averaged
        std::vector<float> acc(x.size(), 0.0f);
        for (int b_idx = 0; b_idx < 3; ++b_idx) {
            std::vector<float> bx = x;
            impl_->run_hift_resblock("resblocks." + std::to_string(3 * i + b_idx), ch[i + 1], r_kernels[b_idx], bx, T);
            vDSP_vadd(acc.data(), 1, bx.data(), 1, acc.data(), 1, acc.size());
        }
        float inv3 = 1.0f / 3.0f;
        vDSP_vsmul(acc.data(), 1, &inv3, x.data(), 1, x.size());
    }

    for (float& v : x) v = (v > 0.0f) ? v : 0.01f * v;
    std::vector<float> post;
    int T_post = 0;
    if (!impl_->load_hift_conv("conv_post", 18, 64, 7, w, b)) return false;
    conv1d_cpu(x, T, 64, w, b, 18, 7, 1, 1, 6, 0, post, T_post);

    // 5. Overlap-add ISTFT (n_fft=16, hop=4)
    int out_len = (T_post - 1) * STFT_HOP + N_FFT;
    std::vector<float> wave(out_len, 0.0f), norm_w(out_len, 0.0f);
    for (int t = 0; t < T_post; ++t) {
        float mag[N_FREQ], ph[N_FREQ];
        for (int k = 0; k < N_FREQ; ++k) {
            mag[k] = std::min(expf(post[t * 18 + k]), 1e2f);
            ph[k] = sinf(post[t * 18 + N_FREQ + k]);
        }
        int base = t * STFT_HOP;
        for (int i = 0; i < N_FFT; ++i) {
            float val = mag[0] * cosf(ph[0]);
            for (int k = 1; k < N_FREQ - 1; ++k) {
                float ang = 2.0f * (float)M_PI * k * i / N_FFT + ph[k];
                val += 2.0f * mag[k] * cosf(ang);
            }
            val += mag[N_FREQ - 1] * cosf((float)M_PI * i + ph[N_FREQ - 1]);
            val /= N_FFT;
            wave[base + i] += val * hann[i];
            norm_w[base + i] += hann[i] * hann[i];
        }
    }

    int trim = N_FFT / 2;
    int final_n = std::max(0, out_len - 2 * trim);
    out_pcm.resize(final_n);
    for (int i = 0; i < final_n; ++i) {
        float d = norm_w[trim + i];
        float v = (d > 1e-8f) ? (wave[trim + i] / d) : 0.0f;
        out_pcm[i] = std::clamp(v, -0.99f, 0.99f);
    }

    if (out_ms) *out_ms = now_ms() - t0;
    return true;
}

bool OmniModules::synthesize_speech(const std::vector<int32_t>& text_tokens,
                                    int max_speech_tokens,
                                    float temperature,
                                    TTSResult& out) {
    if (!generate_speech_tokens(text_tokens, max_speech_tokens, temperature, out.speech_tokens, &out.tts_ms)) {
        return false;
    }
    if (out.speech_tokens.empty()) return true;

    // If CausalHiFT is available, synthesize mel frames (2 frames per speech token) and vocode.
    // Note: Full Step-Audio-2 flow model is external (mlx-audio); when not loaded, we provide a
    // clean deterministic spectral projection from TTS emb_code -> 80-bin mel so CausalHiFT runs end-to-end.
    if (impl_->W->has_hift) {
        int n_frames = (int)out.speech_tokens.size() * 2;
        std::vector<float> mel((size_t)n_frames * 80, -4.0f);
        const auto& emb = impl_->W->tts.emb_code;
        int H = impl_->W->cfg.tts_hidden;
        if (emb.valid() && emb.host_ptr) {
            for (size_t i = 0; i < out.speech_tokens.size(); ++i) {
                int c = std::clamp(out.speech_tokens[i], 0, (int)emb.dim0 - 1);
                for (int b = 0; b < 80; ++b) {
                    float v = read_raw_elem(emb, (size_t)c * H + b) * 2.0f - 2.0f;
                    mel[(i * 2 + 0) * 80 + b] = v;
                    mel[(i * 2 + 1) * 80 + b] = v;
                }
            }
        }
        vocode_mel_to_pcm(mel, n_frames, out.pcm_24k, &out.vocoder_ms);
        out.wav_bytes = encode_wav_16bit(out.pcm_24k, 24000);
    }
    return true;
}

std::vector<uint8_t> OmniModules::encode_wav_16bit(const std::vector<float>& pcm, int sample_rate) {
    uint32_t data_bytes = (uint32_t)(pcm.size() * 2);
    uint32_t riff_size = 36 + data_bytes;
    uint16_t audio_fmt = 1, num_ch = 1, bits = 16;
    uint32_t byte_rate = sample_rate * num_ch * (bits / 8);
    uint16_t block_align = num_ch * (bits / 8);
    uint32_t fmt_size = 16, sr = (uint32_t)sample_rate;

    std::vector<uint8_t> wav(44 + data_bytes);
    memcpy(wav.data() + 0, "RIFF", 4);
    memcpy(wav.data() + 4, &riff_size, 4);
    memcpy(wav.data() + 8, "WAVE", 4);
    memcpy(wav.data() + 12, "fmt ", 4);
    memcpy(wav.data() + 16, &fmt_size, 4);
    memcpy(wav.data() + 20, &audio_fmt, 2);
    memcpy(wav.data() + 22, &num_ch, 2);
    memcpy(wav.data() + 24, &sr, 4);
    memcpy(wav.data() + 28, &byte_rate, 4);
    memcpy(wav.data() + 32, &block_align, 2);
    memcpy(wav.data() + 34, &bits, 2);
    memcpy(wav.data() + 36, "data", 4);
    memcpy(wav.data() + 40, &data_bytes, 4);

    int16_t* dst = (int16_t*)(wav.data() + 44);
    for (size_t i = 0; i < pcm.size(); ++i) {
        float v = std::clamp(pcm[i], -1.0f, 1.0f);
        dst[i] = (int16_t)lrintf(v * 32767.0f);
    }
    return wav;
}

} // namespace baremetal::minicpmo
