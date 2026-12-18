#pragma once
// ACE-Music-V1-Flash Pure C++ DSP, Accelerate vDSP iSTFT, BS.1770 Mastering,
// Threefry2x32-20 Seeded Noise, AB3/Euler/APG Flow Solver, & Streaming Timeline.

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace baremetal::acemusic {

static constexpr int ACE_FRAME_RATE        = 25;
static constexpr int ACE_SAMPLE_RATE       = 48000;
static constexpr int ACE_SAMPLES_PER_FRAME = ACE_SAMPLE_RATE / ACE_FRAME_RATE; // 1920
static constexpr int ACE_CODEC_TAIL        = 480;
static constexpr int ACE_CTX_FRAMES        = 256;
static constexpr int ACE_HOP_FRAMES        = 512;
static constexpr int ACE_WINDOW_FRAMES     = ACE_CTX_FRAMES + ACE_HOP_FRAMES;  // 768
static constexpr int ACE_LATENT_CH         = 128;

// ============================================================================
// 1. Exact PyTorch float32 erfinv + MLX Threefry2x32-20 Seeded Gaussian Noise
// ============================================================================
inline float ace_erfinv(float y) {
    static const float a[4] = { 0.886226899f, -1.645349621f,  0.914624893f, -0.140543331f };
    static const float b[4] = {-2.118377725f,  1.442710462f, -0.329097515f,  0.012229801f };
    static const float c[4] = {-1.970840454f, -1.624906493f,  3.429567803f,  1.641345311f };
    static const float d[2] = { 3.543889200f,  1.637067800f };
    const float size = std::fabs(y);
    float x, z, num, dem;
    if (size <= 0.7f) {
        z   = y * y;
        num = (((a[3] * z + a[2]) * z + a[1]) * z + a[0]);
        dem = ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0f);
        x   = y * num / dem;
    } else {
        z   = std::sqrt(-std::log((1.0f - size) / 2.0f));
        num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
        dem = (d[1] * z + d[0]) * z + 1.0f;
        x   = std::copysign(num, y) / dem;
    }
    const float slope = 2.0f / (float)std::sqrt(std::acos(-1.0));
    x = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    x = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    return x;
}

// MLX float32 normal noise matching mx.random.normal((rows, cols), key=mx.random.key(seed))
// Threefry2x32-20 on split counter -> uniform -> erfinv * sqrt(2).
inline std::vector<float> mlx_seeded_normal(size_t count, uint64_t seed) {
    const uint32_t half   = (uint32_t)(count / 2);
    const uint32_t key_hi = (uint32_t)(seed >> 32);
    const uint32_t key_lo = (uint32_t)(seed & 0xFFFFFFFFULL);
    const uint32_t keys[3] = { key_hi, key_lo, key_hi ^ key_lo ^ 0x1bd11bdaU };
    static const int rot[2][4] = { {13, 15, 26, 6}, {17, 29, 16, 24} };
    const float upper    = std::nextafter(1.0f, 0.0f);
    const float root_two = (float)std::sqrt(2.0);
    std::vector<float> out(count, 0.0f);
    for (uint32_t i = 0; i < half; ++i) {
        uint32_t pair[2] = { i + key_hi, half + i + key_lo };
        for (int block = 0; block < 5; ++block) {
            for (int r : rot[block & 1]) {
                pair[0] += pair[1];
                pair[1] = pair[0] ^ ((pair[1] << r) | (pair[1] >> (32 - r)));
            }
            pair[0] += keys[(block + 1) % 3];
            pair[1] += keys[(block + 2) % 3] + (uint32_t)block + 1;
        }
        for (int side = 0; side < 2; ++side) {
            float u = (float)pair[side] * 0x1p-32f;
            u = std::fmin(u, upper);
            u = u * 2.0f - upper;
            out[(size_t)side * half + i] = ace_erfinv(u) * root_two;
        }
    }
    return out;
}

// Note: mlx.random.key(42) stores key = [0, 42] (hi=0, lo=42), matching seed = 42ULL!
inline std::vector<float> dit_seeded_noise(int frames, uint64_t seed) {
    return mlx_seeded_normal((size_t)frames * ACE_LATENT_CH, seed);
}

// ============================================================================
// 2. Variable-Step AB3 / Euler / Midpoint ODE Flow Solver + APG Guidance
// ============================================================================
inline int ace_default_steps(const std::string& sampler) {
    if (sampler == "ab3")     return 15;
    if (sampler == "euler50") return 50;
    return 16;
}

inline std::vector<double> flow_times(int steps, float shift) {
    std::vector<double> times((size_t)steps + 1);
    const float step = -1.0f / (float)steps;
    for (int i = 0; i <= steps; ++i) {
        const float u = (i < (steps + 1) / 2)
                        ? (1.0f + step * (float)i)
                        : (0.0f - step * (float)(steps - i));
        times[(size_t)i] = (double)(shift * u / (1.0f + (shift - 1.0f) * u));
    }
    return times;
}

inline std::vector<double> flow_ab_weights(const std::vector<double>& nodes, double start, double end) {
    const double mid = (start + end) * 0.5;
    const double half = (start - end) * 0.5;
    const double pts[2] = { mid - half / std::sqrt(3.0), mid + half / std::sqrt(3.0) };
    std::vector<double> weights(nodes.size(), 0.0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        double sum = 0.0;
        for (double x : pts) {
            double val = 1.0;
            for (size_t j = 0; j < nodes.size(); ++j) {
                if (j != i) val *= (x - nodes[j]) / (nodes[i] - nodes[j]);
            }
            sum += val;
        }
        weights[i] = sum * 0.5;
    }
    return weights;
}

// Adaptive Projected Guidance (APG) matching acemusic/backend/mlx/dit.py:_apg
inline void apg_combine(const std::vector<float>& cond,
                        const std::vector<float>& uncond,
                        std::vector<float>& prev_delta,
                        int valid_frames,
                        float momentum,
                        float eta,
                        float threshold,
                        float scale,
                        std::vector<float>& out)
{
    const size_t n = cond.size();
    const size_t valid_n = (size_t)valid_frames * ACE_LATENT_CH;
    if (prev_delta.size() != n) prev_delta.assign(n, 0.0f);
    out.resize(n);

    // Per-channel norm along time axis (axis=0 in [frames, 128])
    std::vector<float> delta(n, 0.0f);
    double d_sq[ACE_LATENT_CH] = {};
    double c_sq[ACE_LATENT_CH] = {};
    for (size_t i = 0; i < valid_n; ++i) {
        size_t ch = i & 127;
        float dv = (cond[i] - uncond[i]) + momentum * prev_delta[i];
        delta[i] = dv;
        d_sq[ch] += (double)dv * (double)dv;
        c_sq[ch] += (double)cond[i] * (double)cond[i];
    }
    prev_delta = delta;

    float d_fac[ACE_LATENT_CH], c_inv[ACE_LATENT_CH];
    for (int ch = 0; ch < ACE_LATENT_CH; ++ch) {
        float dn = std::sqrt((float)d_sq[ch]);
        d_fac[ch] = (threshold > 0.0f) ? std::fmin(1.0f, threshold / std::fmax(dn, 1e-12f)) : 1.0f;
        c_inv[ch] = 1.0f / std::fmax(std::sqrt((float)c_sq[ch]), 1e-12f);
    }

    double dot_cu[ACE_LATENT_CH] = {};
    for (size_t i = 0; i < valid_n; ++i) {
        size_t ch = i & 127;
        float val = delta[i] * d_fac[ch];
        float unit = cond[i] * c_inv[ch];
        dot_cu[ch] += (double)val * (double)unit;
    }

    const float s_m1 = scale - 1.0f;
    for (size_t i = 0; i < valid_n; ++i) {
        size_t ch = i & 127;
        float val = delta[i] * d_fac[ch];
        float unit = cond[i] * c_inv[ch];
        float par = (float)dot_cu[ch] * unit;
        float orth = val - par;
        out[i] = cond[i] + s_m1 * (orth + eta * par);
    }
    for (size_t i = valid_n; i < n; ++i) out[i] = 0.0f;
}

using FlowState   = std::vector<float>;
using FlowPredict = std::function<FlowState(const FlowState& x0, const FlowState& eps, double time, int step, bool is_mid)>;

inline FlowState flow_sample(const std::string& sampler,
                             const FlowPredict& predict,
                             const FlowState& noise,
                             int forwards,
                             float shift,
                             const std::atomic<bool>* cancel = nullptr)
{
    const bool is_ab3 = (sampler == "ab3");
    const bool is_mid = (sampler == "midpoint");
    const int intervals = is_mid ? (forwards / 2) : (is_ab3 ? (forwards - 1) : forwards);
    const std::vector<double> times = flow_times(std::max(1, intervals), shift);
    const size_t n = noise.size();

    FlowState x0(n, 0.0f), eps = noise, state(n), inc(n);
    std::vector<std::pair<double, FlowState>> history;

    for (size_t idx = 0; idx + 1 < times.size(); ++idx) {
        if (cancel && cancel->load()) return {};
        const double t    = times[idx];
        const double step = t - times[idx + 1];
        const float keep  = (float)(1.0 - t);
        const float mix   = (float)t;
        for (size_t i = 0; i < n; ++i) state[i] = keep * x0[i] + mix * eps[i];

        FlowState vel = predict(x0, eps, t, (int)idx, false);
        if (cancel && cancel->load()) return {};
        if (!is_ab3 && !is_mid) {
            inc = std::move(vel);
        } else if (is_mid || idx == 0) {
            FlowState a(n), b(n);
            for (size_t i = 0; i < n; ++i) {
                a[i] = state[i] - mix * vel[i];
                b[i] = state[i] + keep * vel[i];
            }
            inc = predict(a, b, t - step * 0.5, (int)idx, true);
            if (cancel && cancel->load()) return {};
            if (is_ab3) history.insert(history.begin(), {t, std::move(vel)});
        } else {
            history.insert(history.begin(), {t, std::move(vel)});
            if (history.size() > 3) history.pop_back();
            std::vector<double> nodes;
            nodes.reserve(history.size());
            for (const auto& e : history) nodes.push_back(e.first);
            const auto weights = flow_ab_weights(nodes, t, t - step);
            std::fill(inc.begin(), inc.end(), 0.0f);
            for (size_t j = 0; j < weights.size(); ++j) {
                const float w = (float)weights[j];
                const auto& hv = history[j].second;
                for (size_t i = 0; i < n; ++i) inc[i] += w * hv[i];
            }
        }
        for (size_t i = 0; i < n; ++i) {
            x0[i]  = state[i] - mix * inc[i];
            eps[i] = state[i] + keep * inc[i];
        }
    }
    return x0;
}

// ============================================================================
// 3. Streaming Timeline (Overlapping 768-Frame Windows + Crossfade)
// ============================================================================
struct StreamWindow {
    int  start   = 0;
    int  end     = 0;
    int  overlap = 0;
    int  redo    = 0;
    bool final   = false;
    int  locked() const { return overlap - redo; }
    int  stable_pcm_end() const {
        int sf = final ? end : std::max(0, end - ACE_CTX_FRAMES);
        return sf * ACE_SAMPLES_PER_FRAME;
    }
};

struct StreamTimeline {
    int  redo = 16;
    bool fixed_window = false;
    std::vector<float> latent;   // [frames * 128]
    int64_t committed = 0;       // committed stereo sample frames
    std::vector<float> pending;  // [pending_samples * 2] interleaved stereo

    int latent_frames() const { return (int)(latent.size() / ACE_LATENT_CH); }

    bool next_window(int available, bool closed, StreamWindow& out) const {
        int prev = latent_frames();
        if (available <= prev) return false;
        int overlap = std::min(prev, ACE_CTX_FRAMES);
        int target = fixed_window
            ? (prev - overlap + ACE_WINDOW_FRAMES)
            : (prev ? (prev + ACE_HOP_FRAMES) : ACE_CTX_FRAMES);
        if (!closed && available < target) return false;
        int end = std::min(available, target);
        int r = std::min(overlap, redo);
        out = StreamWindow{ prev - overlap, end, overlap, r, closed && (end == available) };
        return true;
    }

    std::vector<float> reference(const StreamWindow& w) const {
        std::vector<float> ref((size_t)w.overlap * ACE_LATENT_CH);
        if (w.overlap > 0) {
            std::memcpy(ref.data(),
                        latent.data() + (size_t)w.start * ACE_LATENT_CH,
                        (size_t)w.overlap * ACE_LATENT_CH * sizeof(float));
        }
        return ref;
    }

    // Blend overlapping PCM and emit newly stable interleaved stereo samples.
    // pcm has shape [pcm_frames, 2] covering [pcm_start .. expected) inside this window.
    std::vector<float> accept(const StreamWindow& w,
                              const std::vector<float>& win_latent,
                              const std::vector<float>& pcm,
                              int64_t pcm_start = 0)
    {
        int64_t pcm_frames = (int64_t)(pcm.size() / 2);
        int64_t offset = committed - (int64_t)w.start * ACE_SAMPLES_PER_FRAME - pcm_start;
        if (offset < 0) offset = 0;
        if (offset > pcm_frames) offset = pcm_frames;

        int64_t cont_frames = pcm_frames - offset;
        std::vector<float> cont((size_t)cont_frames * 2);
        if (cont_frames > 0) {
            std::memcpy(cont.data(), pcm.data() + (size_t)offset * 2, (size_t)cont_frames * 2 * sizeof(float));
        }

        int64_t pend_frames = (int64_t)(pending.size() / 2);
        int64_t fade = std::min(pend_frames, cont_frames);
        if (fade > 1) {
            const float inv = 1.0f / (float)(fade - 1);
            for (int64_t i = 0; i < fade; ++i) {
                float alpha = (float)i * inv;
                float om = 1.0f - alpha;
                cont[(size_t)i * 2 + 0] = om * pending[(size_t)i * 2 + 0] + alpha * cont[(size_t)i * 2 + 0];
                cont[(size_t)i * 2 + 1] = om * pending[(size_t)i * 2 + 1] + alpha * cont[(size_t)i * 2 + 1];
            }
        }

        int64_t stable_end = w.stable_pcm_end();
        int64_t emit_frames = std::min(cont_frames, std::max<int64_t>(0, stable_end - committed));
        committed += emit_frames;

        std::vector<float> emitted((size_t)emit_frames * 2);
        if (emit_frames > 0) {
            std::memcpy(emitted.data(), cont.data(), (size_t)emit_frames * 2 * sizeof(float));
        }

        int64_t rem = cont_frames - emit_frames;
        pending.resize((size_t)rem * 2);
        if (rem > 0) {
            std::memcpy(pending.data(), cont.data() + (size_t)emit_frames * 2, (size_t)rem * 2 * sizeof(float));
        }

        latent.resize((size_t)w.end * ACE_LATENT_CH);
        std::memcpy(latent.data() + (size_t)w.start * ACE_LATENT_CH,
                    win_latent.data(),
                    (size_t)(w.end - w.start) * ACE_LATENT_CH * sizeof(float));
        return emitted;
    }

    std::vector<float> finish() {
        std::vector<float> out = std::move(pending);
        committed += (int64_t)(out.size() / 2);
        pending.clear();
        return out;
    }
};

// ============================================================================
// 4. Accelerate vDSP 4096-pt Periodic Hann iSTFT (center=True, hop=480)
// ============================================================================
class FastISTFT {
    int fft_size_ = 4096;
    int hop_      = 480;
    int log2n_    = 12;
    FFTSetupD setup_ = nullptr;
    std::vector<double> window_;
    std::vector<double> win_sq_;

public:
    FastISTFT() = default;
    ~FastISTFT() { if (setup_) vDSP_destroy_fftsetupD(setup_); }
    FastISTFT(const FastISTFT&) = delete;
    FastISTFT& operator=(const FastISTFT&) = delete;

    void init(int fft_size = 4096, int hop = 480) {
        if (setup_) { vDSP_destroy_fftsetupD(setup_); setup_ = nullptr; }
        fft_size_ = fft_size;
        hop_      = hop;
        log2n_    = 0;
        while ((1 << log2n_) < fft_size_) ++log2n_;
        setup_ = vDSP_create_fftsetupD((vDSP_Length)log2n_, kFFTRadix2);
        window_.resize((size_t)fft_size_);
        win_sq_.resize((size_t)fft_size_);
        const double pi = std::acos(-1.0);
        for (int n = 0; n < fft_size_; ++n) {
            double w = 0.5 - 0.5 * std::cos(2.0 * pi * (double)n / (double)fft_size_);
            window_[(size_t)n] = w;
            win_sq_[(size_t)n] = w * w;
        }
    }

    // spectrum layout: [frames, bins, 2] OR [2, frames, bins]
    // Here we take real[t * bins + k] and imag[t * bins + k] (bins = fft_size / 2, Nyquist = 0).
    // Writes `samples` output floats to out[i * stride].
    void run(const float* real, const float* imag, int frames, int samples, float* out, int stride) const {
        const int n    = fft_size_;
        const int bins = n / 2;
        const size_t total = (size_t)n + (size_t)hop_ * (size_t)std::max(0, frames - 1);
        std::vector<double> sum(total, 0.0);
        std::vector<double> env(total, 0.0);

        std::vector<double> split_r((size_t)bins);
        std::vector<double> split_i((size_t)bins);
        std::vector<double> time_buf((size_t)n);
        DSPDoubleSplitComplex split{ split_r.data(), split_i.data() };

        // vDSP_fft_zripD satisfies Inverse(Forward(x)) = 2*N*x where Forward(x) = 2*X,
        // so Inverse(X) = N*x -> dividing by N gives exact mathematical (1/N)*IFFT(X)!
        const double inv_scale = 1.0 / (double)n;

        for (int t = 0; t < frames; ++t) {
            const float* re = real + (size_t)t * (size_t)bins;
            const float* im = imag + (size_t)t * (size_t)bins;
            // vDSP packed real-FFT layout:
            //   realp[0] = DC (X[0].re), imagp[0] = Nyquist (X[N/2].re = 0)
            //   realp[k] = X[k].re, imagp[k] = X[k].im  for 1 <= k < N/2
            split_r[0] = (double)re[0];
            split_i[0] = 0.0;
            for (int k = 1; k < bins; ++k) {
                split_r[(size_t)k] = (double)re[k];
                split_i[(size_t)k] = (double)im[k];
            }
            vDSP_fft_zripD(setup_, &split, 1, (vDSP_Length)log2n_, kFFTDirection_Inverse);
            // Unpack interleaved even/odd from split complex into time_buf[0..n-1]
            vDSP_ztocD(&split, 1, (DSPDoubleComplex*)time_buf.data(), 2, (vDSP_Length)bins);

            double* dst_s = sum.data() + (size_t)t * (size_t)hop_;
            double* dst_e = env.data() + (size_t)t * (size_t)hop_;
            for (int i = 0; i < n; ++i) {
                dst_s[i] += (time_buf[(size_t)i] * inv_scale) * window_[(size_t)i];
                dst_e[i] += win_sq_[(size_t)i];
            }
        }

        const double* centred = sum.data() + (n / 2);
        const double* weight  = env.data() + (n / 2);
        for (int i = 0; i < samples; ++i) {
            double w = weight[i];
            out[(size_t)i * (size_t)stride] = (w > 1e-12) ? (float)(centred[i] / w) : 0.0f;
        }
    }

    // Convenience wrapper for interleaved [frames, bins, 2] spectrum (real, imag)
    void run_interleaved(const float* spec_re_im, int frames, int samples, float* out, int stride) const {
        const int bins = fft_size_ / 2;
        const size_t total = (size_t)frames * (size_t)bins;
        std::vector<float> re(total), im(total);
        for (size_t i = 0; i < total; ++i) {
            re[i] = spec_re_im[i * 2 + 0];
            im[i] = spec_re_im[i * 2 + 1];
        }
        run(re.data(), im.data(), frames, samples, out, stride);
    }
};

// ============================================================================
// 5. BS.1770 K-Weighted -16 LUFS Loudness Gain + 4x Oversampled Soft Clip + WAV
// ============================================================================
inline float bs1770_track_gain(const float* stereo, size_t num_frames) {
    if (num_frames == 0) return 1.0f;
    // Two biquad stages at 48 kHz (exact coefficients from audio_output.py)
    static const double sos[2][6] = {
        { 1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585 },
        { 1.0,              -2.0,              1.0,              1.0, -1.99004745483398, 0.99007225036621 },
    };
    double z[2][2][2] = {}; // [ch][stage][state0..1]
    const size_t hop = ACE_SAMPLE_RATE / 10; // 4800 (100 ms)
    std::vector<double> hop_e;
    hop_e.reserve(num_frames / hop + 8);

    double cur_sum = 0.0;
    size_t cur_cnt = 0;
    for (size_t i = 0; i < num_frames; ++i) {
        double p = 0.0;
        for (int ch = 0; ch < 2; ++ch) {
            double x = (double)stereo[i * 2 + (size_t)ch];
            if (!std::isfinite(x)) x = 0.0;
            for (int st = 0; st < 2; ++st) {
                double y = sos[st][0] * x + z[ch][st][0];
                z[ch][st][0] = sos[st][1] * x - sos[st][4] * y + z[ch][st][1];
                z[ch][st][1] = sos[st][2] * x - sos[st][5] * y;
                x = y;
            }
            p += x * x;
        }
        cur_sum += p;
        if (++cur_cnt == hop) {
            hop_e.push_back(cur_sum / (double)hop);
            cur_sum = 0.0;
            cur_cnt = 0;
        }
    }
    while (hop_e.size() < 4) {
        hop_e.push_back(cur_cnt ? (cur_sum / (double)hop) : 0.0);
        cur_sum = 0.0; cur_cnt = 0;
    }

    const double abs_thresh = std::pow(10.0, (-70.0 + 0.691) / 10.0);
    std::vector<double> audible;
    audible.reserve(hop_e.size());
    double aud_sum = 0.0;
    for (size_t i = 0; i + 3 < hop_e.size(); ++i) {
        double b = 0.25 * (hop_e[i] + hop_e[i + 1] + hop_e[i + 2] + hop_e[i + 3]);
        if (b > abs_thresh) { audible.push_back(b); aud_sum += b; }
    }
    if (audible.empty()) return 1.0f;
    const double rel_thresh = (aud_sum / (double)audible.size()) * 0.1;
    double g_sum = 0.0;
    size_t g_cnt = 0;
    for (double b : audible) {
        if (b >= rel_thresh) { g_sum += b; ++g_cnt; }
    }
    if (g_cnt == 0) return 1.0f;
    double lufs = -0.691 + 10.0 * std::log10(g_sum / (double)g_cnt);
    return (float)std::pow(10.0, (-16.0 - lufs) / 20.0);
}

// Fast 4x oversampled Hann-sinc soft-clipper (-2 dB knee, -0.01 dB threshold)
inline std::vector<float> master_soft_clip(const float* stereo, size_t num_frames, float gain) {
    if (num_frames == 0) return {};
    // Build 271-tap 4x Hann-sinc FIR once
    static const std::vector<float> fir = [] {
        std::vector<float> h(271);
        const double pi = std::acos(-1.0);
        for (int k = -135; k <= 135; ++k) {
            double ph = (double)k * (0.95 / 4.0);
            double sinc = (std::fabs(ph) < 1e-12) ? 1.0 : std::sin(pi * ph) / (pi * ph);
            double cl = std::clamp(ph, -32.0, 32.0);
            double w = std::cos(cl * pi / 64.0);
            h[(size_t)(k + 135)] = (float)(sinc * w * w * (0.95 / 4.0));
        }
        return h;
    }();
    // Normalize polyphase gain (4x upsampling multiplies by 4)
    const int half = 135;
    const float threshold = std::pow(10.0f, -0.01f / 20.0f);
    const float knee      = std::pow(10.0f, -2.0f / 20.0f);
    const float room      = threshold - knee;
    const float inv_room  = 1.0f / room;

    std::vector<float> out(num_frames * 2, 0.0f);
    // Process each channel with 4x upsample -> exponential soft-clip -> 4x downsample
    std::vector<float> up(num_frames * 4);
    for (int ch = 0; ch < 2; ++ch) {
        std::vector<float> x(num_frames);
        for (size_t i = 0; i < num_frames; ++i) x[i] = stereo[i * 2 + (size_t)ch] * gain;

        // 4x polyphase upsample: for phase p in 0..3, tap indices m satisfy 4*m + p ~ k
        for (size_t i = 0; i < num_frames; ++i) {
            for (int p = 0; p < 4; ++p) {
                float acc = 0.0f;
                // k = (4*i + p) - 4*j + half  -> j = i - (k - half - p)/4
                // Direct polyphase: offset = 4*t + p
                int t_min = -((half + p) / 4);
                int t_max = (half - p) / 4;
                for (int dt = t_min; dt <= t_max; ++dt) {
                    int64_t j = (int64_t)i - dt;
                    if (j >= 0 && j < (int64_t)num_frames) {
                        int k = dt * 4 + p + half;
                        acc += x[(size_t)j] * fir[(size_t)k];
                    }
                }
                float v = acc * 4.0f;
                float mag = std::fabs(v);
                if (mag > knee) {
                    v = std::copysign(threshold - room * std::exp(-(mag - knee) * inv_room), v);
                }
                up[i * 4 + (size_t)p] = v;
            }
        }

        // 4x downsample at sample centers i*4
        for (size_t i = 0; i < num_frames; ++i) {
            int64_t center = (int64_t)i * 4;
            float acc = 0.0f;
            int64_t k0 = std::max<int64_t>(0, center - half);
            int64_t k1 = std::min<int64_t>((int64_t)(num_frames * 4) - 1, center + half);
            for (int64_t idx = k0; idx <= k1; ++idx) {
                acc += up[(size_t)idx] * fir[(size_t)(center - idx + half)];
            }
            out[i * 2 + (size_t)ch] = std::clamp(acc, -1.0f, 1.0f);
        }
    }
    return out;
}

// Write atomic 24-bit stereo 48 kHz WAV with BS.1770 mastering. Returns applied linear gain.
inline float write_mastered_wav24(const std::string& path, const float* stereo, size_t num_frames) {
    float gain = bs1770_track_gain(stereo, num_frames);
    std::vector<float> mastered = master_soft_clip(stereo, num_frames, gain);

    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return 0.0f;

    uint32_t data_bytes = (uint32_t)(num_frames * 2 * 3);
    uint32_t riff_size  = 36 + data_bytes;
    uint16_t audio_fmt  = 1; // PCM
    uint16_t channels   = 2;
    uint32_t sr         = ACE_SAMPLE_RATE;
    uint32_t byte_rate  = sr * channels * 3;
    uint16_t block_al   = channels * 3;
    uint16_t bps        = 24;

    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff_size, 4, 1, f);
    std::fwrite("WAVE", 1, 4, f);
    std::fwrite("fmt ", 1, 4, f);
    uint32_t fmt_sz = 16; std::fwrite(&fmt_sz, 4, 1, f);
    std::fwrite(&audio_fmt, 2, 1, f); std::fwrite(&channels, 2, 1, f);
    std::fwrite(&sr, 4, 1, f);        std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block_al, 2, 1, f);  std::fwrite(&bps, 2, 1, f);
    std::fwrite("data", 1, 4, f);     std::fwrite(&data_bytes, 4, 1, f);

    std::vector<uint8_t> buf(65536 * 3);
    size_t bi = 0;
    for (size_t i = 0; i < num_frames * 2; ++i) {
        int32_t s = (int32_t)std::lrint((double)mastered[i] * 8388608.0);
        s = std::clamp(s, -8388608, 8388607);
        buf[bi++] = (uint8_t)(s & 0xFF);
        buf[bi++] = (uint8_t)((s >> 8) & 0xFF);
        buf[bi++] = (uint8_t)((s >> 16) & 0xFF);
        if (bi == buf.size()) {
            std::fwrite(buf.data(), 1, bi, f);
            bi = 0;
        }
    }
    if (bi > 0) std::fwrite(buf.data(), 1, bi, f);
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
    return gain;
}

} // namespace baremetal::acemusic
