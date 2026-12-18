#pragma once
#include "../../core/engine.hpp"
#include "dsp.hpp"
#include "weights.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace baremetal::acemusic {

struct StageSampling {
    float temperature = 1.0f;
    int top_k = 30;
    float top_p = 0.9f;
    float repetition_penalty = 1.0f;
    int repetition_window = 0;
};

struct PlanMetadata {
    std::string raw_plan; // <think>...</think>
    std::string caption;
    std::string bpm;
    std::string duration;
    std::string keyscale;
    std::string language;
    std::string timesignature;
    double duration_seconds = 0.0;
};

struct MusicGenRequest {
    std::string caption;
    std::string lyrics;
    std::string score;            // optional user-supplied ABC score
    bool use_abc = false;
    bool generate_music = true;
    bool instrumental = false;
    bool streaming = true;        // true = 768-frame streaming windows; false = whole-song full context
    double duration = 0.0;        // 0 = auto
    double bpm = 0.0;             // 0 = auto
    std::string keyscale;         // "" = auto
    std::string timesignature;    // "" = auto
    std::string language;         // "" = auto
    int64_t seed = 0;             // 0 = random
    int loop_depth = 2;           // 1, 2, or 3
    std::string sampler = "ab3";  // "ab3", "euler", "euler16", "euler50"
    int dit_steps = 15;           // 1..100
    float cfg_scale = 1.0f;       // 1.0..20.0
    int redo = 16;                // 12, 16, or 32
    StageSampling plan_sampling  = {1.0f,  30, 0.9f,  1.0f,   0};
    StageSampling abc_sampling   = {0.7f,  30, 0.9f,  1.005f, 100};
    StageSampling music_sampling = {1.0f, 100, 0.95f, 1.2f,   50};
    std::string track_id;         // optional; auto-generated if empty
    std::string out_wav_path;     // optional; if non-empty, writes mastered 24-bit WAV here
};

struct MusicGenResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::string track_id;
    std::string wav_path;
    int64_t seed = 0;
    PlanMetadata meta;
    std::string abc_score;
    int music_frames = 0;
    int total_samples = 0; // stereo frames at 48 kHz
    double duration_sec = 0.0;
    double lm_ms = 0.0;
    double dit_ms = 0.0;
    double dec_ms = 0.0;
    double total_ms = 0.0;
    std::vector<float> stereo_pcm; // interleaved L,R 48 kHz float32 (mastered if written)
};

struct MusicCallbacks {
    std::function<void(const std::string& stage)> on_stage;
    std::function<void(const PlanMetadata& meta)> on_metadata;
    std::function<void(const std::string& abc)> on_abc;
    std::function<void(const std::string& stage, int tokens, double seconds, double tok_s)> on_lm_progress;
    std::function<void(int window_idx, int step, int total_steps)> on_dit_progress;
    // Emits newly rendered stereo float32 PCM chunk (interleaved L,R, n_frames = pcm.size()/2)
    std::function<void(const float* pcm, size_t n_frames, size_t start_frame)> on_audio_chunk;
};

class AceMusicEngine : public baremetal::ModelEngine {
public:
    virtual MusicGenResult generate_music(const MusicGenRequest& req, const MusicCallbacks& cb = {}) = 0;
    virtual void cancel_music() = 0;
    virtual bool is_generating_music() const = 0;
};

std::unique_ptr<baremetal::ModelEngine> create_acemusic_engine();

} // namespace baremetal::acemusic
