#pragma once
#include "weights.hpp"
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
using MtlQueueHandle = id<MTLCommandQueue>;
using MtlLibHandle = id<MTLLibrary>;
#else
using MtlQueueHandle = void*;
using MtlLibHandle = void*;
#endif

namespace baremetal::minicpmo {

struct AudioData {
    std::vector<uint8_t> bytes; // WAV or raw 16kHz PCM
    std::string format = "wav";
};

struct TTSResult {
    std::vector<int32_t> speech_tokens; // 0..6561
    std::vector<float> pcm_24k;         // 24 kHz mono float PCM in [-1, 1]
    std::vector<uint8_t> wav_bytes;     // 24 kHz 16-bit PCM WAV container
    double tts_ms = 0.0;
    double vocoder_ms = 0.0;
};

class OmniModules {
public:
    OmniModules();
    ~OmniModules();

    bool init(MtlDevHandle dev, MtlQueueHandle queue, MtlLibHandle lib, const ModelWeights* weights);

    // Encode raw image bytes (PNG/JPEG/WebP) -> flattened [n_tokens, 2048] float embeddings
    bool encode_image(const uint8_t* data, size_t len,
                      std::vector<float>& out_emb, int& out_tokens,
                      double* out_ms = nullptr);

    // Encode raw audio bytes (WAV / 16kHz PCM) -> flattened [n_tokens, 2048] float embeddings
    bool encode_audio(const uint8_t* data, size_t len,
                      std::vector<float>& out_emb, int& out_tokens,
                      double* out_ms = nullptr);

    // Run 20L Llama TTS decoder to produce speech tokens (0..6561) from text token IDs
    bool generate_speech_tokens(const std::vector<int32_t>& text_tokens,
                                int max_speech_tokens,
                                float temperature,
                                std::vector<int32_t>& out_tokens,
                                double* out_ms = nullptr);

    // Run CausalHiFT 24 kHz vocoder on an 80-bin mel spectrogram [frames, 80] -> 24 kHz float PCM
    bool vocode_mel_to_pcm(const std::vector<float>& mel_frames, int n_frames,
                           std::vector<float>& out_pcm,
                           double* out_ms = nullptr);

    // End-to-end TTS: text tokens -> speech tokens -> mel -> CausalHiFT 24 kHz WAV
    bool synthesize_speech(const std::vector<int32_t>& text_tokens,
                           int max_speech_tokens,
                           float temperature,
                           TTSResult& out);

    static std::vector<uint8_t> encode_wav_16bit(const std::vector<float>& pcm, int sample_rate = 24000);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace baremetal::minicpmo
