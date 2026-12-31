#pragma once
#include "../../core/engine.hpp"
#include "omni.hpp"
#include <memory>
#include <string>
#include <vector>

namespace baremetal::minicpmo {

class MiniCPMOEngine : public ModelEngine {
public:
    virtual bool prefill_omni(const std::vector<int32_t>& tokens,
                              const std::vector<ImageData>& images,
                              const std::vector<AudioData>& audios,
                              const SamplingParams& sampling,
                              PrefillResult& out) = 0;

    virtual bool synthesize_speech(const std::string& text,
                                   int max_speech_tokens,
                                   float temperature,
                                   TTSResult& out) = 0;
};

std::unique_ptr<ModelEngine> create_minicpmo_engine();

} // namespace baremetal::minicpmo
