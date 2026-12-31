#import "weights.hpp"
#import "../../core/json.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace baremetal::minicpmo {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = std::min<size_t>(nbytes - done, 64ULL * 1024ULL * 1024ULL);
        ssize_t r = ::pread(fd, p + done, chunk, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

int get_i(const JsonValue& o, const char* k, int def) {
    if (o.is_obj() && o.contains(k) && (o[k].type == JsonValue::Int || o[k].type == JsonValue::Double)) {
        return (int)o[k].as_int(def);
    }
    return def;
}
float get_f(const JsonValue& o, const char* k, float def) {
    if (o.is_obj() && o.contains(k) && (o[k].type == JsonValue::Int || o[k].type == JsonValue::Double)) {
        return (float)o[k].as_double(def);
    }
    return def;
}

bool load_safetensors_shard(const std::string& path,
                            id<MTLDevice> dev,
                            MappedShard& out_shard,
                            std::unordered_map<std::string, RawTensor>& out_map,
                            uint64_t& out_bytes) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[minicpmo] Failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }

    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > 64ULL * 1024ULL * 1024ULL) {
        ::close(fd);
        return false;
    }
    std::string hdr_str((size_t)hdr_len, '\0');
    if (!pread_all(fd, hdr_str.data(), (size_t)hdr_len, 8)) { ::close(fd); return false; }

    JsonValue hdr = JsonParser::parse(hdr_str);
    uint64_t data_base = 8 + hdr_len;
    uint64_t payload_sz = (uint64_t)st.st_size - data_base;

    size_t page_sz = 16384;
    size_t alloc_sz = ((size_t)payload_sz + page_sz - 1) & ~(page_sz - 1);
    if (alloc_sz == 0) alloc_sz = page_sz;

    void* ptr = nullptr;
    if (posix_memalign(&ptr, page_sz, alloc_sz) != 0 || !ptr) {
        fprintf(stderr, "[minicpmo] posix_memalign failed (%zu bytes)\n", alloc_sz);
        ::close(fd);
        return false;
    }
    if (!pread_all(fd, ptr, (size_t)payload_sz, data_base)) {
        free(ptr);
        ::close(fd);
        return false;
    }
    ::close(fd);

    id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:ptr
                                              length:alloc_sz
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!mb) {
        free(ptr);
        fprintf(stderr, "[minicpmo] newBufferWithBytesNoCopy failed (%zu bytes)\n", alloc_sz);
        return false;
    }
    out_shard.ptr = ptr;
    out_shard.aligned_size = alloc_sz;
    out_shard.mtl_buf = mb;
    out_bytes = payload_sz;

    for (const auto& kv : hdr.obj) {
        if (kv.first == "__metadata__" || !kv.second.is_obj()) continue;
        const auto& info = kv.second;
        if (!info.contains("data_offsets")) continue;
        uint64_t off0 = (uint64_t)info["data_offsets"][0].as_int(0);
        uint64_t off1 = (uint64_t)info["data_offsets"][1].as_int(0);
        RawTensor rt;
        rt.buf = mb;
        rt.off = off0;
        rt.nbytes = off1 - off0;
        rt.host_ptr = (const uint8_t*)ptr + off0;
        if (info.contains("dtype") && info["dtype"].is_str()) {
            rt.is_f32 = (info["dtype"].as_str() == "F32");
        }
        if (info.contains("shape") && info["shape"].is_arr()) {
            const auto& sh = info["shape"].arr;
            if (sh.size() >= 1) rt.dim0 = (uint32_t)sh[0].as_int(0);
            if (sh.size() >= 2) rt.dim1 = (uint32_t)sh[1].as_int(0);
            if (sh.size() >= 3) rt.dim2 = (uint32_t)sh[2].as_int(0);
            if (sh.size() >= 4) rt.dim3 = (uint32_t)sh[3].as_int(0);
        }
        out_map[kv.first] = rt;
    }
    return true;
}

} // namespace

ModelWeights::~ModelWeights() {
    for (auto& s : shards) {
        s.mtl_buf = nullptr;
        if (s.ptr) { free(s.ptr); s.ptr = nullptr; }
    }
    hift_shard.mtl_buf = nullptr;
    if (hift_shard.ptr) { free(hift_shard.ptr); hift_shard.ptr = nullptr; }
}

std::vector<MtlBufHandle> ModelWeights::all_buffers() const {
    std::vector<MtlBufHandle> v;
    for (const auto& s : shards) if (s.mtl_buf) v.push_back(s.mtl_buf);
    if (hift_shard.mtl_buf) v.push_back(hift_shard.mtl_buf);
    return v;
}

bool ModelWeights::load(const std::string& model_dir, MtlDevHandle dev, bool /*warm_pages*/) {
    // 1. Parse config.json
    std::ifstream cf(model_dir + "/config.json");
    if (!cf) { fprintf(stderr, "[minicpmo] Missing config.json in %s\n", model_dir.c_str()); return false; }
    std::stringstream css; css << cf.rdbuf();
    JsonValue cj = JsonParser::parse(css.str());

    cfg.hidden_size       = get_i(cj, "hidden_size", 2048);
    cfg.num_layers        = get_i(cj, "num_hidden_layers", 40);
    cfg.vocab_size        = get_i(cj, "vocab_size", 248168);
    cfg.num_attn_heads    = get_i(cj, "num_attention_heads", 16);
    cfg.num_kv_heads      = get_i(cj, "num_key_value_heads", 2);
    cfg.head_dim          = get_i(cj, "head_dim", 256);
    float prf             = get_f(cj, "partial_rotary_factor", 0.25f);
    cfg.rotary_dim        = (int)std::round(cfg.head_dim * prf);
    cfg.rms_norm_eps      = get_f(cj, "rms_norm_eps", 1e-6f);
    if (cj.contains("rope_parameters") && cj["rope_parameters"].is_obj()) {
        cfg.rope_theta = get_f(cj["rope_parameters"], "rope_theta", 10000000.0f);
    }
    cfg.linear_num_k_heads = get_i(cj, "linear_num_key_heads", 16);
    cfg.linear_num_v_heads = get_i(cj, "linear_num_value_heads", 32);
    cfg.linear_k_dim       = get_i(cj, "linear_key_head_dim", 128);
    cfg.linear_v_dim       = get_i(cj, "linear_value_head_dim", 128);
    cfg.linear_conv_k      = get_i(cj, "linear_conv_kernel_dim", 4);
    cfg.num_experts        = get_i(cj, "num_experts", 256);
    cfg.top_k              = get_i(cj, "num_experts_per_tok", 8);
    cfg.moe_inter_size     = get_i(cj, "moe_intermediate_size", 512);
    cfg.shared_inter_size  = get_i(cj, "shared_expert_intermediate_size", 512);
    cfg.eos_token_id       = get_i(cj, "eos_token_id", 248046);
    cfg.im_end_token_id    = cfg.eos_token_id;
    cfg.bos_token_id       = get_i(cj, "bos_token_id", 248045);
    cfg.pad_token_id       = get_i(cj, "pad_token_id", 248044);

    cfg.is_linear.assign((size_t)cfg.num_layers, true);
    if (cj.contains("layer_types") && cj["layer_types"].is_arr()) {
        for (int i = 0; i < cfg.num_layers && i < (int)cj["layer_types"].arr.size(); ++i) {
            cfg.is_linear[(size_t)i] = (cj["layer_types"].arr[(size_t)i].as_str() == "linear_attention");
        }
    } else {
        for (int i = 0; i < cfg.num_layers; ++i) cfg.is_linear[(size_t)i] = (((i + 1) % 4) != 0);
    }

    int qbits = 8;
    if (cj.contains("quantization") && cj["quantization"].is_obj()) {
        qbits = get_i(cj["quantization"], "bits", 8);
    }

    // 2. Discover safetensors shards
    std::vector<std::string> shard_files;
    std::ifstream idxf(model_dir + "/model.safetensors.index.json");
    if (idxf) {
        std::stringstream iss; iss << idxf.rdbuf();
        JsonValue ij = JsonParser::parse(iss.str());
        if (ij.contains("weight_map") && ij["weight_map"].is_obj()) {
            std::vector<std::string> uniq;
            for (const auto& kv : ij["weight_map"].obj) {
                std::string fn = kv.second.as_str();
                if (std::find(uniq.begin(), uniq.end(), fn) == uniq.end()) uniq.push_back(fn);
            }
            std::sort(uniq.begin(), uniq.end());
            for (const auto& fn : uniq) shard_files.push_back(model_dir + "/" + fn);
        }
    } else {
        shard_files.push_back(model_dir + "/model.safetensors");
    }

    shards.resize(shard_files.size());
    core_weight_bytes = 0;
    for (size_t s = 0; s < shard_files.size(); ++s) {
        uint64_t sb = 0;
        if (!load_safetensors_shard(shard_files[s], dev, shards[s], raw_map, sb)) return false;
        core_weight_bytes += sb;
        total_mapped_bytes += shards[s].aligned_size;
    }

    // Optional live/causal_hift.safetensors vocoder
    std::string hift_path = model_dir + "/live/causal_hift.safetensors";
    if (access(hift_path.c_str(), R_OK) == 0) {
        uint64_t hb = 0;
        if (load_safetensors_shard(hift_path, dev, hift_shard, hift_map, hb)) {
            has_hift = true;
            core_weight_bytes += hb;
            total_mapped_bytes += hift_shard.aligned_size;
        }
    }

    auto get_raw = [&](const std::string& k) -> RawTensor {
        auto it = raw_map.find(k);
        return (it != raw_map.end()) ? it->second : RawTensor{};
    };

    auto get_qt = [&](const std::string& base, uint32_t out_d, uint32_t in_d, uint32_t n_exp = 1) -> QTensor {
        QTensor q;
        RawTensor w = get_raw(base + ".weight");
        RawTensor s = get_raw(base + ".scales");
        RawTensor b = get_raw(base + ".biases");
        if (!w.valid() || !s.valid() || !b.valid()) return q;
        q.w_buf = w.buf; q.w_off = w.off;
        q.s_buf = s.buf; q.s_off = s.off;
        q.b_buf = b.buf; q.b_off = b.off;
        q.out_dim = out_d;
        q.in_dim = in_d;
        q.num_experts = n_exp;
        q.group_size = 64;
        // Infer bits from packed U32 width
        uint32_t packed_u32 = (n_exp > 1) ? w.dim2 : w.dim1;
        if (packed_u32 > 0 && in_d > 0) {
            uint32_t per_u32 = in_d / packed_u32;
            q.bits = (per_u32 == 8) ? 4u : 8u;
        } else {
            q.bits = (uint32_t)qbits;
        }
        return q;
    };

    // 3. Bind LLM backbone
    std::string pfx = raw_map.count("language_model.model.embed_tokens.weight") ? "language_model.model" : "model";
    std::string lm_pfx = raw_map.count("language_model.lm_head.weight") ? "language_model.lm_head" : "lm_head";

    embed_tokens = get_qt(pfx + ".embed_tokens", (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size);
    final_norm   = get_raw(pfx + ".norm.weight");
    lm_head      = get_qt(lm_pfx, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size);
    if (!embed_tokens.valid() || !final_norm.valid() || !lm_head.valid()) {
        fprintf(stderr, "[minicpmo] Missing core LLM tensors (embed/norm/lm_head)\n");
        return false;
    }

    layers.resize((size_t)cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        auto& L = layers[(size_t)i];
        L.is_linear = cfg.is_linear[(size_t)i];
        std::string lp = pfx + ".layers." + std::to_string(i);
        L.input_layernorm          = get_raw(lp + ".input_layernorm.weight");
        L.post_attention_layernorm = get_raw(lp + ".post_attention_layernorm.weight");

        if (L.is_linear) {
            std::string ap = lp + ".linear_attn";
            L.linear_attn.in_proj_qkv   = get_qt(ap + ".in_proj_qkv", 8192, (uint32_t)cfg.hidden_size);
            L.linear_attn.in_proj_z     = get_qt(ap + ".in_proj_z",   4096, (uint32_t)cfg.hidden_size);
            L.linear_attn.in_proj_a     = get_qt(ap + ".in_proj_a",   32,   (uint32_t)cfg.hidden_size);
            L.linear_attn.in_proj_b     = get_qt(ap + ".in_proj_b",   32,   (uint32_t)cfg.hidden_size);
            L.linear_attn.conv1d_weight = get_raw(ap + ".conv1d.weight");
            L.linear_attn.A_log         = get_raw(ap + ".A_log");
            L.linear_attn.dt_bias       = get_raw(ap + ".dt_bias");
            L.linear_attn.norm_weight   = get_raw(ap + ".norm.weight");
            L.linear_attn.out_proj      = get_qt(ap + ".out_proj", (uint32_t)cfg.hidden_size, 4096);
        } else {
            std::string ap = lp + ".self_attn";
            L.self_attn.q_proj = get_qt(ap + ".q_proj", 8192, (uint32_t)cfg.hidden_size);
            L.self_attn.k_proj = get_qt(ap + ".k_proj", 512,  (uint32_t)cfg.hidden_size);
            L.self_attn.v_proj = get_qt(ap + ".v_proj", 512,  (uint32_t)cfg.hidden_size);
            L.self_attn.o_proj = get_qt(ap + ".o_proj", (uint32_t)cfg.hidden_size, 4096);
            L.self_attn.q_norm = get_raw(ap + ".q_norm.weight");
            L.self_attn.k_norm = get_raw(ap + ".k_norm.weight");
        }

        std::string mp = lp + ".mlp";
        L.mlp.gate_q8            = get_qt(mp + ".gate", (uint32_t)cfg.num_experts, (uint32_t)cfg.hidden_size);
        L.mlp.gate_bf16          = get_raw(mp + ".gate.weight");
        L.mlp.switch_gate        = get_qt(mp + ".switch_mlp.gate_proj", (uint32_t)cfg.moe_inter_size, (uint32_t)cfg.hidden_size, (uint32_t)cfg.num_experts);
        L.mlp.switch_up          = get_qt(mp + ".switch_mlp.up_proj",   (uint32_t)cfg.moe_inter_size, (uint32_t)cfg.hidden_size, (uint32_t)cfg.num_experts);
        L.mlp.switch_down        = get_qt(mp + ".switch_mlp.down_proj", (uint32_t)cfg.hidden_size, (uint32_t)cfg.moe_inter_size, (uint32_t)cfg.num_experts);
        L.mlp.shared_gate        = get_qt(mp + ".shared_expert.gate_proj", (uint32_t)cfg.shared_inter_size, (uint32_t)cfg.hidden_size);
        L.mlp.shared_up          = get_qt(mp + ".shared_expert.up_proj",   (uint32_t)cfg.shared_inter_size, (uint32_t)cfg.hidden_size);
        L.mlp.shared_down        = get_qt(mp + ".shared_expert.down_proj", (uint32_t)cfg.hidden_size, (uint32_t)cfg.shared_inter_size);
        L.mlp.shared_expert_gate = get_qt(mp + ".shared_expert_gate", 1, (uint32_t)cfg.hidden_size);
    }

    // Auto-detect centered (1 + w) vs standard (w) RMSNorm from layer 0 input_layernorm mean!
    double ln0_mean = 0.0;
    if (layers[0].input_layernorm.valid() && layers[0].input_layernorm.host_ptr) {
        const uint16_t* p = (const uint16_t*)layers[0].input_layernorm.host_ptr;
        size_t n = std::min<size_t>(layers[0].input_layernorm.nbytes / 2, 1024);
        for (size_t i = 0; i < n; ++i) ln0_mean += bf16_to_f32(p[i]);
        ln0_mean /= (double)std::max<size_t>(n, 1);
    }
    cfg.norm_offset = (ln0_mean < 0.5) ? 1.0f : 0.0f;

    // 4. Bind Vision Tower (SigLIP 27L + vit_merger + merger.mlp)
    vision.patch_w = get_raw("vision_tower.embeddings.patch_embedding.weight");
    vision.patch_b = get_raw("vision_tower.embeddings.patch_embedding.bias");
    vision.pos_emb = get_raw("vision_tower.embeddings.position_embedding.weight");
    if (vision.patch_w.valid()) {
        cfg.has_vision = true;
        vision.layers.resize((size_t)cfg.vis_layers);
        for (int i = 0; i < cfg.vis_layers; ++i) {
            auto& vl = vision.layers[(size_t)i];
            std::string vp = "vision_tower.encoder.layers." + std::to_string(i);
            vl.ln1_w = get_raw(vp + ".layer_norm1.weight"); vl.ln1_b = get_raw(vp + ".layer_norm1.bias");
            vl.ln2_w = get_raw(vp + ".layer_norm2.weight"); vl.ln2_b = get_raw(vp + ".layer_norm2.bias");
            vl.q_w = get_raw(vp + ".self_attn.q_proj.weight"); vl.q_b = get_raw(vp + ".self_attn.q_proj.bias");
            vl.k_w = get_raw(vp + ".self_attn.k_proj.weight"); vl.k_b = get_raw(vp + ".self_attn.k_proj.bias");
            vl.v_w = get_raw(vp + ".self_attn.v_proj.weight"); vl.v_b = get_raw(vp + ".self_attn.v_proj.bias");
            vl.o_w = get_raw(vp + ".self_attn.out_proj.weight"); vl.o_b = get_raw(vp + ".self_attn.out_proj.bias");
            vl.fc1_w = get_raw(vp + ".mlp.fc1.weight"); vl.fc1_b = get_raw(vp + ".mlp.fc1.bias");
            vl.fc2_w = get_raw(vp + ".mlp.fc2.weight"); vl.fc2_b = get_raw(vp + ".mlp.fc2.bias");
        }
        vision.post_ln_w = get_raw("vision_tower.post_layernorm.weight");
        vision.post_ln_b = get_raw("vision_tower.post_layernorm.bias");
        vision.vm_ln1_w = get_raw("vit_merger.layer_norm1.weight"); vision.vm_ln1_b = get_raw("vit_merger.layer_norm1.bias");
        vision.vm_pre_w = get_raw("vit_merger.pre_norm.weight");    vision.vm_pre_b = get_raw("vit_merger.pre_norm.bias");
        vision.vm_q_w = get_raw("vit_merger.self_attn.q_proj.weight"); vision.vm_q_b = get_raw("vit_merger.self_attn.q_proj.bias");
        vision.vm_k_w = get_raw("vit_merger.self_attn.k_proj.weight"); vision.vm_k_b = get_raw("vit_merger.self_attn.k_proj.bias");
        vision.vm_v_w = get_raw("vit_merger.self_attn.v_proj.weight"); vision.vm_v_b = get_raw("vit_merger.self_attn.v_proj.bias");
        vision.vm_o_w = get_raw("vit_merger.self_attn.out_proj.weight"); vision.vm_o_b = get_raw("vit_merger.self_attn.out_proj.bias");
        vision.vm_l1_w = get_raw("vit_merger.linear_1.weight"); vision.vm_l1_b = get_raw("vit_merger.linear_1.bias");
        vision.vm_l2_w = get_raw("vit_merger.linear_2.weight"); vision.vm_l2_b = get_raw("vit_merger.linear_2.bias");
        vision.m_pre_w = get_raw("merger.mlp.0.pre_norm.weight"); vision.m_pre_b = get_raw("merger.mlp.0.pre_norm.bias");
        vision.m_l1_w  = get_raw("merger.mlp.0.linear_1.weight"); vision.m_l1_b  = get_raw("merger.mlp.0.linear_1.bias");
        vision.m_l2_w  = get_raw("merger.mlp.0.linear_2.weight"); vision.m_l2_b  = get_raw("merger.mlp.0.linear_2.bias");
    }

    // 5. Bind Audio Tower (24L Whisper-medium + audio_projection_layer)
    audio.conv1_w = get_raw("audio_tower.conv1.weight"); audio.conv1_b = get_raw("audio_tower.conv1.bias");
    audio.conv2_w = get_raw("audio_tower.conv2.weight"); audio.conv2_b = get_raw("audio_tower.conv2.bias");
    audio.embed_positions = get_raw("audio_tower.embed_positions.weight");
    if (audio.conv1_w.valid()) {
        cfg.has_audio = true;
        audio.layers.resize((size_t)cfg.aud_layers);
        for (int i = 0; i < cfg.aud_layers; ++i) {
            auto& al = audio.layers[(size_t)i];
            std::string ap = "audio_tower.layers." + std::to_string(i);
            al.sa_ln_w = get_raw(ap + ".self_attn_layer_norm.weight"); al.sa_ln_b = get_raw(ap + ".self_attn_layer_norm.bias");
            al.q_w = get_raw(ap + ".self_attn.q_proj.weight"); al.q_b = get_raw(ap + ".self_attn.q_proj.bias");
            al.k_w = get_raw(ap + ".self_attn.k_proj.weight");
            al.v_w = get_raw(ap + ".self_attn.v_proj.weight"); al.v_b = get_raw(ap + ".self_attn.v_proj.bias");
            al.o_w = get_raw(ap + ".self_attn.out_proj.weight"); al.o_b = get_raw(ap + ".self_attn.out_proj.bias");
            al.fin_ln_w = get_raw(ap + ".final_layer_norm.weight"); al.fin_ln_b = get_raw(ap + ".final_layer_norm.bias");
            al.fc1_w = get_raw(ap + ".fc1.weight"); al.fc1_b = get_raw(ap + ".fc1.bias");
            al.fc2_w = get_raw(ap + ".fc2.weight"); al.fc2_b = get_raw(ap + ".fc2.bias");
        }
        audio.layer_norm_w = get_raw("audio_tower.layer_norm.weight");
        audio.layer_norm_b = get_raw("audio_tower.layer_norm.bias");
        audio.proj_l1_w = get_raw("audio_projection_layer.linear1.weight");
        audio.proj_l1_b = get_raw("audio_projection_layer.linear1.bias");
        audio.proj_l2_w = get_raw("audio_projection_layer.linear2.weight");
        audio.proj_l2_b = get_raw("audio_projection_layer.linear2.bias");
    }

    // 6. Bind TTS Speech Decoder (20L Llama)
    tts.emb_code  = get_raw("tts.emb_code.0.weight");
    tts.emb_text  = get_raw("tts.emb_text.weight");
    tts.head_code = get_raw("tts.head_code.0.weight");
    tts.final_norm = get_raw("tts.model.norm.weight");
    if (tts.emb_code.valid() && tts.head_code.valid()) {
        cfg.has_tts = true;
        tts.proj_sem_l1_w = get_raw("tts.projector_semantic.linear1.weight");
        tts.proj_sem_l1_b = get_raw("tts.projector_semantic.linear1.bias");
        tts.proj_sem_l2_w = get_raw("tts.projector_semantic.linear2.weight");
        tts.proj_sem_l2_b = get_raw("tts.projector_semantic.linear2.bias");
        tts.proj_spk_l1_w = get_raw("tts.projector_spk.linear1.weight");
        tts.proj_spk_l1_b = get_raw("tts.projector_spk.linear1.bias");
        tts.proj_spk_l2_w = get_raw("tts.projector_spk.linear2.weight");
        tts.proj_spk_l2_b = get_raw("tts.projector_spk.linear2.bias");
        tts.layers.resize((size_t)cfg.tts_layers);
        for (int i = 0; i < cfg.tts_layers; ++i) {
            auto& tl = tts.layers[(size_t)i];
            std::string tp = "tts.model.layers." + std::to_string(i);
            tl.in_ln_w   = get_raw(tp + ".input_layernorm.weight");
            tl.post_ln_w = get_raw(tp + ".post_attention_layernorm.weight");
            tl.q_w       = get_raw(tp + ".self_attn.q_proj.weight");
            tl.k_w       = get_raw(tp + ".self_attn.k_proj.weight");
            tl.v_w       = get_raw(tp + ".self_attn.v_proj.weight");
            tl.o_w       = get_raw(tp + ".self_attn.o_proj.weight");
            tl.gate_w    = get_raw(tp + ".mlp.gate_proj.weight");
            tl.up_w      = get_raw(tp + ".mlp.up_proj.weight");
            tl.down_w    = get_raw(tp + ".mlp.down_proj.weight");
        }
    }

    fprintf(stderr, "[minicpmo] Loaded %dL 35B-A3B MoE (H=%d, E=%d/top%d, V=%d, Q%u_g64, %.2f GB, norm_off=%.1f) | vision=%s audio=%s tts=%s hift=%s\n",
            cfg.num_layers, cfg.hidden_size, cfg.num_experts, cfg.top_k, cfg.vocab_size,
            layers[0].mlp.switch_gate.bits, (double)core_weight_bytes / 1e9, cfg.norm_offset,
            cfg.has_vision ? "yes" : "no", cfg.has_audio ? "yes" : "no",
            cfg.has_tts ? "yes" : "no", has_hift ? "yes" : "no");
    return true;
}

} // namespace baremetal::minicpmo
