#import "weights.hpp"
#import "../../core/json.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace baremetal::nemochonk {
using baremetal::JsonParser;
using baremetal::JsonValue;

namespace {

struct TensorLoc {
    size_t shard_idx = 0;
    uint64_t abs_off = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

bool pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = std::min<size_t>(nbytes - done, 64ULL * 1024ULL * 1024ULL);
        ssize_t r = pread(fd, p + done, chunk, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

// Parse hybrid_layer_pattern matching regex `[M*][-E]?`
std::vector<std::string> parse_hybrid_blocks(const std::string& pat) {
    std::vector<std::string> out;
    size_t i = 0, n = pat.size();
    while (i < n) {
        char c = pat[i];
        if (c != 'M' && c != '*') {
            ++i;
            continue;
        }
        std::string blk(1, c);
        ++i;
        if (i < n && (pat[i] == '-' || pat[i] == 'E')) {
            blk.push_back(pat[i]);
            ++i;
        }
        out.push_back(std::move(blk));
    }
    return out;
}

} // namespace

ModelWeights::~ModelWeights() {
    extra_bufs.clear();
    for (auto& s : shards) {
        s.mtl_buf = nil;
        if (s.is_malloc) {
            if (s.ptr) free(s.ptr);
        } else if (s.ptr && s.ptr != MAP_FAILED) {
            munmap(s.ptr, s.aligned_size);
        }
        if (s.fd >= 0) close(s.fd);
    }
}

bool ModelWeights::load(const std::string& model_dir, MtlDevHandle device, bool warm_pages) {
    // 1. Parse config.json
    std::string cfg_str = read_file_str(model_dir + "/config.json");
    if (cfg_str.empty()) {
        fprintf(stderr, "[nemochonk] Failed to read config.json in %s\n", model_dir.c_str());
        return false;
    }
    JsonValue cj = JsonParser::parse(cfg_str);

    auto get_i = [](const JsonValue& j, const char* k, int def) -> int {
        return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
               ? (int)j[k].as_int(def) : def;
    };
    auto get_d = [](const JsonValue& j, const char* k, double def) -> double {
        return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
               ? j[k].as_double(def) : def;
    };
    auto get_s = [](const JsonValue& j, const char* k, const char* def) -> std::string {
        return (j.is_obj() && j.contains(k) && j[k].is_str()) ? j[k].as_str() : std::string(def);
    };

    cfg.vocab_size        = get_i(cj, "vocab_size", 262144);
    cfg.hidden_size       = get_i(cj, "hidden_size", get_i(cj, "dim", 3072));
    cfg.intermediate_size = get_i(cj, "intermediate_size", get_i(cj, "hidden_dim", 12288));
    cfg.num_attn_heads    = get_i(cj, "num_attention_heads", get_i(cj, "n_heads", 16));
    cfg.num_kv_heads      = get_i(cj, "num_key_value_heads", get_i(cj, "n_kv_heads", 1));
    cfg.head_dim          = get_i(cj, "head_dim", 256);
    cfg.rms_norm_eps      = (float)get_d(cj, "rms_norm_eps", get_d(cj, "norm_eps", 1e-5));
    cfg.clamp_limit       = (float)get_d(cj, "squared_relu_tanh_clamp_scale", 16.0);
    cfg.bos_token_id      = get_i(cj, "bos_token_id", 1);
    cfg.eos_token_id      = get_i(cj, "eos_token_id", 2);

    std::string pat = get_s(cj, "hybrid_layer_pattern",
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-");
    cfg.blocks = parse_hybrid_blocks(pat);
    cfg.num_blocks = (int)cfg.blocks.size();

    if (cj.contains("gdp") && cj["gdp"].is_obj()) {
        const auto& g = cj["gdp"];
        cfg.gdp_n_heads         = get_i(g, "n_qk_heads", 24);
        cfg.gdp_dk              = get_i(g, "qk_head_dim", 128);
        cfg.gdp_dv              = get_i(g, "v_head_dim", 64);
        cfg.gdp_conv_k          = get_i(g, "conv_kernel_size", 4);
        cfg.gdp_num_householder = get_i(g, "num_householder", 3);
        if (g.contains("decay") && g["decay"].is_obj() &&
            g["decay"].contains("lower_bound") && g["decay"]["lower_bound"].type != JsonValue::Null) {
            cfg.has_gdp_decay_lb = true;
            cfg.gdp_decay_lb = (float)get_d(g["decay"], "lower_bound", 0.0);
        }
    }
    if (cj.contains("dsa") && cj["dsa"].is_obj()) {
        const auto& d = cj["dsa"];
        cfg.dsa_topk     = get_i(d, "topk", 2048);
        cfg.dsa_n_heads  = get_i(d, "n_heads", 4);
        cfg.dsa_head_dim = get_i(d, "head_dim", 128);
        cfg.dsa_norm_eps = (float)get_d(d, "norm_eps", 1e-6);
    }
    if (cj.contains("moe") && cj["moe"].is_obj()) {
        const auto& m = cj["moe"];
        cfg.num_experts       = get_i(m, "num_experts", 512);
        cfg.top_k             = get_i(m, "num_experts_per_tok", 10);
        cfg.routed_scale      = (float)get_d(m, "routed_scale", 3.16);
        cfg.expert_hidden_dim = get_i(m, "expert_hidden_dim", 4096);
        cfg.expert_latent_dim = get_i(m, "expert_latent_dim", 768);
        std::string renorm = get_s(m, "renorm_strategy", "NORMALIZED_SIGMOID");
        std::string bspace = get_s(m, "router_bias_space", "score");
        cfg.moe_norm_weights   = (renorm == "NORMALIZED_SIGMOID");
        cfg.moe_bias_on_logits = (bspace == "logit");
    }
    if (cj.contains("residual") && cj["residual"].is_obj() &&
        cj["residual"].contains("wide_residual") && cj["residual"]["wide_residual"].is_obj()) {
        cfg.num_residuals = get_i(cj["residual"]["wide_residual"], "num_residuals", 3);
    }

    // 2. Parse model.safetensors.index.json
    std::string idx_str = read_file_str(model_dir + "/model.safetensors.index.json");
    if (idx_str.empty()) {
        fprintf(stderr, "[nemochonk] Failed to read model.safetensors.index.json in %s\n", model_dir.c_str());
        return false;
    }
    JsonValue idx_j = JsonParser::parse(idx_str);
    const auto& weight_map = idx_j["weight_map"].obj;

    std::unordered_map<std::string, size_t> shard_name_to_idx;
    std::vector<std::string> shard_names;
    for (const auto& kv : weight_map) {
        const std::string& k = kv.first;
        // Skip vision tensors if present in any checkpoint
        if (k.rfind("vision_encoder.", 0) == 0 || k.rfind("vision_tower.", 0) == 0 ||
            k.rfind("patch_merger.", 0) == 0 || k.rfind("vision_language_adapter.", 0) == 0) {
            continue;
        }
        const std::string& sname = kv.second.as_str();
        if (shard_name_to_idx.find(sname) == shard_name_to_idx.end()) {
            shard_name_to_idx[sname] = shard_names.size();
            shard_names.push_back(sname);
        }
    }
    std::sort(shard_names.begin(), shard_names.end());

    // 3. Parse headers & load shards into 64-byte-aligned Metal arenas
    //    (handles unaligned safetensors data_base % 16 != 0 cleanly via parallel F_NOCACHE pread!)
    size_t page_size = (size_t)getpagesize();
    shards.resize(shard_names.size());
    std::unordered_map<std::string, TensorLoc> tensor_locs;
    tensor_locs.reserve(weight_map.size());
    total_mapped_bytes = 0;

    struct CopyJob { uint64_t file_off; uint64_t arena_off; uint64_t nbytes; };
    std::vector<std::vector<CopyJob>> shard_jobs(shard_names.size());
    std::vector<size_t> shard_arena_sizes(shard_names.size(), 0);

    for (size_t i = 0; i < shard_names.size(); ++i) {
        std::string full_path = model_dir + "/" + shard_names[i];
        int fd = open(full_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[nemochonk] Failed to open shard %s\n", full_path.c_str());
            return false;
        }
        uint64_t hdr_len = 0;
        if (pread(fd, &hdr_len, 8, 0) != 8) { close(fd); return false; }
        std::string hdr_str(hdr_len, '\0');
        if (!pread_all(fd, hdr_str.data(), (size_t)hdr_len, 8)) { close(fd); return false; }
        close(fd);

        JsonValue hdr = JsonParser::parse(hdr_str);
        uint64_t data_base = 8 + hdr_len;

        std::vector<std::pair<uint64_t, std::string>> ordered;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const std::string& k = kv.first;
            if (k.rfind("vision_encoder.", 0) == 0 || k.rfind("vision_tower.", 0) == 0 ||
                k.rfind("patch_merger.", 0) == 0 || k.rfind("vision_language_adapter.", 0) == 0) {
                continue;
            }
            ordered.push_back({(uint64_t)kv.second["data_offsets"][0].as_int(), k});
        }
        std::sort(ordered.begin(), ordered.end());

        uint64_t cursor = 0;
        for (const auto& [off0, key] : ordered) {
            const JsonValue& info = hdr[key];
            uint64_t off1 = (uint64_t)info["data_offsets"][1].as_int();
            uint64_t nb   = off1 - off0;
            // 64-byte align EVERY tensor for 100% aligned Metal uint4/ushort4/float4 loads!
            cursor = (cursor + 63ULL) & ~63ULL;
            TensorLoc loc;
            loc.shard_idx = i;
            loc.abs_off   = cursor;
            loc.nbytes    = nb;
            loc.dtype     = info["dtype"].as_str();
            for (const auto& dim : info["shape"].arr) loc.shape.push_back(dim.as_int());
            shard_jobs[i].push_back({data_base + off0, cursor, nb});
            tensor_locs.emplace(key, std::move(loc));
            cursor += nb;
        }
        size_t arena_sz = (size_t)((cursor + page_size - 1) & ~(page_size - 1));
        shard_arena_sizes[i] = arena_sz;
        total_mapped_bytes += arena_sz;
    }

    // Parallel F_NOCACHE pread into 16KB-page-aligned buffers + untracked MTLBuffers
    std::atomic<bool> load_ok{true};
    std::vector<std::thread> workers;
    for (size_t i = 0; i < shard_names.size(); ++i) {
        workers.emplace_back([&, i]() {
            size_t sz = shard_arena_sizes[i];
            if (sz == 0) return;
            void* ptr = nullptr;
            if (posix_memalign(&ptr, page_size, sz) != 0 || !ptr) {
                fprintf(stderr, "[nemochonk] posix_memalign(%zu) failed for shard %zu\n", sz, i);
                load_ok.store(false);
                return;
            }
            std::string full_path = model_dir + "/" + shard_names[i];
            int fd = open(full_path.c_str(), O_RDONLY);
            if (fd < 0) { free(ptr); load_ok.store(false); return; }
            fcntl(fd, F_NOCACHE, 1);

            for (const auto& job : shard_jobs[i]) {
                if (!pread_all(fd, (uint8_t*)ptr + job.arena_off, (size_t)job.nbytes, job.file_off)) {
                    fprintf(stderr, "[nemochonk] pread failed in %s\n", shard_names[i].c_str());
                    close(fd);
                    free(ptr);
                    load_ok.store(false);
                    return;
                }
            }
            close(fd);
            shards[i].ptr = ptr;
            shards[i].file_size = sz;
            shards[i].aligned_size = sz;
            shards[i].is_malloc = true;
        });
    }
    for (auto& w : workers) w.join();
    if (!load_ok.load()) return false;

    for (size_t i = 0; i < shard_names.size(); ++i) {
        if (!shards[i].ptr) continue;
        shards[i].mtl_buf = [device newBufferWithBytesNoCopy:shards[i].ptr
                                                      length:shards[i].aligned_size
                                                     options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                 deallocator:nil];
        if (!shards[i].mtl_buf) {
            fprintf(stderr, "[nemochonk] newBufferWithBytesNoCopy failed for shard %zu\n", i);
            return false;
        }
    }
    (void)warm_pages;

    bool ok = true;

    // Fetch raw tensor, ensuring requested dtype (BF16 or F32) via tiny staging buffer if checkpoint differs
    auto get_raw = [&](const std::string& key, bool want_f32, bool required = true) -> RawTensor {
        auto it = tensor_locs.find(key);
        if (it == tensor_locs.end()) {
            if (required) {
                fprintf(stderr, "[nemochonk] Missing raw tensor: %s\n", key.c_str());
                ok = false;
            }
            return {};
        }
        const TensorLoc& l = it->second;
        const uint8_t* src = (const uint8_t*)shards[l.shard_idx].ptr + l.abs_off;
        bool src_f32 = (l.dtype == "F32");

        RawTensor r;
        r.is_f32 = want_f32;
        if (l.shape.size() >= 2) {
            r.rows = (int)l.shape[0];
            r.cols = (int)l.shape[1];
        } else if (l.shape.size() == 1) {
            r.rows = 1;
            r.cols = (int)l.shape[0];
        }

        if (src_f32 == want_f32) {
            r.buf = shards[l.shard_idx].mtl_buf;
            r.off = l.abs_off;
            r.nbytes = l.nbytes;
            r.host_ptr = src;
            return r;
        }

        // Convert tiny tensor on CPU once into shared Metal buffer
        size_t count = src_f32 ? (l.nbytes / 4) : (l.nbytes / 2);
        size_t out_bytes = want_f32 ? (count * 4) : (count * 2);
        id<MTLBuffer> nb = [device newBufferWithLength:std::max<size_t>(out_bytes, 64)
                                               options:MTLResourceStorageModeShared];
        if (want_f32) {
            float* dst = (float*)[nb contents];
            const uint16_t* sp = (const uint16_t*)src;
            for (size_t i = 0; i < count; ++i) dst[i] = bf16_to_f32_host(sp[i]);
        } else {
            uint16_t* dst = (uint16_t*)[nb contents];
            const float* sp = (const float*)src;
            for (size_t i = 0; i < count; ++i) dst[i] = f32_to_bf16_host(sp[i]);
        }
        extra_bufs.push_back(nb);
        r.buf = nb;
        r.off = 0;
        r.nbytes = out_bytes;
        r.host_ptr = (const uint8_t*)[nb contents];
        return r;
    };

    // Read small 3-float WideResidual vector directly onto host
    auto read_vec3 = [&](const std::string& key, float dst[4]) {
        auto it = tensor_locs.find(key);
        if (it == tensor_locs.end()) {
            fprintf(stderr, "[nemochonk] Missing scalar vec: %s\n", key.c_str());
            ok = false;
            return;
        }
        const TensorLoc& l = it->second;
        const uint8_t* p = (const uint8_t*)shards[l.shard_idx].ptr + l.abs_off;
        int cnt = std::min(4, (int)(l.dtype == "F32" ? (l.nbytes / 4) : (l.nbytes / 2)));
        for (int i = 0; i < 4; ++i) dst[i] = 0.0f;
        if (l.dtype == "F32") {
            const float* fp = (const float*)p;
            for (int i = 0; i < cnt; ++i) dst[i] = fp[i];
        } else {
            const uint16_t* bp = (const uint16_t*)p;
            for (int i = 0; i < cnt; ++i) dst[i] = bf16_to_f32_host(bp[i]);
        }
    };

    // Load Q8 affine (weight + scales + biases, gs=64) OR MXFP4 (weight + scales, gs=32, no biases)
    auto get_q = [&](const std::string& prefix, bool required = true) -> QTensor {
        auto it_w = tensor_locs.find(prefix + ".weight");
        auto it_s = tensor_locs.find(prefix + ".scales");
        auto it_b = tensor_locs.find(prefix + ".biases");
        if (it_w == tensor_locs.end() || it_s == tensor_locs.end()) {
            if (required) {
                fprintf(stderr, "[nemochonk] Missing quantized tensor: %s\n", prefix.c_str());
                ok = false;
            }
            return {};
        }
        const TensorLoc& lw = it_w->second;
        const TensorLoc& ls = it_s->second;
        QTensor q;
        q.w_buf = shards[lw.shard_idx].mtl_buf;
        q.w_off = lw.abs_off;
        q.s_buf = shards[ls.shard_idx].mtl_buf;
        q.s_off = ls.abs_off;

        if (it_b == tensor_locs.end() && ls.dtype == "U8") {
            // Native OCP MXFP4: uint32 packed E2M1 weights + uint8 UE8M0 scales (gs=32)
            q.is_mxfp4 = true;
            q.bits = 4;
            q.group_size = 32;
            if (lw.shape.size() == 3) {
                q.num_experts = (int)lw.shape[0];
                q.out_dim     = (int)lw.shape[1];
                q.in_dim      = (int)(ls.shape[2] * 32);
            } else {
                q.num_experts = 1;
                q.out_dim     = (int)lw.shape[0];
                q.in_dim      = (int)(ls.shape[1] * 32);
            }
            return q;
        }

        if (it_b == tensor_locs.end()) {
            if (required) {
                fprintf(stderr, "[nemochonk] Missing biases for affine tensor: %s\n", prefix.c_str());
                ok = false;
            }
            return {};
        }
        const TensorLoc& lb = it_b->second;
        q.is_mxfp4 = false;
        q.b_buf = shards[lb.shard_idx].mtl_buf;
        q.b_off = lb.abs_off;
        q.group_size = 64;
        if (lw.shape.size() == 3) {
            q.num_experts = (int)lw.shape[0];
            q.out_dim     = (int)lw.shape[1];
            q.in_dim      = (int)(ls.shape[2] * 64);
            q.bits        = (int)((lw.shape[2] * 32) / q.in_dim);
        } else {
            q.num_experts = 1;
            q.out_dim     = (int)lw.shape[0];
            q.in_dim      = (int)(ls.shape[1] * 64);
            q.bits        = (int)((lw.shape[1] * 32) / q.in_dim);
        }
        return q;
    };

    auto load_wide_conn = [&](const std::string& pref) -> WideResidualWeights {
        WideResidualWeights w;
        read_vec3(pref + ".read_weight", w.read_w);
        read_vec3(pref + ".retain_weight", w.retain_w);
        read_vec3(pref + ".write_weight", w.write_w);
        return w;
    };

    auto load_dsa = [&](const std::string& pref) -> DSAWeights {
        DSAWeights d;
        d.q_proj = get_q(pref + ".q_proj");
        d.k_proj = get_q(pref + ".k_proj");
        d.v_proj = get_q(pref + ".v_proj");
        d.o_proj = get_q(pref + ".o_proj");
        d.idx_q_norm_w     = get_raw(pref + ".indexer.q_input_norm.weight", false);
        d.idx_q_norm_b     = get_raw(pref + ".indexer.q_input_norm.bias", false);
        d.idx_wq_b         = get_q(pref + ".indexer.wq_b");
        d.idx_wk           = get_raw(pref + ".indexer.wk.weight", false);
        d.idx_k_norm_w     = get_raw(pref + ".indexer.k_norm.weight", false);
        d.idx_k_norm_b     = get_raw(pref + ".indexer.k_norm.bias", false);
        d.idx_weights_proj = get_raw(pref + ".indexer.weights_proj.weight", false);
        return d;
    };

    auto load_moe = [&](const std::string& pref) -> LatentMoEWeights {
        LatentMoEWeights m;
        m.gate                    = get_raw(pref + ".gate.weight", false);
        m.router_biases           = get_raw(pref + ".router_biases", true);
        m.routed_expert_down_proj = get_q(pref + ".routed_expert_down_proj");
        m.routed_expert_up_proj   = get_q(pref + ".routed_expert_up_proj");
        m.routed_expert_norm      = get_raw(pref + ".routed_expert_norm.weight", false);
        m.switch_w1               = get_q(pref + ".switch_mlp.w1");
        m.switch_w2               = get_q(pref + ".switch_mlp.w2");
        m.shared_w1               = get_q(pref + ".shared_experts.w1");
        m.shared_w2               = get_q(pref + ".shared_experts.w2");
        return m;
    };

    // 4. Bind top-level weights
    embed_tokens = get_q("model.embed_tokens");
    read_vec3("model.head_read_weight", head_read_w);
    final_norm   = get_raw("model.norm.weight", false);
    lm_head      = get_q("lm_head");

    // 5. Bind all 40 decoder blocks
    layers.resize((size_t)cfg.num_blocks);
    for (int i = 0; i < cfg.num_blocks; ++i) {
        auto& L = layers[(size_t)i];
        const std::string& spec = cfg.blocks[(size_t)i];
        L.block_spec = spec;
        L.is_linear  = (spec.find('M') != std::string::npos);
        L.has_dense  = (spec.find('-') != std::string::npos);
        L.has_moe    = (spec.find('E') != std::string::npos);

        std::string bp = "model.layers." + std::to_string(i);
        L.input_layernorm = get_raw(bp + ".input_layernorm.weight", false);
        L.attn_conn       = load_wide_conn(bp + ".attn_conn");

        if (L.is_linear) {
            std::string lp = bp + ".linear_attn";
            L.linear_attn.q_proj        = get_q(lp + ".q_proj");
            L.linear_attn.k_proj        = get_q(lp + ".k_proj");
            L.linear_attn.v_proj        = get_q(lp + ".v_proj");
            L.linear_attn.o_gate        = get_q(lp + ".o_gate");
            L.linear_attn.o_proj        = get_q(lp + ".o_proj");
            L.linear_attn.decay_proj    = get_raw(lp + ".decay_proj.weight", false);
            L.linear_attn.beta_proj     = get_raw(lp + ".beta_proj.weight", false);
            L.linear_attn.conv1d_weight = get_raw(lp + ".conv1d.weight", false);
            L.linear_attn.A_log         = get_raw(lp + ".A_log", true);
            L.linear_attn.dt_bias       = get_raw(lp + ".dt_bias", true);
            L.linear_attn.o_norm        = get_raw(lp + ".o_norm", false);
        } else {
            L.self_attn = load_dsa(bp + ".self_attn");
        }

        if (L.has_dense || L.has_moe) {
            L.post_attention_layernorm = get_raw(bp + ".post_attention_layernorm.weight", false);
            L.ffn_conn                 = load_wide_conn(bp + ".ffn_conn");
        }
        if (L.has_dense) {
            L.dense_mlp.w1 = get_q(bp + ".mlp.w1");
            L.dense_mlp.w2 = get_q(bp + ".mlp.w2");
        }
        if (L.has_moe) {
            read_vec3(bp + ".shortcut_read_weight", L.shortcut_read_w);
            L.shortcut_pre_norm = get_raw(bp + ".shortcut_pre_norm.weight", false);
            L.moe_mlp           = load_moe(bp + ".mlp");
        }
    }

    // 6. Optional native depth-3 MTP head
    if (tensor_locs.find("mtp.linear.weight") != tensor_locs.end()) {
        mtp.present = true;
        mtp.norm_e                   = get_raw("mtp.norm_e.weight", false);
        mtp.norm_h                   = get_raw("mtp.norm_h.weight", false);
        mtp.linear                   = get_q("mtp.linear");
        mtp.out_norm                 = get_raw("mtp.out_norm.weight", false);
        mtp.input_layernorm          = get_raw("mtp.layer.input_layernorm.weight", false);
        mtp.self_attn                = load_dsa("mtp.layer.self_attn");
        mtp.shortcut_pre_norm        = get_raw("mtp.layer.shortcut_pre_norm.weight", false);
        mtp.post_attention_layernorm = get_raw("mtp.layer.post_attention_layernorm.weight", false);
        mtp.mlp                      = load_moe("mtp.layer.mlp");
    }

    return ok;
}

} // namespace baremetal::nemochonk
