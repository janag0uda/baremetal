#import "weights.hpp"
#import "../../core/json.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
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

namespace baremetal::qwen4 {
using baremetal::JsonValue;
using baremetal::JsonParser;


namespace {

struct TensorLoc {
    size_t shard_idx = 0;
    uint64_t file_off = 0;
    uint64_t arena_off = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool is_vision_key(const std::string& k) {
    return k.find("visual") != std::string::npos || k.find("vision") != std::string::npos;
}

bool is_ple_table_key(const std::string& k) {
    return k.find("ngram_embedding.") != std::string::npos || k.find("ple_embedding.") != std::string::npos;
}

bool is_mtp_key(const std::string& k) {
    return k.rfind("mtp.", 0) == 0;
}

inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_u16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

bool pread_all(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = std::min<size_t>(nbytes - done, 64ULL * 1024 * 1024);
        ssize_t r = pread(fd, p + done, chunk, (off_t)(offset + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

} // namespace

ModelWeights::~ModelWeights() {
    extra_bufs.clear();
    for (auto& s : shards) {
        s.mtl_buf = nil;
        if (s.ptr) {
            free(s.ptr);
            s.ptr = nullptr;
        }
    }
}

bool ModelWeights::load(const std::string& model_dir, MtlDevHandle device, bool warm_pages, bool lock_core) {
    (void)warm_pages;
    // 1. Parse config.json
    std::string cfg_str = read_file_str(model_dir + "/config.json");
    if (cfg_str.empty()) {
        fprintf(stderr, "Failed to read config.json in %s\n", model_dir.c_str());
        return false;
    }
    JsonValue cj = JsonParser::parse(cfg_str);
    const JsonValue& tc = cj.contains("text_config") ? cj["text_config"] : cj;

    cfg.hidden_size = (int)tc["hidden_size"].as_int(2048);
    cfg.hc_count = (int)tc["hc_count"].as_int(4);
    cfg.hc_lowrank = (int)tc["hc_lowrank"].as_int(256);
    cfg.num_layers = (int)tc["num_hidden_layers"].as_int(40);
    cfg.vocab_size = (int)tc["vocab_size"].as_int(248320);
    cfg.num_attn_heads = (int)tc["num_attention_heads"].as_int(16);
    cfg.num_kv_heads = (int)tc["num_key_value_heads"].as_int(2);
    cfg.head_dim = (int)tc["head_dim"].as_int(256);
    cfg.rms_norm_eps = (float)tc["rms_norm_eps"].as_double(1e-6);
    cfg.linear_num_k_heads = (int)tc["linear_num_key_heads"].as_int(16);
    cfg.linear_num_v_heads = (int)tc["linear_num_value_heads"].as_int(32);
    cfg.linear_k_dim = (int)tc["linear_key_head_dim"].as_int(128);
    cfg.linear_v_dim = (int)tc["linear_value_head_dim"].as_int(128);
    cfg.linear_conv_k = (int)tc["linear_conv_kernel_dim"].as_int(4);
    cfg.num_experts = (int)tc["num_experts"].as_int(256);
    cfg.top_k = (int)tc["num_experts_per_tok"].as_int(8);
    cfg.moe_inter_size = (int)tc["moe_intermediate_size"].as_int(512);
    cfg.shared_inter_size = (int)tc["shared_expert_intermediate_size"].as_int(512);
    cfg.indexer_n_heads = (int)tc["indexer_n_heads"].as_int(4);
    cfg.indexer_kv_heads = (int)tc["indexer_kv_heads"].as_int(1);
    cfg.indexer_head_dim = (int)tc["indexer_head_dim"].as_int(128);
    cfg.indexer_budget = (int)tc["indexer_budget"].as_int(2048);
    cfg.indexer_compress_ratio = (int)tc["indexer_compress_ratio"].as_int(4);
    cfg.ple_seed = tc.contains("seed") ? (int)tc["seed"].as_int(1234) : 1234;

    if (tc.contains("eos_token_id")) {
        if (tc["eos_token_id"].is_arr() && !tc["eos_token_id"].arr.empty())
            cfg.eos_token_id = (int)tc["eos_token_id"][0].as_int(248044);
        else
            cfg.eos_token_id = (int)tc["eos_token_id"].as_int(248044);
    }
    if (tc.contains("rope_parameters")) {
        cfg.rope_theta = (float)tc["rope_parameters"]["rope_theta"].as_double(10000000.0);
        double prf = tc["rope_parameters"]["partial_rotary_factor"].as_double(0.25);
        cfg.rotary_dim = (int)(cfg.head_dim * prf);
    }
    if (tc.contains("ple_layer_ids") && !tc["ple_layer_ids"].arr.empty()) {
        cfg.ple_layer_idx = (int)tc["ple_layer_ids"][0].as_int(2) - 1;
    }

    // Parse quantization spec from config.json (supports mixed Q4/Q6/Q8 and gs=32/64/128!)
    int default_q_bits = 8, default_q_gs = 64;
    std::unordered_map<std::string, std::pair<int, int>> quant_overrides;
    if (cj.contains("quantization") && cj["quantization"].is_obj()) {
        const auto& qobj = cj["quantization"].obj;
        auto it_b = qobj.find("bits");
        if (it_b != qobj.end()) default_q_bits = (int)it_b->second.as_int(8);
        auto it_g = qobj.find("group_size");
        if (it_g != qobj.end()) default_q_gs = (int)it_g->second.as_int(64);
        for (const auto& kv : qobj) {
            if (kv.second.is_obj() && kv.second.contains("bits")) {
                int b = (int)kv.second["bits"].as_int(default_q_bits);
                int g = (int)kv.second["group_size"].as_int(default_q_gs);
                quant_overrides[kv.first] = {b, g};
            }
        }
    }

    // 2. Parse model.safetensors.index.json
    std::string idx_str = read_file_str(model_dir + "/model.safetensors.index.json");
    if (idx_str.empty()) {
        fprintf(stderr, "Failed to read model.safetensors.index.json\n");
        return false;
    }
    JsonValue idx_j = JsonParser::parse(idx_str);
    const auto& wm_obj = idx_j["weight_map"].obj;

    weight_map.clear();
    weight_map.reserve(wm_obj.size());
    std::unordered_map<std::string, size_t> shard_name_to_idx;
    std::vector<std::string> shard_names;

    for (const auto& kv : wm_obj) {
        weight_map[kv.first] = kv.second.as_str();
        if (is_vision_key(kv.first) || is_ple_table_key(kv.first) || is_mtp_key(kv.first)) continue;
        const std::string& sname = kv.second.as_str();
        if (shard_name_to_idx.find(sname) == shard_name_to_idx.end()) {
            shard_name_to_idx[sname] = shard_names.size();
            shard_names.push_back(sname);
        }
    }
    std::sort(shard_names.begin(), shard_names.end());
    for (size_t i = 0; i < shard_names.size(); ++i) shard_name_to_idx[shard_names[i]] = i;

    model_prefix = weight_map.count("language_model.model.embed_tokens.weight") ? "language_model.model" : "model";
    std::string lm_prefix = weight_map.count("language_model.lm_head.weight") ? "language_model.lm_head" : "lm_head";

    // 3. Parse headers & plan 64-byte-aligned per-shard arenas (fixes unaligned safetensors data_base % 16 != 0!)
    size_t page_size = (size_t)getpagesize();
    shards.resize(shard_names.size());
    std::unordered_map<std::string, TensorLoc> tensor_locs;
    tensor_locs.reserve(wm_obj.size());

    struct CopyJob { uint64_t file_off; uint64_t arena_off; uint64_t nbytes; };
    std::vector<std::vector<CopyJob>> shard_jobs(shard_names.size());
    std::vector<size_t> shard_arena_sizes(shard_names.size(), 0);

    core_weight_bytes = 0;
    total_mapped_bytes = 0;

    for (size_t i = 0; i < shard_names.size(); ++i) {
        std::string full_path = model_dir + "/" + shard_names[i];
        int fd = open(full_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "Failed to open shard %s\n", full_path.c_str());
            return false;
        }
        uint64_t hdr_len = 0;
        if (pread(fd, &hdr_len, 8, 0) != 8) { close(fd); return false; }
        std::string hdr_str(hdr_len, '\0');
        if (pread(fd, hdr_str.data(), hdr_len, 8) != (ssize_t)hdr_len) { close(fd); return false; }
        close(fd);

        JsonValue hdr = JsonParser::parse(hdr_str);
        uint64_t data_base = 8 + hdr_len;

        // Sort tensors by file offset for sequential NVMe pread!
        std::vector<std::pair<uint64_t, std::string>> ordered;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            if (is_vision_key(kv.first) || is_ple_table_key(kv.first) || is_mtp_key(kv.first)) continue;
            ordered.push_back({(uint64_t)kv.second["data_offsets"][0].as_int(), kv.first});
        }
        std::sort(ordered.begin(), ordered.end());

        uint64_t cursor = 0;
        for (const auto& [off0, key] : ordered) {
            const JsonValue& info = hdr[key];
            uint64_t off1 = (uint64_t)info["data_offsets"][1].as_int();
            uint64_t nb = off1 - off0;
            // 64-byte align EVERY tensor so Metal uint4/uint2/ushort4/float4 loads are 100% aligned!
            cursor = (cursor + 63ULL) & ~63ULL;
            TensorLoc loc;
            loc.shard_idx = i;
            loc.file_off = data_base + off0;
            loc.arena_off = cursor;
            loc.nbytes = nb;
            loc.dtype = info["dtype"].as_str();
            for (const auto& dim : info["shape"].arr) loc.shape.push_back(dim.as_int());
            shard_jobs[i].push_back({loc.file_off, loc.arena_off, nb});
            tensor_locs.emplace(key, std::move(loc));
            cursor += nb;
            core_weight_bytes += nb;
        }
        shard_arena_sizes[i] = (size_t)((cursor + page_size - 1) & ~(page_size - 1));
        total_mapped_bytes += shard_arena_sizes[i];
    }

    // 4. Parallel 12-thread F_NOCACHE pread() directly into 16KB-aligned buffers + wrap as untracked MTLBuffers
    std::atomic<bool> load_ok{true};
    std::vector<std::thread> workers;
    for (size_t i = 0; i < shard_names.size(); ++i) {
        workers.emplace_back([&, i]() {
            size_t sz = shard_arena_sizes[i];
            if (sz == 0) return;
            void* ptr = nullptr;
            if (posix_memalign(&ptr, page_size, sz) != 0 || !ptr) {
                fprintf(stderr, "posix_memalign(%zu) failed for shard %zu\n", sz, i);
                load_ok.store(false);
                return;
            }
            std::string full_path = model_dir + "/" + shard_names[i];
            int fd = open(full_path.c_str(), O_RDONLY);
            if (fd < 0) { free(ptr); load_ok.store(false); return; }
            fcntl(fd, F_NOCACHE, 1);

            for (const auto& job : shard_jobs[i]) {
                if (!pread_all(fd, (uint8_t*)ptr + job.arena_off, (size_t)job.nbytes, job.file_off)) {
                    fprintf(stderr, "pread failed in %s\n", shard_names[i].c_str());
                    close(fd);
                    free(ptr);
                    load_ok.store(false);
                    return;
                }
            }
            close(fd);
            if (lock_core) mlock(ptr, sz);

            shards[i].ptr = ptr;
            shards[i].aligned_size = sz;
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
            fprintf(stderr, "newBufferWithBytesNoCopy failed for shard %zu\n", i);
            return false;
        }
    }

    auto get_raw = [&](const std::string& key, bool required = true) -> RawTensor {
        auto it = tensor_locs.find(key);
        if (it == tensor_locs.end()) {
            if (required) fprintf(stderr, "Missing raw tensor: %s\n", key.c_str());
            return {};
        }
        const TensorLoc& l = it->second;
        RawTensor r;
        r.buf = shards[l.shard_idx].mtl_buf;
        r.off = l.arena_off;
        r.nbytes = l.nbytes;
        r.host_ptr = (const uint8_t*)shards[l.shard_idx].ptr + l.arena_off;
        return r;
    };

    auto make_extra_buf = [&](size_t bytes) -> id<MTLBuffer> {
        size_t sz = std::max<size_t>((bytes + 63ULL) & ~63ULL, 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) extra_bufs.push_back(b);
        return b;
    };

    auto get_q = [&](const std::string& prefix, bool required = true) -> QTensor {
        auto it_w = tensor_locs.find(prefix + ".weight");
        auto it_s = tensor_locs.find(prefix + ".scales");
        auto it_b = tensor_locs.find(prefix + ".biases");
        if (it_w == tensor_locs.end() || it_s == tensor_locs.end() || it_b == tensor_locs.end()) {
            if (required) fprintf(stderr, "Missing quantized tensor: %s\n", prefix.c_str());
            return {};
        }
        const TensorLoc& lw = it_w->second;
        const TensorLoc& ls = it_s->second;
        const TensorLoc& lb = it_b->second;
        QTensor q;
        q.w_buf = shards[lw.shard_idx].mtl_buf;
        q.w_off = lw.arena_off;
        q.s_buf = shards[ls.shard_idx].mtl_buf;
        q.s_off = ls.arena_off;
        q.b_buf = shards[lb.shard_idx].mtl_buf;
        q.b_off = lb.arena_off;

        int bits = default_q_bits, gs = default_q_gs;
        auto it_ov = quant_overrides.find(prefix);
        if (it_ov != quant_overrides.end()) {
            bits = it_ov->second.first;
            gs = it_ov->second.second;
        }
        q.group_size = gs;
        q.bits = bits;
        if (lw.shape.size() == 3) {
            q.num_experts = (int)lw.shape[0];
            q.out_dim = (int)lw.shape[1];
            q.in_dim = (int)(ls.shape[2] * gs);
            if (it_ov == quant_overrides.end()) q.bits = (int)((lw.shape[2] * 32) / q.in_dim);
        } else {
            q.num_experts = 1;
            q.out_dim = (int)lw.shape[0];
            q.in_dim = (int)(ls.shape[1] * gs);
            if (it_ov == quant_overrides.end()) q.bits = (int)((lw.shape[1] * 32) / q.in_dim);
        }

        // Transparently expand group_size=128 -> group_size=64 by duplicating each BF16 scale/bias entry!
        if (q.group_size == 128 && q.bits == 8) {
            size_t n_sc = (size_t)(ls.nbytes / 2);
            id<MTLBuffer> ns = make_extra_buf(n_sc * 4);
            id<MTLBuffer> nb = make_extra_buf(n_sc * 4);
            const uint16_t* src_s = (const uint16_t*)((const uint8_t*)shards[ls.shard_idx].ptr + ls.arena_off);
            const uint16_t* src_b = (const uint16_t*)((const uint8_t*)shards[lb.shard_idx].ptr + lb.arena_off);
            uint16_t* dst_s = (uint16_t*)[ns contents];
            uint16_t* dst_b = (uint16_t*)[nb contents];
            for (size_t i = 0; i < n_sc; ++i) {
                dst_s[2 * i] = src_s[i]; dst_s[2 * i + 1] = src_s[i];
                dst_b[2 * i] = src_b[i]; dst_b[2 * i + 1] = src_b[i];
            }
            q.s_buf = ns; q.s_off = 0;
            q.b_buf = nb; q.b_off = 0;
            q.group_size = 64;
        }
        return q;
    };

    auto load_hc = [&](const std::string& prefix, bool has_inj) -> HyperConnectionWeights {
        HyperConnectionWeights hc;
        hc.hc_norm = get_raw(prefix + ".hc_norm.weight");
        hc.input_mix_down = get_q(prefix + ".input_mix_weight_down");
        hc.input_mix_up = get_q(prefix + ".input_mix_weight_up");
        // oQ4e stores block_inject_weight [4, 2048] separately from input_mix_weight_down [256, 2048];
        // concatenate them into [260, 2048] so ALL fused HC kernels work identically!
        if (has_inj && hc.input_mix_down.out_dim == 256 &&
            tensor_locs.find(prefix + ".block_inject_weight.weight") != tensor_locs.end()) {
            const TensorLoc& dw = tensor_locs[prefix + ".input_mix_weight_down.weight"];
            const TensorLoc& ds = tensor_locs[prefix + ".input_mix_weight_down.scales"];
            const TensorLoc& db = tensor_locs[prefix + ".input_mix_weight_down.biases"];
            const TensorLoc& iw = tensor_locs[prefix + ".block_inject_weight.weight"];
            const TensorLoc& is = tensor_locs[prefix + ".block_inject_weight.scales"];
            const TensorLoc& ib = tensor_locs[prefix + ".block_inject_weight.biases"];
            id<MTLBuffer> cw = make_extra_buf(dw.nbytes + iw.nbytes);
            id<MTLBuffer> cs = make_extra_buf(ds.nbytes + is.nbytes);
            id<MTLBuffer> cb = make_extra_buf(db.nbytes + ib.nbytes);
            std::memcpy((uint8_t*)[cw contents], (const uint8_t*)shards[dw.shard_idx].ptr + dw.arena_off, dw.nbytes);
            std::memcpy((uint8_t*)[cw contents] + dw.nbytes, (const uint8_t*)shards[iw.shard_idx].ptr + iw.arena_off, iw.nbytes);
            std::memcpy((uint8_t*)[cs contents], (const uint8_t*)shards[ds.shard_idx].ptr + ds.arena_off, ds.nbytes);
            std::memcpy((uint8_t*)[cs contents] + ds.nbytes, (const uint8_t*)shards[is.shard_idx].ptr + is.arena_off, is.nbytes);
            std::memcpy((uint8_t*)[cb contents], (const uint8_t*)shards[db.shard_idx].ptr + db.arena_off, db.nbytes);
            std::memcpy((uint8_t*)[cb contents] + db.nbytes, (const uint8_t*)shards[ib.shard_idx].ptr + ib.arena_off, ib.nbytes);
            hc.input_mix_down.w_buf = cw; hc.input_mix_down.w_off = 0;
            hc.input_mix_down.s_buf = cs; hc.input_mix_down.s_off = 0;
            hc.input_mix_down.b_buf = cb; hc.input_mix_down.b_off = 0;
            hc.input_mix_down.out_dim = 260;
        }
        return hc;
    };

    auto load_moe = [&](const std::string& prefix) -> MoeWeights {
        MoeWeights m;
        m.gate_bf16 = get_raw(prefix + ".gate.weight");
        m.switch_gate = get_q(prefix + ".switch_mlp.gate_proj");
        m.switch_up = get_q(prefix + ".switch_mlp.up_proj");
        m.switch_down = get_q(prefix + ".switch_mlp.down_proj");
        m.shared_gate = get_q(prefix + ".shared_expert.gate_proj");
        m.shared_up = get_q(prefix + ".shared_expert.up_proj");
        m.shared_down = get_q(prefix + ".shared_expert.down_proj");
        m.shared_expert_gate = get_q(prefix + ".shared_expert_gate");
        return m;
    };

    auto load_full_attn = [&](const std::string& prefix) -> FullAttnWeights {
        FullAttnWeights a;
        a.q_proj = get_q(prefix + ".q_proj");
        a.k_proj = get_q(prefix + ".k_proj");
        a.v_proj = get_q(prefix + ".v_proj");
        a.o_proj = get_q(prefix + ".o_proj");
        a.q_norm = get_raw(prefix + ".q_norm.weight");
        a.k_norm = get_raw(prefix + ".k_norm.weight");
        a.indexer_qk_proj = get_q(prefix + ".indexer.index_qk_proj");
        a.indexer_q_norm = get_raw(prefix + ".indexer.q_layernorm.weight");
        a.indexer_k_norm = get_raw(prefix + ".indexer.k_layernorm.weight");
        return a;
    };

    // 5. Bind all text tensors
    embed_tokens = get_q(model_prefix + ".embed_tokens");
    final_hc_mixer = load_hc(model_prefix + ".hyper_connection_mixer", false);
    lm_head = get_q(lm_prefix);

    layers.resize(cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        std::string lp = model_prefix + ".layers." + std::to_string(i);
        auto& L = layers[i];
        L.is_linear = (tc["layer_types"][i].as_str() == "linear_attention");
        L.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
        L.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);
        L.mlp = load_moe(lp + ".mlp");

        if (L.is_linear) {
            std::string ap = lp + ".linear_attn";
            L.linear_attn.in_proj_qkv = get_q(ap + ".in_proj_qkv");
            L.linear_attn.in_proj_z = get_q(ap + ".in_proj_z");
            L.linear_attn.in_proj_a = get_q(ap + ".in_proj_a");
            L.linear_attn.in_proj_b = get_q(ap + ".in_proj_b");
            L.linear_attn.conv1d_weight = get_raw(ap + ".conv1d.weight");
            L.linear_attn.A_log = get_raw(ap + ".A_log");
            L.linear_attn.dt_bias = get_raw(ap + ".dt_bias");
            L.linear_attn.norm_weight = get_raw(ap + ".norm.weight");
            L.linear_attn.out_proj = get_q(ap + ".out_proj");
        } else {
            L.self_attn = load_full_attn(lp + ".self_attn");
        }

        if (i == cfg.ple_layer_idx) {
            std::string pp = lp + ".ple";
            L.ple.present = true;
            L.ple.key_proj = get_q(pp + ".key_proj");
            L.ple.value_proj = get_q(pp + ".value_proj");
            L.ple.norm_key = get_raw(pp + ".norm_key.weight");
            L.ple.norm_query = get_raw(pp + ".norm_query.weight");
            L.ple.norm_conv = get_raw(pp + ".norm_conv.weight");
            L.ple.conv1d_weight = get_raw(pp + ".conv1d.weight");
        }
    }

    // 6. Auto-detect delta-norm (1 + w) convention from first full-attention indexer k_layernorm & fold +1.0 in-place!
    moe_bits = !layers.empty() ? layers[0].mlp.switch_gate.bits : 8;
    moe_is_q4 = (moe_bits == 4);
    lm_head_is_q6 = (lm_head.bits == 6);
    delta_norms = false;
    for (int i = 0; i < cfg.num_layers; ++i) {
        if (!layers[i].is_linear && layers[i].self_attn.indexer_k_norm.host_ptr) {
            const RawTensor& rt = layers[i].self_attn.indexer_k_norm;
            size_t n = (size_t)(rt.nbytes / 2);
            const uint16_t* p = (const uint16_t*)rt.host_ptr;
            double sum = 0.0;
            for (size_t j = 0; j < n; ++j) sum += bf16_u16_to_f32(p[j]);
            delta_norms = (n > 0 && (sum / (double)n) < 0.5);
            break;
        }
    }
    if (delta_norms) {
        auto fold_plus_one = [](const RawTensor& rt) {
            if (!rt.host_ptr || rt.nbytes == 0) return;
            uint16_t* p = const_cast<uint16_t*>((const uint16_t*)rt.host_ptr);
            size_t n = (size_t)(rt.nbytes / 2);
            for (size_t j = 0; j < n; ++j) p[j] = f32_to_bf16_u16(bf16_u16_to_f32(p[j]) + 1.0f);
        };
        fold_plus_one(final_hc_mixer.hc_norm);
        for (int i = 0; i < cfg.num_layers; ++i) {
            fold_plus_one(layers[i].attn_hc.hc_norm);
            fold_plus_one(layers[i].mlp_hc.hc_norm);
            if (!layers[i].is_linear) {
                fold_plus_one(layers[i].self_attn.q_norm);
                fold_plus_one(layers[i].self_attn.k_norm);
                fold_plus_one(layers[i].self_attn.indexer_q_norm);
                fold_plus_one(layers[i].self_attn.indexer_k_norm);
            }
            if (layers[i].ple.present) {
                fold_plus_one(layers[i].ple.norm_key);
                fold_plus_one(layers[i].ple.norm_query);
                fold_plus_one(layers[i].ple.norm_conv);
            }
        }
    }

    return true;
}

} // namespace baremetal::qwen4
