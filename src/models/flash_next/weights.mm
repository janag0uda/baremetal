#import "weights.hpp"
#import "../../core/json.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace baremetal::flash_next {
using baremetal::JsonValue;
using baremetal::JsonParser;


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

} // namespace

ModelWeights::~ModelWeights() {
    for (auto& s : shards) {
        s.mtl_buf = nil;
        if (s.ptr && s.ptr != MAP_FAILED) {
            munmap(s.ptr, s.aligned_size);
        }
        if (s.fd >= 0) close(s.fd);
    }
}

bool ModelWeights::load(const std::string& model_dir, MtlDevHandle device, bool warm_pages) {
    // 1. Parse config.json
    std::string cfg_str = read_file_str(model_dir + "/config.json");
    if (cfg_str.empty()) {
        fprintf(stderr, "Failed to read config.json in %s\n", model_dir.c_str());
        return false;
    }
    JsonValue cj = JsonParser::parse(cfg_str);
    const JsonValue& tc = cj["text_config"];
    cfg.hidden_size = (int)tc["hidden_size"].as_int(2560);
    cfg.hc_count = (int)tc["hc_count"].as_int(4);
    cfg.hc_lowrank = (int)tc["hc_lowrank"].as_int(320);
    cfg.num_layers = (int)tc["num_hidden_layers"].as_int(48);
    cfg.vocab_size = (int)tc["vocab_size"].as_int(248320);
    cfg.num_attn_heads = (int)tc["num_attention_heads"].as_int(24);
    cfg.num_kv_heads = (int)tc["num_key_value_heads"].as_int(2);
    cfg.head_dim = (int)tc["head_dim"].as_int(256);
    cfg.rms_norm_eps = (float)tc["rms_norm_eps"].as_double(1e-6);
    cfg.linear_num_k_heads = (int)tc["linear_num_key_heads"].as_int(16);
    cfg.linear_num_v_heads = (int)tc["linear_num_value_heads"].as_int(48);
    cfg.linear_k_dim = (int)tc["linear_key_head_dim"].as_int(128);
    cfg.linear_v_dim = (int)tc["linear_value_head_dim"].as_int(128);
    cfg.linear_conv_k = (int)tc["linear_conv_kernel_dim"].as_int(4);
    cfg.num_experts = (int)tc["num_experts"].as_int(512);
    cfg.top_k = (int)tc["num_experts_per_tok"].as_int(10);
    cfg.moe_inter_size = (int)tc["moe_intermediate_size"].as_int(640);
    cfg.shared_inter_size = (int)tc["shared_expert_intermediate_size"].as_int(640);
    cfg.indexer_n_heads = (int)tc["indexer_n_heads"].as_int(4);
    cfg.indexer_kv_heads = (int)tc["indexer_kv_heads"].as_int(1);
    cfg.indexer_head_dim = (int)tc["indexer_head_dim"].as_int(128);
    cfg.indexer_budget = (int)tc["indexer_budget"].as_int(2048);
    cfg.indexer_compress_ratio = (int)tc["indexer_compress_ratio"].as_int(4);
    cfg.eos_token_id = (int)tc["eos_token_id"].as_int(248044);
    if (tc.contains("rope_parameters")) {
        cfg.rope_theta = (float)tc["rope_parameters"]["rope_theta"].as_double(10000000.0);
        double prf = tc["rope_parameters"]["partial_rotary_factor"].as_double(0.25);
        cfg.rotary_dim = (int)(cfg.head_dim * prf);
    }
    if (tc.contains("ple_layer_ids") && !tc["ple_layer_ids"].arr.empty()) {
        cfg.ple_layer_idx = (int)tc["ple_layer_ids"][0].as_int(2) - 1;
    }

    // 2. Parse model.safetensors.index.json
    std::string idx_str = read_file_str(model_dir + "/model.safetensors.index.json");
    if (idx_str.empty()) {
        fprintf(stderr, "Failed to read model.safetensors.index.json\n");
        return false;
    }
    JsonValue idx_j = JsonParser::parse(idx_str);
    const auto& weight_map = idx_j["weight_map"].obj;

    // Collect only shards needed for language_model.* (skip vision_tower!)
    std::unordered_map<std::string, size_t> shard_name_to_idx;
    std::vector<std::string> shard_names;
    for (const auto& kv : weight_map) {
        if (kv.first.rfind("language_model.", 0) != 0) continue;
        const std::string& sname = kv.second.as_str();
        if (shard_name_to_idx.find(sname) == shard_name_to_idx.end()) {
            shard_name_to_idx[sname] = shard_names.size();
            shard_names.push_back(sname);
        }
    }

    // 3. Zero-copy mmap each shard & wrap in MTLBuffer (16KB page aligned)
    size_t page_size = (size_t)getpagesize();
    shards.resize(shard_names.size());
    std::unordered_map<std::string, TensorLoc> tensor_locs;
    tensor_locs.reserve(weight_map.size());

    total_mapped_bytes = 0;
    for (size_t i = 0; i < shard_names.size(); ++i) {
        std::string full_path = model_dir + "/" + shard_names[i];
        int fd = open(full_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "Failed to open shard %s\n", full_path.c_str());
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            return false;
        }
        size_t fsize = (size_t)st.st_size;
        size_t aligned = (fsize + page_size - 1) & ~(page_size - 1);
        void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            perror("mmap shard");
            close(fd);
            return false;
        }

        id<MTLBuffer> mbuf = [device newBufferWithBytesNoCopy:ptr
                                                       length:aligned
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        if (!mbuf) {
            fprintf(stderr, "newBufferWithBytesNoCopy failed for %s\n", shard_names[i].c_str());
            munmap(ptr, aligned);
            close(fd);
            return false;
        }

        shards[i].fd = fd;
        shards[i].ptr = ptr;
        shards[i].file_size = fsize;
        shards[i].aligned_size = aligned;
        shards[i].mtl_buf = mbuf;
        total_mapped_bytes += fsize;

        // Parse safetensors header right from mmap
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, ptr, 8);
        JsonValue hdr = JsonParser::parse((const char*)ptr + 8, (size_t)hdr_len);
        uint64_t data_base = 8 + hdr_len;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            if (kv.first.rfind("language_model.", 0) != 0) continue;
            const JsonValue& info = kv.second;
            TensorLoc loc;
            loc.shard_idx = i;
            uint64_t off0 = (uint64_t)info["data_offsets"][0].as_int();
            uint64_t off1 = (uint64_t)info["data_offsets"][1].as_int();
            loc.abs_off = data_base + off0;
            loc.nbytes = off1 - off0;
            loc.dtype = info["dtype"].as_str();
            for (const auto& dim : info["shape"].arr) loc.shape.push_back(dim.as_int());
            tensor_locs.emplace(kv.first, std::move(loc));
        }
    }

    // Optional parallel page warm-up (MADV_WILLNEED + touch across 16 threads)
    if (warm_pages) {
        size_t n_threads = std::min<size_t>(16, shards.size());
        std::vector<std::thread> workers;
        for (size_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([&, t]() {
                volatile uint8_t sink = 0;
                for (size_t i = t; i < shards.size(); i += n_threads) {
                    madvise(shards[i].ptr, shards[i].file_size, MADV_WILLNEED);
                    const uint8_t* p = (const uint8_t*)shards[i].ptr;
                    for (size_t off = 0; off < shards[i].file_size; off += page_size) {
                        sink ^= p[off];
                    }
                }
                (void)sink;
            });
        }
        for (auto& w : workers) w.join();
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
        r.off = l.abs_off;
        r.nbytes = l.nbytes;
        r.host_ptr = (const uint8_t*)shards[l.shard_idx].ptr + l.abs_off;
        return r;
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
        q.w_off = lw.abs_off;
        q.s_buf = shards[ls.shard_idx].mtl_buf;
        q.s_off = ls.abs_off;
        q.b_buf = shards[lb.shard_idx].mtl_buf;
        q.b_off = lb.abs_off;
        q.group_size = 64;
        if (lw.shape.size() == 3) {
            q.num_experts = (int)lw.shape[0];
            q.out_dim = (int)lw.shape[1];
            q.in_dim = (int)(ls.shape[2] * 64);
            q.bits = (int)((lw.shape[2] * 32) / q.in_dim);
        } else {
            q.num_experts = 1;
            q.out_dim = (int)lw.shape[0];
            q.in_dim = (int)(ls.shape[1] * 64);
            q.bits = (int)((lw.shape[1] * 32) / q.in_dim);
        }
        return q;
    };

    auto load_hc = [&](const std::string& prefix, bool has_inject) -> HyperConnectionWeights {
        HyperConnectionWeights hc;
        hc.hc_norm = get_raw(prefix + ".hc_norm.weight");
        hc.input_mix_down = get_q(prefix + ".input_mix_weight_down");
        hc.input_mix_up = get_q(prefix + ".input_mix_weight_up");
        if (has_inject) hc.block_inject_weight = get_raw(prefix + ".block_inject_weight.weight");
        return hc;
    };

    auto load_moe = [&](const std::string& prefix) -> MoeWeights {
        MoeWeights m;
        m.gate = get_q(prefix + ".gate");
        m.switch_gate = get_q(prefix + ".switch_mlp.gate_proj");
        m.switch_up = get_q(prefix + ".switch_mlp.up_proj");
        m.switch_down = get_q(prefix + ".switch_mlp.down_proj");
        m.shared_gate = get_q(prefix + ".shared_expert.gate_proj");
        m.shared_up = get_q(prefix + ".shared_expert.up_proj");
        m.shared_down = get_q(prefix + ".shared_expert.down_proj");
        m.shared_expert_gate = get_raw(prefix + ".shared_expert_gate.weight");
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

    // 4. Bind all language_model tensors
    embed_tokens = get_q("language_model.model.embed_tokens");
    final_hc_mixer = load_hc("language_model.model.hyper_connection_mixer", false);
    lm_head = get_q("language_model.lm_head");

    layers.resize(cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        std::string lp = "language_model.model.layers." + std::to_string(i);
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
            RawTensor rm = get_raw(pp + ".ple_embedding.layer_multipliers");
            RawTensor rs = get_raw(pp + ".ple_embedding.ngram_heads_vocab_sizes");
            RawTensor ro = get_raw(pp + ".ple_embedding.ngram_heads_offsets");
            if (rm.host_ptr) std::memcpy(L.ple.layer_multipliers, rm.host_ptr, sizeof(L.ple.layer_multipliers));
            if (rs.host_ptr) std::memcpy(L.ple.head_vocab_sizes, rs.host_ptr, sizeof(L.ple.head_vocab_sizes));
            if (ro.host_ptr) std::memcpy(L.ple.head_offsets, ro.host_ptr, sizeof(L.ple.head_offsets));
        }
    }

    // 5. Bind MTP weights if present
    if (tensor_locs.count("language_model.mtp.fc_embedding.weight")) {
        mtp.present = true;
        mtp.pre_fc_norm_embedding = get_raw("language_model.mtp.pre_fc_norm_embedding.weight");
        mtp.pre_fc_norm_hidden = get_raw("language_model.mtp.pre_fc_norm_hidden.weight");
        mtp.fc_embedding = get_q("language_model.mtp.fc_embedding");
        mtp.fc_hidden = get_q("language_model.mtp.fc_hidden");
        mtp.final_hc = load_hc("language_model.mtp.hyper_connection_mixer", false);
        std::string mp = "language_model.mtp.layers.0";
        mtp.layer.is_linear = false;
        mtp.layer.attn_hc = load_hc(mp + ".attn_hyper_connection", true);
        mtp.layer.mlp_hc = load_hc(mp + ".mlp_hyper_connection", true);
        mtp.layer.self_attn = load_full_attn(mp + ".self_attn");
        mtp.layer.mlp = load_moe(mp + ".mlp");
    }

    return true;
}

} // namespace baremetal::flash_next
