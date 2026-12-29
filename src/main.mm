#import "core/engine.hpp"
#import "core/http_server.hpp"
#import "models/acemusic/engine.hpp"
#import <Foundation/Foundation.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;

// Auto-sync Pi coding agent (~/.pi/agent/models.json & settings.json) when a baremetal
// LLM server becomes READY on a port already configured as a Pi provider (e.g. :8081).
static void sync_pi_agent_config(const std::string& model_name, int port, int max_ctx, bool supports_vision) {
    @autoreleasepool {
        NSString* piDir = [NSHomeDirectory() stringByAppendingPathComponent:@".pi/agent"];
        NSString* modelsPath = [piDir stringByAppendingPathComponent:@"models.json"];
        NSData* mData = [NSData dataWithContentsOfFile:modelsPath];
        if (!mData) return;

        NSError* err = nil;
        id parsed = [NSJSONSerialization JSONObjectWithData:mData options:NSJSONReadingMutableContainers error:&err];
        if (![parsed isKindOfClass:[NSMutableDictionary class]]) return;
        NSMutableDictionary* root = (NSMutableDictionary*)parsed;
        NSMutableDictionary* providers = root[@"providers"];
        if (![providers isKindOfClass:[NSMutableDictionary class]]) return;

        NSString* needle1 = [NSString stringWithFormat:@"127.0.0.1:%d", port];
        NSString* needle2 = [NSString stringWithFormat:@"localhost:%d", port];
        NSString* matchedProvider = nil;
        NSMutableDictionary* matchedProvDict = nil;
        for (NSString* key in providers) {
            id val = providers[key];
            if (![val isKindOfClass:[NSMutableDictionary class]]) continue;
            NSString* baseUrl = val[@"baseUrl"];
            if ([baseUrl isKindOfClass:[NSString class]] &&
                ([baseUrl containsString:needle1] || [baseUrl containsString:needle2])) {
                matchedProvider = key;
                matchedProvDict = (NSMutableDictionary*)val;
                break;
            }
        }
        if (!matchedProvider || !matchedProvDict) return;

        NSString* modelId = [NSString stringWithUTF8String:model_name.c_str()];
        NSString* displayName = [NSString stringWithFormat:@"Baremetal %@ (M1 Ultra Metal)", modelId];
        NSArray* inputs = supports_vision ? @[@"text", @"image"] : @[@"text"];
        NSNumber* ctxNum = @(std::max(max_ctx, 4096));

        NSMutableArray* models = matchedProvDict[@"models"];
        if (![models isKindOfClass:[NSMutableArray class]]) {
            models = [NSMutableArray array];
            matchedProvDict[@"models"] = models;
        }

        NSMutableDictionary* existing = nil;
        for (id item in models) {
            if ([item isKindOfClass:[NSMutableDictionary class]] &&
                [item[@"id"] isKindOfClass:[NSString class]] &&
                [item[@"id"] isEqualToString:modelId]) {
                existing = (NSMutableDictionary*)item;
                break;
            }
        }
        if (existing) {
            existing[@"name"] = displayName;
            existing[@"input"] = inputs;
            existing[@"contextWindow"] = ctxNum;
        } else {
            NSMutableDictionary* entry = [@{
                @"id": modelId,
                @"name": displayName,
                @"reasoning": @YES,
                @"input": inputs,
                @"contextWindow": ctxNum,
                @"maxTokens": @(32768),
                @"cost": @{@"input": @0, @"output": @0, @"cacheRead": @0, @"cacheWrite": @0},
                @"thinkingLevelMap": @{
                    @"minimal": @"low",
                    @"low": @"low",
                    @"medium": @"high",
                    @"high": @"high",
                    @"xhigh": @"xhigh",
                    @"max": @"xhigh"
                }
            } mutableCopy];
            [models insertObject:entry atIndex:0];
        }

        NSJSONWritingOptions wopts = NSJSONWritingPrettyPrinted;
        if (@available(macOS 10.15, *)) {
            wopts |= NSJSONWritingWithoutEscapingSlashes;
        }
        NSData* outModels = [NSJSONSerialization dataWithJSONObject:root options:wopts error:&err];
        if (outModels) {
            [outModels writeToFile:modelsPath options:NSDataWritingAtomic error:&err];
        }

        NSString* settingsPath = [piDir stringByAppendingPathComponent:@"settings.json"];
        NSData* sData = [NSData dataWithContentsOfFile:settingsPath];
        if (sData) {
            id sParsed = [NSJSONSerialization JSONObjectWithData:sData options:NSJSONReadingMutableContainers error:&err];
            if ([sParsed isKindOfClass:[NSMutableDictionary class]]) {
                NSMutableDictionary* settings = (NSMutableDictionary*)sParsed;
                NSString* defProv = settings[@"defaultProvider"];
                if ([defProv isKindOfClass:[NSString class]] && [defProv isEqualToString:matchedProvider]) {
                    settings[@"defaultModel"] = modelId;
                    NSData* outSettings = [NSJSONSerialization dataWithJSONObject:settings options:wopts error:&err];
                    if (outSettings) {
                        [outSettings writeToFile:settingsPath options:NSDataWritingAtomic error:&err];
                    }
                }
            }
        }

        fprintf(stderr, "[baremetal-server] Synced Pi config (~/.pi/agent): provider=%s model=%s (ctx=%d, vision=%s)\n",
                [matchedProvider UTF8String], model_name.c_str(), max_ctx, supports_vision ? "yes" : "no");
        fflush(stderr);
    }
}

static void print_usage(const char* prog) {
    fprintf(stderr,
        "baremetal — Unified Bare-Metal Apple Silicon (M1 Ultra) Metal 3.0 LLM Engine\n"
        "Auto-detects and runs Qwen4-35B-A3B (qwen4_moe), Qwen3.8-Flash-Next (qwen4_exp), & NemoChonk-Nano-95B-A7B (nemochonk)\n"
        "\nUsage: %s --model <dir> [options]\n"
        "Common options:\n"
        "  --model <dir>       Model directory (auto-detects architecture from config.json)\n"
        "  --prompt <text>     Prompt text for CLI generation\n"
        "  --raw               Raw completion mode (no chat template)\n"
        "  --chat              Apply chat template\n"
        "  --no-think          Skip reasoning tokens in chat mode\n"
        "  --max-tokens <n>    Max tokens to generate (default: 128)\n"
        "  --runs <n>          Number of repeated generation runs (default: 1)\n"
        "  --ctx <n>           Max KV context length (default: 8192/16384 CLI, 131072 --serve)\n"
        "  --max-seq <n>       Alias for --ctx\n"
        "  --quiet             Suppress token output during CLI runs\n"
        "  --warm / --no-warm  Force or skip initial weight page warm-up\n"
        "  --prefill-bound-ms <n> Cap prefill command buffer duration in ms (default: 2000, 0 = unbounded)\n"
        "  --keep-alive <sec>  MTLResidencySet keep-alive timeout in seconds (default: 120 --serve, 0 CLI)\n"
        "  --kernel-dir <dir>  Override Metal shader directory\n"
        "  --bench             Run standardized benchmark suite (oracles + 256-tok chat + ~1371-tok prefill)\n"
        "  --profile           Run per-component GPU breakdown on single-token decode\n"
        "\nServer options:\n"
        "  --serve             Run OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health)\n"
        "  --host <ip>         Bind host for --serve (default: 127.0.0.1)\n"
        "  --port <n>          Bind port for --serve (default: 8081)\n"
        "  --showcase <file>   Optional showcase.html path for GET /\n"
        "\nQwen4-35B-A3B options:\n"
        "  --lock / --no-lock  mlock() core text weights (default: on)\n"
        "  --ple-io <mode>     PLE n-gram I/O mode: mmap (default) or ram\n"
        "  --kv <dtype>        KV cache precision: fp16 (default) or int8\n"
        "  --dflash <dir>      DFlash 2 drafter dir (auto-enabled if RadixArk/Qwen4-35B-A3B-Dflash2 exists)\n"
        "  --no-dflash         Disable DFlash 2 speculative decoding\n"
        "  --tree              Enable DFlash 2 8-node best-first tree verification (Muse-Glimmer)\n"
        "  --no-tree           Use linear chain DFlash 2 verification (default for 8-bit oQ8e)\n"
        "  --prefix-cache <d>  Persist KV/prefix checkpoints to directory <d> across restarts\n"
        "  --no-prefix-cache   Disable default on-disk prefix cache in --serve mode\n"
        "\nQwen3.8-Flash-Next options:\n"
        "  --mtp <k>           MTP speculative draft depth (default: 3, 0 = disabled)\n"
        "  --no-engram         Disable SSD Engram table lookups\n"
        "\nACE-Music-V1-Flash options:\n"
        "  --caption <text>    Music style / caption prompt\n"
        "  --lyrics <text>     Lyrics text (or --lyrics-file <path>)\n"
        "  --duration <sec>    Target duration in seconds (default: auto)\n"
        "  --bpm <n>           Force tempo BPM\n"
        "  --key <str>         Force key/scale (e.g. 'C minor')\n"
        "  --time-sig <str>    Force time signature (e.g. '4/4')\n"
        "  --lang <code>       Vocal language code (e.g. 'hi', 'en', 'zxx')\n"
        "  --seed <n>          RNG seed\n"
        "  --loop-depth <1..3> LM loop depth (default: 2)\n"
        "  --abc               Enable ABC score generation stage\n"
        "  --sampler <name>    DiT ODE sampler: ab3 (default), euler16, euler50\n"
        "  --dit-steps <n>     DiT flow steps (default: 15)\n"
        "  --cfg <f>           CFG/APG guidance scale (default: 1.0)\n"
        "  --redo <n>          Streaming overlap redo frames: 12, 16 (default), 32\n"
        "  --whole-song        Disable streaming windows (full-context DiT)\n"
        "  --instrumental      Force instrumental track\n"
        "  --out <wav>         Output 24-bit mastered WAV path (default: ace_out.wav)\n",
        prog);
}

struct BenchRunOut {
    std::string text;
    int prompt_tokens = 0;
    int total_gen_tokens = 0; // including first_token
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double aux_ms = 0.0;
    uint64_t aux_hits = 0;
    uint64_t aux_misses = 0;
    baremetal::StreamStats ss{};
};

static BenchRunOut run_once(baremetal::ModelEngine& eng,
                            const baremetal::EngineInfo& info,
                            const std::vector<int32_t>& ids,
                            int max_tokens,
                            bool print_stream,
                            const std::vector<baremetal::ImageData>& images = {}) {
    BenchRunOut out;
    out.prompt_tokens = (int)ids.size();
    eng.reset();

    uint64_t ah0 = eng.aux_hits();
    uint64_t am0 = eng.aux_misses();

    auto tp0 = Clock::now();
    baremetal::PrefillResult pf = images.empty()
        ? eng.prefill(ids)
        : eng.prefill_multimodal(ids, images);
    auto tp1 = Clock::now();
    if (pf.expanded_prompt_tokens > 0) out.prompt_tokens = pf.expanded_prompt_tokens;
    out.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    int32_t first_tok = pf.first_token;
    bool hit_eos = (first_tok == info.eos_token_id || first_tok == info.im_end_token_id);
    if (!hit_eos) {
        out.total_gen_tokens = 1;
        std::string piece = eng.tokenizer().decode_token(first_tok);
        out.text += piece;
        if (print_stream) {
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }
    }

    auto td0 = Clock::now();
    if (!hit_eos && max_tokens > 1) {
        out.ss = eng.generate_stream(
            first_tok, max_tokens - 1, info.eos_token_id, info.im_end_token_id, {},
            [&](int32_t tok) -> bool {
                out.total_gen_tokens++;
                std::string piece = eng.tokenizer().decode_token(tok);
                out.text += piece;
                if (print_stream) {
                    fwrite(piece.data(), 1, piece.size(), stdout);
                    fflush(stdout);
                }
                return true;
            });
    }
    auto td1 = Clock::now();
    out.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    out.aux_ms = pf.aux_ms + out.ss.aux_ms;
    out.aux_hits = eng.aux_hits() - ah0;
    out.aux_misses = eng.aux_misses() - am0;
    return out;
}

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    std::string home = home_env ? std::string(home_env) : std::string(".");

    baremetal::LoadOptions lopts;
    lopts.model_dir = home + "/.mlx-serve/models/zviratko/Qwen4-35B-A3B-Uncensored-oQ8e-mtp";
    lopts.dflash_dir = home + "/.mlx-serve/models/RadixArk/Qwen4-35B-A3B-Dflash2";

    std::string showcase_path = baremetal::executable_dir() + "/showcase.html";
    std::string prompt = "The capital of France is";
    std::string host = "127.0.0.1";
    int port = 8081;
    int max_tokens = 128;
    int bench_runs = 1;
    bool ctx_set = false;
    bool warm_set = false;
    bool keep_alive_set = false;
    bool mtp_set = false;
    bool dflash_disabled = false;
    bool dflash_explicit = false;
    bool raw_mode = false;
    bool chat_mode = false;
    bool no_think = false;
    bool run_bench = false;
    bool run_profile = false;
    bool serve = false;
    bool quiet = false;
    std::vector<std::string> image_paths;

    // ACE-Music CLI options
    baremetal::acemusic::MusicGenRequest mreq;
    mreq.out_wav_path = "ace_out.wav";
    bool has_music_cli = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!strcmp(a, "--model") && i + 1 < argc) lopts.model_dir = argv[++i];
        else if (!strcmp(a, "--kernel-dir") && i + 1 < argc) lopts.kernel_dir = argv[++i];
        else if (!strcmp(a, "--showcase") && i + 1 < argc) showcase_path = argv[++i];
        else if (!strcmp(a, "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(a, "--image") && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (!strcmp(a, "--raw")) raw_mode = true;
        else if (!strcmp(a, "--chat")) chat_mode = true;
        else if (!strcmp(a, "--no-think")) no_think = true;
        else if (!strcmp(a, "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((!strcmp(a, "--ctx") || !strcmp(a, "--max-seq")) && i + 1 < argc) { lopts.max_ctx = atoi(argv[++i]); ctx_set = true; }
        else if (!strcmp(a, "--runs") && i + 1 < argc) bench_runs = std::max(1, atoi(argv[++i]));
        else if (!strcmp(a, "--serve")) serve = true;
        else if (!strcmp(a, "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(a, "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(a, "--bench")) run_bench = true;
        else if (!strcmp(a, "--profile")) run_profile = true;
        else if (!strcmp(a, "--lock")) lopts.lock_core = true;
        else if (!strcmp(a, "--no-lock")) lopts.lock_core = false;
        else if (!strcmp(a, "--ple-io") && i + 1 < argc) lopts.ple_ram = (!strcmp(argv[++i], "ram"));
        else if (!strcmp(a, "--kv") && i + 1 < argc) lopts.kv_int8 = (!strcmp(argv[++i], "int8"));
        else if (!strcmp(a, "--dflash") && i + 1 < argc) { lopts.dflash_dir = argv[++i]; dflash_disabled = false; dflash_explicit = true; }
        else if (!strcmp(a, "--no-dflash")) { dflash_disabled = true; dflash_explicit = false; lopts.dflash_dir.clear(); }
        else if (!strcmp(a, "--tree")) lopts.use_dflash_tree = true;
        else if (!strcmp(a, "--no-tree")) lopts.use_dflash_tree = false;
        else if (!strcmp(a, "--prefix-cache") && i + 1 < argc) lopts.prefix_cache_dir = argv[++i];
        else if (!strcmp(a, "--no-prefix-cache")) lopts.prefix_cache_dir = "-";
        else if (!strcmp(a, "--mtp") && i + 1 < argc) { lopts.mtp_k = atoi(argv[++i]); mtp_set = true; }
        else if (!strcmp(a, "--no-engram")) lopts.disable_engram = true;
        else if (!strcmp(a, "--warm")) { lopts.warm_pages = true; warm_set = true; }
        else if (!strcmp(a, "--no-warm")) { lopts.warm_pages = false; warm_set = true; }
        else if (!strcmp(a, "--prefill-bound-ms") && i + 1 < argc) lopts.prefill_bound_ms = atoi(argv[++i]);
        else if (!strcmp(a, "--keep-alive") && i + 1 < argc) { lopts.keep_alive_sec = atof(argv[++i]); keep_alive_set = true; }
        else if (!strcmp(a, "--caption") && i + 1 < argc) { mreq.caption = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--lyrics") && i + 1 < argc) { mreq.lyrics = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--lyrics-file") && i + 1 < argc) {
            std::ifstream lf(argv[++i]);
            if (lf) mreq.lyrics.assign((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
            has_music_cli = true;
        }
        else if (!strcmp(a, "--duration") && i + 1 < argc) { mreq.duration = atof(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--bpm") && i + 1 < argc) { mreq.bpm = atof(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--key") && i + 1 < argc) { mreq.keyscale = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--time-sig") && i + 1 < argc) { mreq.timesignature = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--lang") && i + 1 < argc) { mreq.language = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--seed") && i + 1 < argc) { mreq.seed = atoll(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--loop-depth") && i + 1 < argc) { mreq.loop_depth = atoi(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--abc")) { mreq.use_abc = true; has_music_cli = true; }
        else if (!strcmp(a, "--sampler") && i + 1 < argc) { mreq.sampler = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--dit-steps") && i + 1 < argc) { mreq.dit_steps = atoi(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--cfg") && i + 1 < argc) { mreq.cfg_scale = (float)atof(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--redo") && i + 1 < argc) { mreq.redo = atoi(argv[++i]); has_music_cli = true; }
        else if (!strcmp(a, "--whole-song")) { mreq.streaming = false; has_music_cli = true; }
        else if (!strcmp(a, "--instrumental")) { mreq.instrumental = true; has_music_cli = true; }
        else if (!strcmp(a, "--out") && i + 1 < argc) { mreq.out_wav_path = argv[++i]; has_music_cli = true; }
        else if (!strcmp(a, "--quiet")) quiet = true;
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { print_usage(argv[0]); return 0; }
        else {
            fprintf(stderr, "Unknown option: %s (use --help)\n", a);
            return 1;
        }
    }

    baremetal::ModelArch arch = baremetal::detect_arch(lopts.model_dir);
    if (arch == baremetal::ModelArch::Unknown) {
        fprintf(stderr, "[baremetal] Cannot detect architecture from %s/config.json\n", lopts.model_dir.c_str());
        return 1;
    }

    if (arch == baremetal::ModelArch::MuseGlimmer && !dflash_disabled) {
        if (!dflash_explicit) {
            lopts.dflash_dir.clear();
            const std::vector<std::string> mg_cands = {
                lopts.model_dir + "/assistant",
                home + "/.mlx-serve/models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-8bit",
                home + "/.mlx-serve/models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"
            };
            for (const auto& cand : mg_cands) {
                if (access((cand + "/model.safetensors").c_str(), R_OK) == 0) {
                    lopts.dflash_dir = cand;
                    break;
                }
            }
        } else if (access((lopts.dflash_dir + "/model.safetensors").c_str(), R_OK) != 0) {
            lopts.dflash_dir.clear();
        }
    } else if (dflash_disabled || arch != baremetal::ModelArch::Qwen4Moe ||
               access((lopts.dflash_dir + "/model.safetensors").c_str(), R_OK) != 0) {
        lopts.dflash_dir.clear();
    }

    if (!ctx_set) {
        if (arch == baremetal::ModelArch::AceMusic) lopts.max_ctx = 16384;
        else if (serve) lopts.max_ctx = 131072;
        else lopts.max_ctx = (arch == baremetal::ModelArch::Qwen38FlashNext || arch == baremetal::ModelArch::NemoChonk || arch == baremetal::ModelArch::MuseGlimmer) ? 16384 : 8192;
    }
    if (!mtp_set && arch == baremetal::ModelArch::NemoChonk) {
        lopts.mtp_k = 2;
    }
    if (!mtp_set && arch == baremetal::ModelArch::MuseGlimmer) {
        lopts.mtp_k = 8; // default DFlash2 block size for Muse-Glimmer
    }
    if (!warm_set) {
        lopts.warm_pages = (serve || arch == baremetal::ModelArch::Qwen4Moe);
    }
    if (!keep_alive_set) {
        lopts.keep_alive_sec = serve ? 120.0 : 0.0;
    }

    if (serve) {
        if (lopts.prefix_cache_dir == "-") {
            lopts.prefix_cache_dir.clear();
        } else if (lopts.prefix_cache_dir.empty()) {
            mkdir((home + "/.cache").c_str(), 0755);
            mkdir((home + "/.cache/baremetal").c_str(), 0755);
            lopts.prefix_cache_dir = home + "/.cache/baremetal/prefix-cache";
        }
        baremetal::ServerConfig scfg;
        scfg.host = host;
        scfg.port = port;
        scfg.showcase_path = showcase_path;
        scfg.load = lopts;
        scfg.on_ready = sync_pi_agent_config;
        baremetal::HttpServer server(scfg);
        return server.run();
    }

    auto t0 = Clock::now();
    auto eng = baremetal::create_engine(arch);
    if (!eng || !eng->load(lopts)) {
        fprintf(stderr, "[baremetal] Failed to load %s model from %s\n",
                baremetal::arch_label(arch), lopts.model_dir.c_str());
        return 1;
    }
    auto t_load = Clock::now();
    baremetal::EngineInfo info = eng->info();
    fprintf(stderr, "[baremetal] Loaded %s (%s | spec=%s | %.2f GB | max_ctx=%d) in %.0f ms\n",
            baremetal::arch_label(arch), baremetal::arch_name(arch), info.spec_mode.c_str(),
            (double)info.core_weight_bytes / 1e9, info.max_ctx,
            std::chrono::duration<double, std::milli>(t_load - t0).count());

    if (arch == baremetal::ModelArch::AceMusic && !run_profile) {
        auto* ace = dynamic_cast<baremetal::acemusic::AceMusicEngine*>(eng.get());
        if (!ace) return 1;
        if (mreq.caption.empty()) mreq.caption = prompt;
        (void)has_music_cli;
        baremetal::acemusic::MusicCallbacks mcb;
        mcb.on_stage = [](const std::string& st) {
            fprintf(stderr, "[acemusic] Stage: %s\n", st.c_str());
        };
        mcb.on_metadata = [](const baremetal::acemusic::PlanMetadata& m) {
            fprintf(stderr, "[acemusic] Plan -> bpm=%s | key=%s | sig=%s | dur=%.1fs | lang=%s\n",
                    m.bpm.c_str(), m.keyscale.c_str(), m.timesignature.c_str(), m.duration_seconds, m.language.c_str());
        };
        mcb.on_lm_progress = [](const std::string& st, int toks, double sec, double tps) {
            fprintf(stderr, "  [LM/%s] %d tok in %.1fs (%.1f tok/s)\n", st.c_str(), toks, sec, tps);
        };
        mcb.on_audio_chunk = [](const float*, size_t n_fr, size_t start_fr) {
            fprintf(stderr, "  [Stream] emitted %.2fs audio (total %.2fs)\n",
                    (double)n_fr / 48000.0, (double)(start_fr + n_fr) / 48000.0);
        };
        auto mres = ace->generate_music(mreq, mcb);
        if (!mres.ok) {
            fprintf(stderr, "[acemusic] FAILED: %s\n", mres.error.c_str());
            return 1;
        }
        double rtf = (mres.duration_sec > 0.0) ? ((mres.total_ms / 1000.0) / mres.duration_sec) : 0.0;
        printf("[acemusic] Saved %s (%.2fs, 48kHz 24-bit stereo, %d frames, seed=%lld)\n"
               "           LM=%.0fms | DiT=%.0fms | Dec=%.0fms | Total=%.0fms (RTF=%.3fx)\n",
               mres.wav_path.c_str(), mres.duration_sec, mres.music_frames, (long long)mres.seed,
               mres.lm_ms, mres.dit_ms, mres.dec_ms, mres.total_ms, rtf);
        return 0;
    }

    if (run_bench) {
        // 1. Warmup
        auto w_ids = eng->tokenizer().encode("Hello");
        run_once(*eng, info, w_ids, 16, false);

        auto calc_tg = [](const BenchRunOut& r) {
            return (r.ss.generated_tokens > 0 && r.decode_ms > 0.0)
                   ? (r.ss.generated_tokens * 1000.0 / r.decode_ms) : 0.0;
        };
        auto calc_al = [](const BenchRunOut& r) {
            return (r.ss.spec_rounds > 0)
                   ? ((double)r.ss.generated_tokens / r.ss.spec_rounds) : 1.0;
        };

        // 2. Oracle #1: raw "The capital of France is"
        printf("\n=== 1. Greedy Raw Oracle #1 (64 tok) ===\n");
        auto ids1 = eng->tokenizer().encode("The capital of France is");
        auto s1 = run_once(*eng, info, ids1, 64, false);
        printf("Prompt (%d tok): \"The capital of France is\"\n", s1.prompt_tokens);
        printf("Output:\n%s\n", s1.text.c_str());
        printf("[Stats] pp=%.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s, AL=%.2f) | aux=%.2fms (hits=%llu miss=%llu)\n",
               s1.prefill_ms, s1.prompt_tokens * 1000.0 / std::max(s1.prefill_ms, 1e-3),
               s1.total_gen_tokens, s1.decode_ms, calc_tg(s1), calc_al(s1),
               s1.aux_ms, (unsigned long long)s1.aux_hits, (unsigned long long)s1.aux_misses);

        // 3. Oracle #2: raw "def quicksort(arr):"
        printf("\n=== 2. Greedy Raw Oracle #2 (128 tok) ===\n");
        auto ids2 = eng->tokenizer().encode("def quicksort(arr):");
        auto s2 = run_once(*eng, info, ids2, 128, false);
        printf("Output[:240]:\n%.240s\n", s2.text.c_str());
        printf("[Stats] pp=%.1fms | tg=%d tok in %.1fms (%.2f tok/s, AL=%.2f) | aux=%.2fms\n",
               s2.prefill_ms, s2.total_gen_tokens, s2.decode_ms, calc_tg(s2), calc_al(s2), s2.aux_ms);

        // 4. Steady-state 256-token Chat Benchmark (identical prompt across engines)
        printf("\n=== 3. Chat 256-Token Decode Benchmark ===\n");
        std::string chat_p;
        if (arch == baremetal::ModelArch::NemoChonk) {
            chat_p = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Write a concise Python function to compute the longest increasing subsequence in O(n log n) time, with brief explanation.[/INST]";
        } else if (arch == baremetal::ModelArch::MuseGlimmer) {
            chat_p = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Write a concise Python function to compute the longest increasing subsequence in O(n log n) time, with brief explanation.<|eot|><|start|>assistant to=user<|message|>";
        } else {
            chat_p = "<|im_start|>user\nWrite a concise Python function to compute the longest increasing subsequence in O(n log n) time, with brief explanation.<|im_end|>\n<|im_start|>assistant\n<think>";
        }
        auto ids3 = eng->tokenizer().encode(chat_p);
        for (int r = 1; r <= 2; ++r) {
            auto s3 = run_once(*eng, info, ids3, 256, false);
            printf("Run %d: pp=%d tok in %.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s, AL=%.2f) | aux=%.2fms (hits=%llu miss=%llu)\n",
                   r, s3.prompt_tokens, s3.prefill_ms, s3.prompt_tokens * 1000.0 / std::max(s3.prefill_ms, 1e-3),
                   s3.total_gen_tokens, s3.decode_ms, calc_tg(s3), calc_al(s3), s3.aux_ms,
                   (unsigned long long)s3.aux_hits, (unsigned long long)s3.aux_misses);
            if (r == 1) printf("Output[:240]: %.240s\n", s3.text.c_str());
        }

        // 5. Long Prefill (~1371 tokens, identical prompt across engines)
        printf("\n=== 4. Long Prefill Benchmark (~1371 tok + 64 gen) ===\n");
        std::string lp;
        for (int k = 0; k < 40; ++k) {
            lp += "Apple Silicon M1 Ultra unified memory architecture combines two M1 Max dies over UltraFusion with 800 GB/s memory bandwidth and 48 GPU cores. ";
        }
        lp += "\nSummarize the hardware specs in one sentence:";
        auto ids4 = eng->tokenizer().encode(lp);
        auto s4 = run_once(*eng, info, ids4, 64, false);
        printf("pp=%d tok in %.1fms (%.1f tok/s) | tg=%d tok in %.1fms (%.2f tok/s, AL=%.2f) | aux=%.2fms\n",
               s4.prompt_tokens, s4.prefill_ms, s4.prompt_tokens * 1000.0 / std::max(s4.prefill_ms, 1e-3),
               s4.total_gen_tokens, s4.decode_ms, calc_tg(s4), calc_al(s4), s4.aux_ms);
        printf("Output[:200]: %.200s\n", s4.text.c_str());
    }

    if (run_profile) {
        auto pids = eng->tokenizer().encode("The capital of France is");
        eng->profile_step(pids);
    }

    if (!run_bench && !run_profile) {
        std::vector<baremetal::ImageData> cli_images;
        std::string img_prefix;
        for (const auto& ip : image_paths) {
            std::ifstream f(ip, std::ios::binary);
            if (!f) {
                fprintf(stderr, "[baremetal] Failed to open image: %s\n", ip.c_str());
                return 1;
            }
            baremetal::ImageData idata;
            idata.bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            idata.mime = "image/octet-stream";
            cli_images.push_back(std::move(idata));
            img_prefix += "<|vision_start|><|image_pad|><|vision_end|>";
        }

        std::string full_prompt = img_prefix + prompt;
        if (!raw_mode) {
            if (arch == baremetal::ModelArch::Qwen4Moe) {
                full_prompt = "<|im_start|>user\n" + img_prefix + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>";
                if (no_think) full_prompt += "</think>";
            } else if (arch == baremetal::ModelArch::NemoChonk) {
                full_prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]" + prompt + "[/INST]";
                if (no_think) full_prompt += "[THINK][/THINK]";
            } else if (arch == baremetal::ModelArch::MuseGlimmer) {
                full_prompt = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: "
                    + std::string(no_think ? "8" : "32")
                    + ".\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>"
                    + prompt + "<|eot|><|start|>assistant" + (no_think ? " to=user<|message|>" : "");
            } else if (chat_mode) {
                full_prompt = "<|im_start|>user\n" + img_prefix + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            }
        }
        auto ids = eng->tokenizer().encode(full_prompt);
        if (raw_mode && arch == baremetal::ModelArch::NemoChonk && (ids.empty() || ids[0] != 1)) {
            ids.insert(ids.begin(), 1); // prepend <s> BOS for raw Mistral completion
        }
        if (raw_mode && arch == baremetal::ModelArch::MuseGlimmer && (ids.empty() || ids[0] != 200000)) {
            ids.insert(ids.begin(), 200000); // prepend <|begin_of_text|> BOS for raw Muse-Glimmer completion
        }

        for (int run = 0; run < bench_runs; ++run) {
            bool do_print = (!quiet && run == bench_runs - 1);
            auto r = run_once(*eng, info, ids, max_tokens, do_print, cli_images);
            double pp_tps = (r.prefill_ms > 0.0) ? (r.prompt_tokens * 1000.0 / r.prefill_ms) : 0.0;
            double tg_tps = (r.ss.generated_tokens > 0 && r.decode_ms > 0.0)
                            ? (r.ss.generated_tokens * 1000.0 / r.decode_ms) : 0.0;
            double al = (r.ss.spec_rounds > 0) ? ((double)r.ss.generated_tokens / r.ss.spec_rounds) : 1.0;

            fprintf(stderr, "\n[baremetal/%s run %d/%d] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s, %.2f ms/tok, AL=%.2f)\n",
                    baremetal::arch_name(arch), run + 1, bench_runs,
                    r.prompt_tokens, r.prefill_ms, pp_tps,
                    r.ss.generated_tokens, r.decode_ms, tg_tps,
                    r.ss.generated_tokens > 0 ? (r.decode_ms / r.ss.generated_tokens) : 0.0, al);
            if (r.ss.spec_rounds > 0 && r.ss.spec_drafted > 0) {
                fprintf(stderr, "  [Spec %s] rounds=%d | accepted=%d/%d (%.1f%%) | avg_tok/round=%.2f | draft=%.2fms verify=%.2fms rollback=%.2fms\n",
                        info.spec_mode.c_str(), r.ss.spec_rounds, r.ss.spec_accepted, r.ss.spec_drafted,
                        100.0 * r.ss.spec_accepted / r.ss.spec_drafted, al,
                        r.ss.draft_ms / r.ss.spec_rounds, r.ss.verify_ms / r.ss.spec_rounds,
                        r.ss.rollback_ms / r.ss.spec_rounds);
            }
        }
    }

    return 0;
}
