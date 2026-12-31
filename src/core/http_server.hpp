#pragma once
#include "engine.hpp"
#include "json.hpp"
#include "tokenizer.hpp"
#include "types.hpp"
#include "../models/acemusic/engine.hpp"
#include "../models/minicpmo/engine.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace baremetal {

static inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static inline std::string json_dump(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Null: return "null";
        case JsonValue::Bool: return v.b ? "true" : "false";
        case JsonValue::Int:  return std::to_string(v.i);
        case JsonValue::Double: {
            char buf[64];
            snprintf(buf, sizeof(buf), "%.15g", v.d);
            return buf;
        }
        case JsonValue::String: return "\"" + json_escape(v.s) + "\"";
        case JsonValue::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out += ",";
                out += json_dump(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JsonValue::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out += ",";
                first = false;
                out += "\"" + json_escape(kv.first) + "\":" + json_dump(kv.second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

static inline std::vector<uint8_t> base64_decode(const std::string& in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

static inline std::string base64_encode(const uint8_t* data, size_t len) {
    static const char* B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)data[i]) << 16;
        if (i + 1 < len) v |= ((uint32_t)data[i + 1]) << 8;
        if (i + 2 < len) v |= (uint32_t)data[i + 2];
        out.push_back(B64[(v >> 18) & 63]);
        out.push_back(B64[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? B64[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? B64[v & 63] : '=');
    }
    return out;
}

static inline bool decode_image_source(const std::string& url, ImageData& out) {
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) return false;
        std::string meta = url.substr(5, comma - 5);
        size_t semi = meta.find(';');
        out.mime = (semi == std::string::npos) ? meta : meta.substr(0, semi);
        out.bytes = base64_decode(url.substr(comma + 1));
        return !out.bytes.empty();
    }
    std::string fpath;
    if (url.rfind("file://", 0) == 0) fpath = url.substr(7);
    else if (!url.empty() && url[0] == '/') fpath = url;
    if (!fpath.empty()) {
        std::ifstream f(fpath, std::ios::binary);
        if (!f) return false;
        out.bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        out.mime = "image/octet-stream";
        return !out.bytes.empty();
    }
    return false;
}

static inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

static inline std::string trim_newlines(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a + 1 < b && s[a] == '\r' && s[a + 1] == '\n') a += 2;
    else if (a < b && s[a] == '\n') ++a;
    if (b >= a + 2 && s[b - 2] == '\r' && s[b - 1] == '\n') b -= 2;
    else if (b > a && s[b - 1] == '\n') --b;
    return s.substr(a, b - a);
}

static inline std::string pop_valid_utf8(std::string& pending) {
    size_t n = pending.size();
    if (n == 0) return "";
    size_t valid_end = 0;
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)pending[i];
        size_t need = 1;
        if ((c & 0x80) == 0x00) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; valid_end = i; continue; }
        if (i + need > n) break;
        i += need;
        valid_end = i;
    }
    std::string out = pending.substr(0, valid_end);
    pending.erase(0, valid_end);
    return out;
}

static inline size_t partial_tag_suffix(const std::string& s, const std::string& tag) {
    size_t max_len = std::min(s.size(), tag.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (s.compare(s.size() - len, len, tag, 0, len) == 0) return len;
    }
    return 0;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Map: tool_name -> (param_name -> expected JSON schema type: "string"|"integer"|"number"|"boolean"|"object"|"array")
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

static inline ToolSchemaMap build_tool_schema_map(const JsonValue& req) {
    ToolSchemaMap out;
    if (!req.is_obj() || !req.contains("tools") || !req["tools"].is_arr()) return out;
    for (const auto& raw_tool : req["tools"].arr) {
        if (!raw_tool.is_obj()) continue;
        const JsonValue& fn = (raw_tool.contains("function") && raw_tool["function"].is_obj())
                              ? raw_tool["function"] : raw_tool;
        if (!fn.contains("name") || !fn["name"].is_str()) continue;
        const std::string& tname = fn["name"].as_str();
        if (!fn.contains("parameters") || !fn["parameters"].is_obj()) continue;
        const JsonValue& params = fn["parameters"];
        if (!params.contains("properties") || !params["properties"].is_obj()) continue;
        auto& pmap = out[tname];
        for (const auto& kv : params["properties"].obj) {
            if (!kv.second.is_obj() || !kv.second.contains("type")) continue;
            const JsonValue& tv = kv.second["type"];
            if (tv.is_str()) {
                pmap[kv.first] = tv.as_str();
            } else if (tv.is_arr()) {
                // Handle union types like ["string", "null"] -> pick first non-null type
                for (const auto& item : tv.arr) {
                    if (item.is_str() && item.as_str() != "null") {
                        pmap[kv.first] = item.as_str();
                        break;
                    }
                }
            }
        }
    }
    return out;
}

static inline std::string lookup_param_type(const ToolSchemaMap* schemas,
                                            const std::string& tool_name,
                                            const std::string& param_name) {
    if (!schemas) return "";
    auto tit = schemas->find(tool_name);
    if (tit == schemas->end()) return "";
    auto pit = tit->second.find(param_name);
    return (pit == tit->second.end()) ? "" : pit->second;
}

static inline std::string serialize_tool_param_value(const std::string& raw_val,
                                                     const std::string& expected_type) {
    // 1. If the tool's JSON Schema declares this parameter as a string, ALWAYS JSON-escape as a string!
    if (expected_type == "string") {
        return "\"" + json_escape(raw_val) + "\"";
    }

    std::string trimmed = trim_ws(raw_val);
    if (trimmed.empty()) {
        return "\"\"";
    }

    // 2. Schema-guided strict coercion for non-string types
    if (expected_type == "boolean") {
        if (trimmed == "true" || trimmed == "false") return trimmed;
        return "\"" + json_escape(raw_val) + "\"";
    }
    if (expected_type == "integer" || expected_type == "number") {
        try {
            JsonValue jv = JsonParser::parse_strict(trimmed);
            if (jv.type == JsonValue::Int || jv.type == JsonValue::Double) {
                return json_dump(jv);
            }
        } catch (...) {}
        return "\"" + json_escape(raw_val) + "\"";
    }
    if (expected_type == "object" || expected_type == "array") {
        try {
            JsonValue jv = JsonParser::parse_strict(trimmed);
            if ((expected_type == "object" && jv.type == JsonValue::Object) ||
                (expected_type == "array"  && jv.type == JsonValue::Array)) {
                return json_dump(jv);
            }
        } catch (...) {}
        return "\"" + json_escape(raw_val) + "\"";
    }

    // 3. No schema provided: ONLY coerce if the ENTIRE trimmed value is strictly valid non-string JSON
    //    (rejects YAML frontmatter "---\n...", numbered markdown "1. ...", etc. via parse_strict!).
    if (trimmed == "true" || trimmed == "false" || trimmed == "null" ||
        trimmed[0] == '{' || trimmed[0] == '[' ||
        (trimmed[0] >= '0' && trimmed[0] <= '9') || trimmed[0] == '-') {
        try {
            JsonValue jv = JsonParser::parse_strict(trimmed);
            if (jv.type != JsonValue::String) {
                return json_dump(jv);
            }
        } catch (...) {}
    }
    return "\"" + json_escape(raw_val) + "\"";
}

// Parse Qwen XML <tool_call><function=NAME><parameter=K>\nV\n</parameter></function></tool_call>
// with fallback to JSON {"name": ..., "arguments": ...}.
static inline bool parse_qwen_tool_call(const std::string& block, int call_idx, ParsedToolCall& out,
                                        const ToolSchemaMap* schemas = nullptr) {
    size_t fn_pos = block.find("<function=");
    if (fn_pos == std::string::npos) {
        try {
            JsonValue j = JsonParser::parse_strict(trim_ws(block));
            if (j.is_obj() && j.contains("name") && j["name"].is_str()) {
                out.id = "call_bm_" + std::to_string(call_idx);
                out.name = j["name"].as_str();
                if (j.contains("arguments")) {
                    if (j["arguments"].is_str()) {
                        out.arguments_json = j["arguments"].as_str();
                    } else if (j["arguments"].is_obj() && schemas) {
                        // Enforce string schema types on JSON-formatted tool calls too
                        JsonValue coerced = j["arguments"];
                        for (auto& kv : coerced.obj) {
                            if (lookup_param_type(schemas, out.name, kv.first) == "string" && !kv.second.is_str()) {
                                JsonValue sv;
                                sv.type = JsonValue::String;
                                sv.s = json_dump(kv.second);
                                kv.second = std::move(sv);
                            }
                        }
                        out.arguments_json = json_dump(coerced);
                    } else {
                        out.arguments_json = json_dump(j["arguments"]);
                    }
                } else {
                    out.arguments_json = "{}";
                }
                return true;
            }
        } catch (...) {}
        return false;
    }
    size_t fn_gt = block.find('>', fn_pos + 10);
    if (fn_gt == std::string::npos) return false;
    out.name = trim_ws(block.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
    out.id = "call_bm_" + std::to_string(call_idx);

    std::string args = "{";
    bool first = true;
    size_t cur = fn_gt + 1;
    while (true) {
        size_t p_pos = block.find("<parameter=", cur);
        if (p_pos == std::string::npos) break;
        size_t p_gt = block.find('>', p_pos + 11);
        if (p_gt == std::string::npos) break;
        std::string pname = trim_ws(block.substr(p_pos + 11, p_gt - (p_pos + 11)));
        size_t p_end = block.find("</parameter>", p_gt + 1);
        if (p_end == std::string::npos) p_end = block.find("</function>", p_gt + 1);
        if (p_end == std::string::npos) p_end = block.size();

        std::string raw_val = trim_newlines(block.substr(p_gt + 1, p_end - (p_gt + 1)));
        std::string expected_type = lookup_param_type(schemas, out.name, pname);
        std::string json_val = serialize_tool_param_value(raw_val, expected_type);

        if (!first) args += ",";
        first = false;
        args += "\"" + json_escape(pname) + "\":" + json_val;
        cur = (p_end < block.size()) ? p_end + 12 : block.size();
    }
    args += "}";
    out.arguments_json = args;
    return !out.name.empty();
}

// Parse Meta Muse-Glimmer <atem:function_calls><atem:invoke name="FN"><atem:parameter name="P">VAL</atem:parameter></atem:invoke></atem:function_calls>
static inline bool parse_atem_tool_call(const std::string& block, int call_idx, ParsedToolCall& out,
                                        const ToolSchemaMap* schemas = nullptr) {
    out.id = "call_bm_" + std::to_string(call_idx);
    size_t inv = block.find("<atem:invoke");
    if (inv == std::string::npos) return false;
    size_t np = block.find("name=\"", inv);
    if (np == std::string::npos) return false;
    size_t n_start = np + 6;
    size_t n_end = block.find('"', n_start);
    if (n_end == std::string::npos) return false;
    out.name = trim_ws(block.substr(n_start, n_end - n_start));

    std::string args = "{";
    bool first = true;
    size_t cur = n_end + 1;
    while (true) {
        size_t p_open = block.find("<atem:parameter", cur);
        if (p_open == std::string::npos) break;
        size_t pnp = block.find("name=\"", p_open);
        if (pnp == std::string::npos) break;
        size_t pn_s = pnp + 6;
        size_t pn_e = block.find('"', pn_s);
        if (pn_e == std::string::npos) break;
        std::string pname = trim_ws(block.substr(pn_s, pn_e - pn_s));
        size_t gt = block.find('>', pn_e);
        if (gt == std::string::npos) break;
        size_t v_start = gt + 1;
        size_t p_end = block.find("</atem:parameter>", v_start);
        if (p_end == std::string::npos) p_end = block.size();
        std::string raw_val = block.substr(v_start, p_end - v_start);
        std::string expected_type = lookup_param_type(schemas, out.name, pname);
        std::string json_val = serialize_tool_param_value(raw_val, expected_type);
        if (!first) args += ",";
        first = false;
        args += "\"" + json_escape(pname) + "\":" + json_val;
        cur = (p_end < block.size()) ? (p_end + 17) : block.size();
    }
    args += "}";
    out.arguments_json = args;
    return !out.name.empty();
}

static inline bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, data + sent, len - sent, 0);
        if (r <= 0) return false;
        sent += (size_t)r;
    }
    return true;
}

static inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8081;
    std::string showcase_path;
    LoadOptions load;
    std::function<void(const std::string& model_name, int port, int max_ctx, bool supports_vision)> on_ready;
};

class HttpServer {
    ServerConfig cfg_;
    ModelArch arch_ = ModelArch::Unknown;
    std::unique_ptr<ModelEngine> engine_;
    EngineInfo info_{};
    std::mutex infer_mu_;

    std::atomic<int> state_{0}; // 0=loading, 1=warming, 2=ready, -1=error
    std::atomic<bool> busy_{false};
    std::atomic<bool> running_{true};
    std::mutex status_mu_;
    std::string stage_msg_ = "Detecting architecture, mapping weights & compiling Metal 3.0 kernels...";
    std::string model_name_;
    double load_ms_ = 0.0;
    double warm_ms_ = 0.0;
    double last_prefill_tps_ = 0.0;
    double last_decode_tps_ = 0.0;
    double last_spec_al_ = 1.0;

    static std::string basename_of(const std::string& p) {
        size_t pos = p.find_last_of('/');
        if (pos == std::string::npos) return p;
        if (pos + 1 == p.size()) {
            size_t pos2 = p.find_last_of('/', pos - 1);
            return (pos2 == std::string::npos) ? p.substr(0, pos) : p.substr(pos2 + 1, pos - pos2 - 1);
        }
        return p.substr(pos + 1);
    }

    static std::string cors_headers() {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }

    void send_json(int fd, int code, const char* status_text, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
            << cors_headers()
            << "Cache-Control: no-store\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    void send_html_file(int fd, const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            send_json(fd, 404, "Not Found", "{\"error\":\"showcase.html not found\"}");
            return;
        }
        std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::ostringstream oss;
        oss << "HTTP/1.1 200 OK\r\n"
            << cors_headers()
            << "Content-Type: text/html; charset=utf-8\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    static std::string music_library_dir() {
        const char* home = std::getenv("HOME");
        std::string root = (home ? std::string(home) : std::string(".")) + "/.baremetal";
        mkdir(root.c_str(), 0755);
        std::string mdir = root + "/music";
        mkdir(mdir.c_str(), 0755);
        return mdir;
    }

    static bool is_safe_track_id(const std::string& id) {
        if (id.empty() || id.size() > 80) return false;
        for (char c : id) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '-' || c == '_')) return false;
        }
        return true;
    }

    void send_binary_file(int fd, const std::string& path, const char* mime) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            send_json(fd, 404, "Not Found", "{\"error\":\"Audio file not found\"}");
            return;
        }
        f.seekg(0, std::ios::end);
        size_t sz = (size_t)f.tellg();
        f.seekg(0, std::ios::beg);
        std::ostringstream oss;
        oss << "HTTP/1.1 200 OK\r\n"
            << cors_headers()
            << "Content-Type: " << mime << "\r\n"
            << "Content-Length: " << sz << "\r\n"
            << "Accept-Ranges: bytes\r\n"
            << "Connection: close\r\n\r\n";
        if (!send_str(fd, oss.str())) return;
        char buf[65536];
        while (f) {
            f.read(buf, sizeof(buf));
            std::streamsize n = f.gcount();
            if (n <= 0) break;
            if (!send_all(fd, buf, (size_t)n)) break;
        }
    }

    void handle_music_library(int fd) {
        std::string mdir = music_library_dir();
        DIR* dp = opendir(mdir.c_str());
        std::vector<std::pair<std::string, std::string>> items;
        if (dp) {
            struct dirent* ent;
            while ((ent = readdir(dp)) != nullptr) {
                std::string name = ent->d_name;
                if (name == "." || name == "..") continue;
                std::string meta_path = mdir + "/" + name + "/meta.json";
                std::ifstream mf(meta_path);
                if (!mf) continue;
                std::string content((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
                if (!content.empty()) items.push_back({name, std::move(content)});
            }
            closedir(dp);
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string out = "{\"tracks\":[";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) out += ",";
            out += items[i].second;
        }
        out += "]}";
        send_json(fd, 200, "OK", out);
    }

    void handle_music_delete(int fd, const std::string& track_id) {
        if (!is_safe_track_id(track_id)) {
            send_json(fd, 400, "Bad Request", "{\"error\":\"Invalid track id\"}");
            return;
        }
        std::string dir = music_library_dir() + "/" + track_id;
        unlink((dir + "/audio.wav").c_str());
        unlink((dir + "/audio.mp3").c_str());
        unlink((dir + "/audio.flac").c_str());
        unlink((dir + "/meta.json").c_str());
        rmdir(dir.c_str());
        send_json(fd, 200, "OK", "{\"deleted\":true}");
    }

    void handle_music_audio(int fd, const std::string& filename) {
        size_t dot = filename.rfind('.');
        if (dot == std::string::npos) {
            send_json(fd, 400, "Bad Request", "{\"error\":\"Missing extension\"}");
            return;
        }
        std::string tid = filename.substr(0, dot);
        std::string ext = filename.substr(dot + 1);
        if (!is_safe_track_id(tid)) {
            send_json(fd, 400, "Bad Request", "{\"error\":\"Invalid track id\"}");
            return;
        }
        std::string dir = music_library_dir() + "/" + tid;
        std::string wav = dir + "/audio.wav";
        if (ext == "wav") {
            send_binary_file(fd, wav, "audio/wav");
            return;
        }
        if (ext == "mp3" || ext == "flac") {
            std::string target = dir + "/audio." + ext;
            if (access(target.c_str(), R_OK) != 0) {
                if (access(wav.c_str(), R_OK) != 0) {
                    send_json(fd, 404, "Not Found", "{\"error\":\"Source WAV not found\"}");
                    return;
                }
                std::string cmd = (ext == "mp3")
                    ? ("/opt/homebrew/bin/ffmpeg -y -loglevel error -i \"" + wav + "\" -codec:a libmp3lame -b:a 320k \"" + target + "\"")
                    : ("/opt/homebrew/bin/ffmpeg -y -loglevel error -i \"" + wav + "\" -codec:a flac -sample_fmt s32 \"" + target + "\"");
                if (std::system(cmd.c_str()) != 0 || access(target.c_str(), R_OK) != 0) {
                    send_json(fd, 500, "Internal Server Error", "{\"error\":\"ffmpeg transcode failed\"}");
                    return;
                }
            }
            send_binary_file(fd, target, ext == "mp3" ? "audio/mpeg" : "audio/flac");
            return;
        }
        send_json(fd, 400, "Bad Request", "{\"error\":\"Unsupported format\"}");
    }

    void handle_music_cancel(int fd) {
        if (arch_ == ModelArch::AceMusic && engine_) {
            auto* ace = dynamic_cast<acemusic::AceMusicEngine*>(engine_.get());
            if (ace) ace->cancel_music();
        }
        send_json(fd, 200, "OK", "{\"cancelled\":true}");
    }

    void handle_music_generate(int fd, const std::string& body) {
        if (state_.load() != 2 || arch_ != ModelArch::AceMusic || !engine_) {
            send_json(fd, 503, "Service Unavailable", "{\"error\":{\"message\":\"ACE-Music engine not loaded or not ready\"}}");
            return;
        }
        auto* ace = dynamic_cast<acemusic::AceMusicEngine*>(engine_.get());
        if (!ace) {
            send_json(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"Invalid engine type\"}}");
            return;
        }

        JsonValue req;
        try { req = JsonParser::parse(body); } catch (...) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
            return;
        }
        if (!req.is_obj()) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Expected JSON object\"}}");
            return;
        }

        auto get_s = [&](const JsonValue& j, const char* k, const std::string& def = "") -> std::string {
            return (j.is_obj() && j.contains(k) && j[k].is_str()) ? j[k].as_str() : def;
        };
        auto get_b = [&](const JsonValue& j, const char* k, bool def) -> bool {
            return (j.is_obj() && j.contains(k) && j[k].type == JsonValue::Bool) ? j[k].b : def;
        };
        auto get_d = [&](const JsonValue& j, const char* k, double def) -> double {
            return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
                   ? j[k].as_double(def) : def;
        };
        auto get_i = [&](const JsonValue& j, const char* k, int64_t def) -> int64_t {
            return (j.is_obj() && j.contains(k) && (j[k].type == JsonValue::Int || j[k].type == JsonValue::Double))
                   ? j[k].as_int(def) : def;
        };
        auto parse_stage = [&](const char* k, acemusic::StageSampling def) -> acemusic::StageSampling {
            if (!req.contains("sampling") || !req["sampling"].is_obj()) return def;
            const auto& sm = req["sampling"];
            if (!sm.contains(k) || !sm[k].is_obj()) return def;
            const auto& s = sm[k];
            def.temperature        = (float)get_d(s, "temperature", def.temperature);
            def.top_k              = (int)get_i(s, "top_k", def.top_k);
            def.top_p              = (float)get_d(s, "top_p", def.top_p);
            def.repetition_penalty = (float)get_d(s, "repetition_penalty", def.repetition_penalty);
            def.repetition_window  = (int)get_i(s, "repetition_window", def.repetition_window);
            return def;
        };

        acemusic::MusicGenRequest mreq;
        mreq.caption        = get_s(req, "caption");
        mreq.lyrics         = get_s(req, "lyrics");
        mreq.score          = get_s(req, "score");
        mreq.use_abc        = get_b(req, "use_abc", false);
        mreq.generate_music = get_b(req, "generate_music", true);
        mreq.instrumental   = get_b(req, "instrumental", false);
        mreq.streaming      = get_b(req, "streaming", true);
        mreq.duration       = get_d(req, "duration", 0.0);
        mreq.bpm            = get_d(req, "bpm", 0.0);
        mreq.keyscale       = get_s(req, "keyscale");
        mreq.timesignature  = get_s(req, "timesignature");
        mreq.language       = get_s(req, "language");
        mreq.seed           = get_i(req, "seed", 0);
        mreq.loop_depth     = (int)get_i(req, "loop_depth", 2);
        mreq.sampler        = get_s(req, "sampler", "ab3");
        mreq.dit_steps      = (int)get_i(req, "dit_steps", 15);
        mreq.cfg_scale      = (float)get_d(req, "cfg_scale", 1.0);
        mreq.redo           = (int)get_i(req, "redo", 16);
        mreq.plan_sampling  = parse_stage("plan",  mreq.plan_sampling);
        mreq.abc_sampling   = parse_stage("abc",   mreq.abc_sampling);
        mreq.music_sampling = parse_stage("music", mreq.music_sampling);
        std::string title   = get_s(req, "title");

        bool stream_sse = get_b(req, "stream", true);

        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        mreq.track_id = "ace-" + std::to_string(now_ms);
        std::string tdir = music_library_dir() + "/" + mreq.track_id;
        mkdir(tdir.c_str(), 0755);
        mreq.out_wav_path = tdir + "/audio.wav";

        std::lock_guard<std::mutex> infer_lock(infer_mu_);
        busy_.store(true);

        if (stream_sse) {
            std::string hdr = "HTTP/1.1 200 OK\r\n" + cors_headers() +
                              "Content-Type: text/event-stream; charset=utf-8\r\n"
                              "Cache-Control: no-cache\r\n"
                              "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) { busy_.store(false); return; }
        }

        std::atomic<bool> client_ok{true};
        auto emit_sse = [&](const std::string& ev_name, const std::string& json_payload) {
            if (!stream_sse || !client_ok.load()) return;
            std::string pkt = "event: " + ev_name + "\ndata: " + json_payload + "\n\n";
            if (!send_str(fd, pkt)) {
                client_ok.store(false);
                ace->cancel_music();
            }
        };

        acemusic::MusicCallbacks cb;
        cb.on_stage = [&](const std::string& st) {
            emit_sse("stage", "{\"stage\":\"" + json_escape(st) + "\",\"track_id\":\"" + mreq.track_id + "\"}");
        };
        cb.on_metadata = [&](const acemusic::PlanMetadata& m) {
            char dbuf[64];
            snprintf(dbuf, sizeof(dbuf), "%.2f", m.duration_seconds);
            std::string j = "{\"bpm\":\"" + json_escape(m.bpm) +
                            "\",\"caption\":\"" + json_escape(m.caption) +
                            "\",\"duration\":\"" + json_escape(m.duration) +
                            "\",\"duration_seconds\":" + dbuf +
                            ",\"keyscale\":\"" + json_escape(m.keyscale) +
                            "\",\"language\":\"" + json_escape(m.language) +
                            "\",\"timesignature\":\"" + json_escape(m.timesignature) +
                            "\",\"raw_plan\":\"" + json_escape(m.raw_plan) + "\"}";
            emit_sse("metadata", j);
        };
        cb.on_abc = [&](const std::string& abc) {
            emit_sse("abc", "{\"abc\":\"" + json_escape(abc) + "\"}");
        };
        cb.on_lm_progress = [&](const std::string& st, int toks, double sec, double tps) {
            char buf[256];
            snprintf(buf, sizeof(buf), "{\"stage\":\"%s\",\"tokens\":%d,\"seconds\":%.2f,\"tok_s\":%.1f}",
                     json_escape(st).c_str(), toks, sec, tps);
            emit_sse("lm_progress", buf);
        };
        cb.on_dit_progress = [&](int win_idx, int step, int total) {
            char buf[192];
            snprintf(buf, sizeof(buf), "{\"window\":%d,\"step\":%d,\"total_steps\":%d}", win_idx, step, total);
            emit_sse("dit_progress", buf);
        };
        cb.on_audio_chunk = [&](const float* pcm, size_t n_frames, size_t start_frame) {
            if (!stream_sse || !client_ok.load() || n_frames == 0) return;
            const size_t slice_max = 96000;
            for (size_t off = 0; off < n_frames; off += slice_max) {
                size_t cnt = std::min(slice_max, n_frames - off);
                std::vector<int16_t> i16(cnt * 2);
                for (size_t i = 0; i < cnt * 2; ++i) {
                    float v = std::clamp(pcm[(off * 2) + i], -1.0f, 1.0f);
                    i16[i] = (int16_t)std::lrint(v * 32767.0f);
                }
                std::string b64 = base64_encode((const uint8_t*)i16.data(), i16.size() * sizeof(int16_t));
                std::string j = "{\"sample_rate\":48000,\"channels\":2,\"start_frame\":" +
                                std::to_string(start_frame + off) + ",\"frames\":" + std::to_string(cnt) +
                                ",\"pcm16_b64\":\"" + b64 + "\"}";
                emit_sse("audio_chunk", j);
            }
        };

        acemusic::MusicGenResult res = ace->generate_music(mreq, cb);
        busy_.store(false);

        if (res.cancelled) {
            if (stream_sse) emit_sse("cancelled", "{\"track_id\":\"" + mreq.track_id + "\"}");
            else send_json(fd, 499, "Cancelled", "{\"cancelled\":true}");
            return;
        }
        if (!res.ok) {
            std::string ej = "{\"error\":\"" + json_escape(res.error) + "\"}";
            if (stream_sse) emit_sse("error", ej);
            else send_json(fd, 500, "Internal Server Error", ej);
            return;
        }

        double rtf = (res.duration_sec > 0.0) ? ((res.total_ms / 1000.0) / res.duration_sec) : 0.0;
        std::string track_title = !title.empty() ? title :
            (mreq.caption.size() > 48 ? mreq.caption.substr(0, 48) + "..." : mreq.caption);
        char sbuf[512];
        snprintf(sbuf, sizeof(sbuf),
                 "\"duration_sec\":%.2f,\"music_frames\":%d,\"seed\":%lld,"
                 "\"lm_ms\":%.1f,\"dit_ms\":%.1f,\"dec_ms\":%.1f,\"total_ms\":%.1f,\"rtf\":%.3f,"
                 "\"created_ms\":%lld,\"loop_depth\":%d,\"dit_steps\":%d,\"cfg_scale\":%.2f,\"redo\":%d",
                 res.duration_sec, res.music_frames, (long long)res.seed,
                 res.lm_ms, res.dit_ms, res.dec_ms, res.total_ms, rtf,
                 (long long)now_ms, mreq.loop_depth, mreq.dit_steps, mreq.cfg_scale, mreq.redo);

        std::string meta_json =
            "{\"id\":\"" + res.track_id +
            "\",\"title\":\"" + json_escape(track_title) +
            "\",\"caption\":\"" + json_escape(mreq.caption) +
            "\",\"lyrics\":\"" + json_escape(mreq.lyrics) +
            "\",\"sampler\":\"" + json_escape(mreq.sampler) +
            "\",\"wav_path\":\"" + json_escape(res.wav_path) +
            "\",\"audio_url\":\"/v1/music/audio/" + res.track_id + ".wav\"," +
            std::string(sbuf) +
            ",\"metadata\":{\"bpm\":\"" + json_escape(res.meta.bpm) +
            "\",\"caption\":\"" + json_escape(res.meta.caption) +
            "\",\"duration\":\"" + json_escape(res.meta.duration) +
            "\",\"keyscale\":\"" + json_escape(res.meta.keyscale) +
            "\",\"language\":\"" + json_escape(res.meta.language) +
            "\",\"timesignature\":\"" + json_escape(res.meta.timesignature) +
            "\",\"raw_plan\":\"" + json_escape(res.meta.raw_plan) +
            "\"},\"abc\":\"" + json_escape(res.abc_score) + "\"}";

        {
            std::ofstream mf(tdir + "/meta.json", std::ios::binary);
            if (mf) mf << meta_json;
        }

        if (stream_sse) {
            emit_sse("done", meta_json);
        } else {
            send_json(fd, 200, "OK", meta_json);
        }
    }

    void handle_health(int fd) {
        int st = state_.load();
        const char* st_str = (st == 2) ? "ready" : (st == 1 ? "warming" : (st == 0 ? "loading" : "error"));
        std::string stage;
        double p_tps, d_tps, s_al, lms, wms;
        {
            std::lock_guard<std::mutex> lk(status_mu_);
            stage = stage_msg_;
            p_tps = last_prefill_tps_;
            d_tps = last_decode_tps_;
            s_al  = last_spec_al_;
            lms   = load_ms_;
            wms   = warm_ms_;
        }
        EngineInfo live_info = (st >= 1 && engine_) ? engine_->info() : info_;
        double core_gb = (st >= 1 && engine_) ? ((double)live_info.core_weight_bytes / 1e9) : 0.0;
        double res_gb  = (st >= 1 && engine_) ? ((double)live_info.residency_bytes / 1e9) : 0.0;
        bool res_act   = (st >= 1 && engine_) ? live_info.residency_active : false;
        uint64_t ah = (st >= 1 && engine_) ? engine_->aux_hits() : 0;
        uint64_t am = (st >= 1 && engine_) ? engine_->aux_misses() : 0;
        std::string spec_mode = (st >= 1) ? live_info.spec_mode : "pending";

        char buf[2048];
        snprintf(buf, sizeof(buf),
                 "{\"status\":\"%s\",\"stage\":\"%s\",\"busy\":%s,\"engine\":\"baremetal\","
                 "\"arch\":\"%s\",\"arch_label\":\"%s\",\"spec_mode\":\"%s\",\"supports_vision\":%s,"
                 "\"model\":\"%s\",\"model_path\":\"%s\",\"core_gb\":%.2f,\"max_ctx\":%d,"
                 "\"port\":%d,\"ple_ram\":%s,\"kv_int8\":%s,\"mtp_k\":%d,"
                 "\"residency_active\":%s,\"residency_gb\":%.2f,\"prefill_bound_ms\":%d,"
                 "\"load_ms\":%.0f,\"warm_ms\":%.0f,"
                 "\"aux_hits\":%llu,\"aux_misses\":%llu,"
                 "\"last_metrics\":{\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.2f,\"avg_tok_round\":%.2f}}",
                 st_str, json_escape(stage).c_str(), busy_.load() ? "true" : "false",
                 arch_name(arch_), arch_label(arch_), json_escape(spec_mode).c_str(),
                 live_info.supports_vision ? "true" : "false",
                 json_escape(model_name_).c_str(), json_escape(cfg_.load.model_dir).c_str(),
                 core_gb, cfg_.load.max_ctx,
                 cfg_.port, cfg_.load.ple_ram ? "true" : "false",
                 cfg_.load.kv_int8 ? "true" : "false", cfg_.load.mtp_k,
                 res_act ? "true" : "false", res_gb, cfg_.load.prefill_bound_ms,
                 lms, wms,
                 (unsigned long long)ah, (unsigned long long)am,
                 p_tps, d_tps, s_al);
        send_json(fd, 200, "OK", buf);
    }

    void handle_models(int fd) {
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name_) +
                           "\",\"object\":\"model\",\"owned_by\":\"baremetal-m1-ultra\"}]}";
        send_json(fd, 200, "OK", body);
    }

    static std::string extract_content(const JsonValue& m,
                                       std::vector<ImageData>* images_out = nullptr,
                                       std::vector<minicpmo::AudioData>* audios_out = nullptr,
                                       bool is_minicpmo = false) {
        if (!m.contains("content") || m["content"].is_null()) return "";
        if (m["content"].is_str()) return m["content"].as_str();
        if (m["content"].is_arr()) {
            std::string out;
            for (const auto& part : m["content"].arr) {
                if (part.is_str()) {
                    out += part.as_str();
                } else if (part.is_obj()) {
                    std::string ptype = (part.contains("type") && part["type"].is_str()) ? part["type"].as_str() : "";
                    if (ptype == "image_url" && images_out) {
                        std::string url;
                        if (part.contains("image_url")) {
                            const auto& iu = part["image_url"];
                            if (iu.is_str()) url = iu.as_str();
                            else if (iu.is_obj() && iu.contains("url") && iu["url"].is_str()) url = iu["url"].as_str();
                        }
                        ImageData img;
                        if (!url.empty() && decode_image_source(url, img)) {
                            images_out->push_back(std::move(img));
                            out += is_minicpmo ? "<image><unk></image>" : "<|vision_start|><|image_pad|><|vision_end|>";
                        }
                    } else if (ptype == "image" && images_out) {
                        std::string b64, mime = "image/png";
                        if (part.contains("data") && part["data"].is_str()) {
                            b64 = part["data"].as_str();
                            if (part.contains("mimeType") && part["mimeType"].is_str()) mime = part["mimeType"].as_str();
                        } else if (part.contains("source") && part["source"].is_obj() && part["source"].contains("data") && part["source"]["data"].is_str()) {
                            b64 = part["source"]["data"].as_str();
                            if (part["source"].contains("media_type") && part["source"]["media_type"].is_str()) mime = part["source"]["media_type"].as_str();
                        }
                        if (!b64.empty()) {
                            ImageData img;
                            img.mime = mime;
                            img.bytes = base64_decode(b64);
                            if (!img.bytes.empty()) {
                                images_out->push_back(std::move(img));
                                out += is_minicpmo ? "<image><unk></image>" : "<|vision_start|><|image_pad|><|vision_end|>";
                            }
                        }
                    } else if (ptype == "input_audio" && audios_out) {
                        std::string b64, fmt = "wav";
                        if (part.contains("input_audio") && part["input_audio"].is_obj()) {
                            const auto& ia = part["input_audio"];
                            if (ia.contains("data") && ia["data"].is_str()) b64 = ia["data"].as_str();
                            if (ia.contains("format") && ia["format"].is_str()) fmt = ia["format"].as_str();
                        }
                        if (!b64.empty()) {
                            minicpmo::AudioData aud;
                            aud.format = fmt;
                            aud.bytes = base64_decode(b64);
                            if (!aud.bytes.empty()) {
                                audios_out->push_back(std::move(aud));
                                out += is_minicpmo ? "<|audio|>" : "<|audio_pad|>";
                            }
                        }
                    } else if (part.contains("text") && part["text"].is_str()) {
                        out += part["text"].as_str();
                    }
                }
            }
            return out;
        }
        return "";
    }

    static std::string normalize_effort(const JsonValue& req) {
        bool has_en = req.contains("enable_thinking") && req["enable_thinking"].type == JsonValue::Bool;
        bool en_val = has_en ? req["enable_thinking"].b : true;
        std::string eff;
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_str()) {
            eff = req["reasoning_effort"].as_str();
        }
        if (has_en && !en_val) return "off";
        if (eff == "off" || eff == "none") return "off";
        if (eff == "max") return "max";
        if (eff == "xhigh") return "xhigh";
        if (eff == "low" || eff == "minimal") return "low";
        if (eff == "high" || eff == "medium") return "high";
        return "high";
    }

    // Faithful Mistral v15 / NemoChonk chat_template renderer (matching mistral-common 2.0 / tokenizer_config.json)
    static std::string build_nemochonk_chat_prompt(const JsonValue& req, const std::string& effort,
                                                   size_t& out_sys_end_len, size_t& out_turn_end_len) {
        out_sys_end_len = 0;
        out_turn_end_len = 0;

        bool has_tools = req.contains("tools") && req["tools"].is_arr() && !req["tools"].arr.empty();
        std::vector<JsonValue> msgs;
        if (req.contains("messages") && req["messages"].is_arr()) {
            msgs = req["messages"].arr;
        } else if (req.contains("prompt") && req["prompt"].is_str()) {
            JsonValue um; um.type = JsonValue::Object;
            JsonValue r; r.type = JsonValue::String; r.s = "user";
            JsonValue c; c.type = JsonValue::String; c.s = req["prompt"].as_str();
            um.obj["role"] = r; um.obj["content"] = c;
            msgs.push_back(um);
        }

        std::string sys_text;
        for (const auto& m : msgs) {
            std::string role = (m.contains("role") && m["role"].is_str()) ? m["role"].as_str() : "";
            if (role == "system" || role == "developer") {
                if (!sys_text.empty()) sys_text += "\n";
                sys_text += extract_content(m);
            }
        }

        std::string prompt = "<s>";
        if (!sys_text.empty()) {
            prompt += "[SYSTEM_PROMPT]" + sys_text + "[/SYSTEM_PROMPT]";
        }
        if (has_tools) {
            prompt += "[AVAILABLE_TOOLS]" + json_dump(req["tools"]) + "[/AVAILABLE_TOOLS]";
        }
        std::string m_effort = (effort == "max" || effort == "xhigh") ? "max"
                             : ((effort == "low" || effort == "off") ? "low" : "high");
        prompt += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + m_effort + "\"}[/MODEL_SETTINGS]";
        out_sys_end_len = prompt.size();

        for (const auto& m : msgs) {
            std::string role = (m.contains("role") && m["role"].is_str()) ? m["role"].as_str() : "user";
            if (role == "system" || role == "developer") continue;
            if (role == "user") {
                prompt += "[INST]" + extract_content(m) + "[/INST]";
            } else if (role == "assistant") {
                std::string content = extract_content(m);
                if (!content.empty()) prompt += content;
                if (m.contains("tool_calls") && m["tool_calls"].is_arr()) {
                    for (const auto& raw_tc : m["tool_calls"].arr) {
                        const JsonValue& fn = (raw_tc.contains("function") && raw_tc["function"].is_obj())
                                              ? raw_tc["function"] : raw_tc;
                        std::string fname = (fn.contains("name") && fn["name"].is_str()) ? fn["name"].as_str() : "";
                        std::string fargs = "{}";
                        if (fn.contains("arguments")) {
                            fargs = fn["arguments"].is_str() ? fn["arguments"].as_str() : json_dump(fn["arguments"]);
                        }
                        prompt += "[TOOL_CALLS]" + fname + "[ARGS]" + fargs;
                    }
                }
                prompt += "</s>";
            } else if (role == "tool") {
                prompt += "[TOOL_RESULTS]" + extract_content(m) + "[/TOOL_RESULTS]";
            }
        }
        out_turn_end_len = prompt.size();
        if (effort == "off") {
            prompt += "[THINK][/THINK]";
        }
        return prompt;
    }

    // Faithful Meta Muse-Glimmer-1.5 chat_template.jinja renderer
    static std::string build_muse_glimmer_chat_prompt(const JsonValue& req, const std::string& effort,
                                                      size_t& out_sys_end_len, size_t& out_turn_end_len) {
        out_sys_end_len = 0;
        out_turn_end_len = 0;

        auto mg_esc = [](std::string s) {
            size_t p = 0;
            while ((p = s.find("<|", p)) != std::string::npos) { s.replace(p, 2, "< |"); p += 3; }
            return s;
        };

        bool has_tools = req.contains("tools") && req["tools"].is_arr() && !req["tools"].arr.empty();
        std::vector<JsonValue> msgs;
        if (req.contains("messages") && req["messages"].is_arr()) {
            msgs = req["messages"].arr;
        } else if (req.contains("prompt") && req["prompt"].is_str()) {
            JsonValue um; um.type = JsonValue::Object;
            JsonValue r; r.type = JsonValue::String; r.s = "user";
            JsonValue c; c.type = JsonValue::String; c.s = req["prompt"].as_str();
            um.obj["role"] = r; um.obj["content"] = c;
            msgs.push_back(um);
        }

        std::string instructions;
        size_t start_idx = 0;
        if (!msgs.empty() && msgs[0].contains("role") && msgs[0]["role"].is_str() &&
            (msgs[0]["role"].as_str() == "system" || msgs[0]["role"].as_str() == "developer")) {
            instructions = mg_esc(extract_content(msgs[0]));
            start_idx = 1;
        }

        int rs_val = (effort == "xhigh" || effort == "max") ? 512
                   : (effort == "high" ? 256
                   : (effort == "medium" ? 32 : 8));

        std::string sys = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                          "Knowledge cutoff: 2026-02-28.";
        if (!instructions.empty()) sys += "\n\n" + instructions;

        std::string first_fn;
        if (has_tools) {
            sys += "\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n"
                   "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
                   "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
                   "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
                   "</atem:invoke>\n</atem:function_calls>\n\n"
                   "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
                   "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
                   "Here are the functions available in JSONSchema format:\n"
                   "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
            for (const auto& raw_t : req["tools"].arr) {
                const JsonValue& fn = (raw_t.contains("function") && raw_t["function"].is_obj()) ? raw_t["function"] : raw_t;
                std::string fname = (fn.contains("name") && fn["name"].is_str()) ? fn["name"].as_str() : "";
                if (first_fn.empty() && !fname.empty()) first_fn = fname;
                std::string fdesc = (fn.contains("description") && fn["description"].is_str()) ? fn["description"].as_str() : "";
                std::string fparams = (fn.contains("parameters") && fn["parameters"].is_obj())
                    ? json_dump(fn["parameters"])
                    : "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
                sys += "\n{\"name\": \"" + json_escape(fname) + "\", \"description\": \"" + json_escape(fdesc) +
                       "\", \"parameters\": " + mg_esc(fparams) + "}";
            }
            sys += "\n\nTool Use Constraints:\n"
                   "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
        }

        sys += "\n\nReasoning strength: " + std::to_string(rs_val) + ".";
        sys += "\n\nUse the appropriate recipient for each message:\n\n"
               "- \"self\": private reasoning and tool planning.\n"
               "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        if (has_tools) {
            sys += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        }
        sys += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
               "# Valid recipients: \"self\", \"commentary\"";
        if (has_tools && !first_fn.empty()) sys += ", \"[func_name] (e.g., " + first_fn + ")\"";
        sys += ", \"user\".";

        std::string prompt = "<|begin_of_text|><|start|>system<|message|>" + sys + "<|eot|>";
        out_sys_end_len = prompt.size();

        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            std::string role = (m.contains("role") && m["role"].is_str()) ? m["role"].as_str() : "user";
            if (role == "system" || role == "developer") {
                prompt += "<|start|>" + role + "<|message|>" + mg_esc(extract_content(m)) + "<|eot|>";
            } else if (role == "user") {
                prompt += "<|start|>user<|message|>" + mg_esc(extract_content(m)) + "<|eot|>";
            } else if (role == "tool") {
                std::string tname = (m.contains("name") && m["name"].is_str()) ? m["name"].as_str() : "tool";
                prompt += "<|start|>tool " + tname + "<|message|><tool_output name=\"" + tname + "\">\n" +
                          mg_esc(extract_content(m)) + "\n</tool_output><|eot|>";
            } else if (role == "assistant") {
                std::string rc;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_str()) rc = m["reasoning_content"].as_str();
                else if (m.contains("reasoning") && m["reasoning"].is_str()) rc = m["reasoning"].as_str();
                if (!rc.empty()) {
                    prompt += "<|start|>assistant to=self<|message|>" + mg_esc(rc) + "<|eom|>";
                }
                std::string body = mg_esc(extract_content(m));
                if (m.contains("tool_calls") && m["tool_calls"].is_arr() && !m["tool_calls"].arr.empty()) {
                    if (!body.empty()) {
                        prompt += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    }
                    const auto& tcs = m["tool_calls"].arr;
                    for (size_t ti = 0; ti < tcs.size(); ++ti) {
                        const JsonValue& fn = (tcs[ti].contains("function") && tcs[ti]["function"].is_obj()) ? tcs[ti]["function"] : tcs[ti];
                        std::string fname = (fn.contains("name") && fn["name"].is_str()) ? fn["name"].as_str() : "";
                        prompt += "<|start|>assistant to=" + fname + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + fname + "\">\n";
                        if (fn.contains("arguments")) {
                            JsonValue aobj;
                            if (fn["arguments"].is_str()) { try { aobj = JsonParser::parse(fn["arguments"].as_str()); } catch (...) {} }
                            else if (fn["arguments"].is_obj()) aobj = fn["arguments"];
                            if (aobj.is_obj()) {
                                for (const auto& kv : aobj.obj) {
                                    std::string aval = kv.second.is_str() ? kv.second.as_str() : json_dump(kv.second);
                                    prompt += "<atem:parameter name=\"" + kv.first + "\">" + mg_esc(aval) + "</atem:parameter>\n";
                                }
                            }
                        }
                        prompt += "</atem:invoke>\n</atem:function_calls>";
                        prompt += (ti + 1 < tcs.size()) ? "<|eom|>" : "<|eot|>";
                    }
                } else {
                    prompt += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
                }
            }
        }
        out_turn_end_len = prompt.size();
        prompt += "<|start|>assistant";
        // Only force the user recipient when thinking is off AND no tools are offered
        // (forcing to=user would make tool calls impossible).
        if (effort == "off" && !has_tools) {
            prompt += " to=user<|message|>";
        }
        return prompt;
    }

    // Faithful Qwen4-35B-A3B chat_template.jinja renderer
    static std::string build_qwen4_chat_prompt(const JsonValue& req, const std::string& effort,
                                               size_t& out_sys_end_len, size_t& out_turn_end_len,
                                               std::vector<ImageData>& images_out,
                                               std::vector<minicpmo::AudioData>* audios_out = nullptr,
                                               bool is_minicpmo = false) {
        out_sys_end_len = 0;
        out_turn_end_len = 0;

        bool has_tools = req.contains("tools") && req["tools"].is_arr() && !req["tools"].arr.empty();
        std::vector<JsonValue> msgs;
        if (req.contains("messages") && req["messages"].is_arr()) {
            msgs = req["messages"].arr;
        } else if (req.contains("prompt") && req["prompt"].is_str()) {
            JsonValue um; um.type = JsonValue::Object;
            JsonValue r; r.type = JsonValue::String; r.s = "user";
            JsonValue c; c.type = JsonValue::String; c.s = req["prompt"].as_str();
            um.obj["role"] = r; um.obj["content"] = c;
            msgs.push_back(um);
        }

        std::string prompt = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
        if (has_tools) {
            prompt += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (const auto& t : req["tools"].arr) {
                if (t.is_obj() && t.contains("type") && t["type"].is_str() && t["type"].as_str() == "function" && t.contains("function")) {
                    prompt += json_dump(t) + "\n";
                } else if (t.is_obj() && t.contains("function")) {
                    prompt += "{\"type\":\"function\",\"function\":" + json_dump(t["function"]) + "}\n";
                } else {
                    prompt += "{\"type\":\"function\",\"function\":" + json_dump(t) + "}\n";
                }
            }
            prompt += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                      "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                      "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        }
        prompt += "<|im_end|>\n";

        size_t i = 0;
        while (i < msgs.size()) {
            std::string role = (msgs[i].contains("role") && msgs[i]["role"].is_str()) ? msgs[i]["role"].as_str() : "user";
            if (role != "system" && role != "developer") break;
            prompt += "<|im_start|>system\n" + extract_content(msgs[i]) + "<|im_end|>\n";
            ++i;
        }
        out_sys_end_len = prompt.size();

        for (; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            std::string role = (m.contains("role") && m["role"].is_str()) ? m["role"].as_str() : "user";
            if (role == "developer") role = "system";

            if (role == "system" || role == "user") {
                prompt += "<|im_start|>" + role + "\n" + extract_content(m, &images_out, audios_out, is_minicpmo) + "<|im_end|>\n";
            } else if (role == "assistant") {
                std::string rc;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_str()) {
                    rc = trim_ws(m["reasoning_content"].as_str());
                } else if (m.contains("reasoning") && m["reasoning"].is_str()) {
                    rc = trim_ws(m["reasoning"].as_str());
                }
                std::string content = trim_ws(extract_content(m));
                prompt += "<|im_start|>assistant\n<think>" + rc + "</think>" + content;

                if (m.contains("tool_calls") && m["tool_calls"].is_arr() && !m["tool_calls"].arr.empty()) {
                    for (const auto& raw_tc : m["tool_calls"].arr) {
                        const JsonValue& tc = (raw_tc.contains("function") && raw_tc["function"].is_obj()) ? raw_tc["function"] : raw_tc;
                        std::string fname = (tc.contains("name") && tc["name"].is_str()) ? tc["name"].as_str() : "";
                        prompt += "<tool_call>\n<function=" + fname + ">\n";
                        if (tc.contains("arguments")) {
                            JsonValue args_obj;
                            if (tc["arguments"].is_str()) {
                                try { args_obj = JsonParser::parse(tc["arguments"].as_str()); } catch (...) {}
                            } else if (tc["arguments"].is_obj()) {
                                args_obj = tc["arguments"];
                            }
                            if (args_obj.is_obj()) {
                                for (const auto& kv : args_obj.obj) {
                                    std::string aval = kv.second.is_str() ? kv.second.as_str() : json_dump(kv.second);
                                    prompt += "<parameter=" + kv.first + ">\n" + aval + "\n</parameter>\n";
                                }
                            }
                        }
                        prompt += "</function>\n</tool_call>";
                    }
                }
                prompt += "<|im_end|>\n";
            } else if (role == "tool") {
                prompt += "<|im_start|>tool\n" + extract_content(m, &images_out) + "\n<|im_end|>\n";
            }
        }
        out_turn_end_len = prompt.size();

        prompt += "<|im_start|>assistant\n<think>";
        if (effort == "off") prompt += "</think>";
        return prompt;
    }

    // Faithful Qwen3.8-Flash-Next chat template renderer
    static std::string build_flash_next_chat_prompt(const JsonValue& req, bool enable_thinking,
                                                    const std::string& effort,
                                                    size_t& out_sys_end_len, size_t& out_turn_end_len) {
        out_sys_end_len = 0;
        out_turn_end_len = 0;
        std::string reasoning_inst;
        if (enable_thinking) {
            if (effort == "xhigh" || effort == "high") {
                reasoning_inst = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            } else if (effort == "low" || effort == "minimal") {
                reasoning_inst = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            }
        }

        bool has_tools = req.contains("tools") && req["tools"].is_arr() && !req["tools"].arr.empty();
        std::vector<JsonValue> msgs;
        if (req.contains("messages") && req["messages"].is_arr()) {
            msgs = req["messages"].arr;
        } else if (req.contains("prompt") && req["prompt"].is_str()) {
            JsonValue um; um.type = JsonValue::Object;
            JsonValue r; r.type = JsonValue::String; r.s = "user";
            JsonValue c; c.type = JsonValue::String; c.s = req["prompt"].as_str();
            um.obj["role"] = r; um.obj["content"] = c;
            msgs.push_back(um);
        }

        std::string first_sys;
        size_t start_idx = 0;
        if (!msgs.empty() && msgs[0].contains("role") && msgs[0]["role"].is_str() &&
            (msgs[0]["role"].as_str() == "system" || msgs[0]["role"].as_str() == "developer")) {
            first_sys = trim_ws(extract_content(msgs[0]));
            start_idx = 1;
        }

        std::string prompt;
        if (has_tools) {
            prompt += "<|im_start|>system\n";
            if (!reasoning_inst.empty()) prompt += reasoning_inst + "\n\n";
            prompt += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& t : req["tools"].arr) {
                prompt += "\n" + json_dump(t);
            }
            prompt += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                      "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
                      "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
                      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                      "- Required parameters MUST be specified\n"
                      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                      "</IMPORTANT>";
            if (!first_sys.empty()) prompt += "\n\n" + first_sys;
            prompt += "<|im_end|>\n";
        } else if (!first_sys.empty() || !reasoning_inst.empty()) {
            prompt += "<|im_start|>system\n";
            if (!reasoning_inst.empty()) {
                prompt += reasoning_inst;
                if (!first_sys.empty()) prompt += "\n\n";
            }
            prompt += first_sys + "<|im_end|>\n";
        }
        out_sys_end_len = prompt.size();

        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            std::string role = (m.contains("role") && m["role"].is_str()) ? m["role"].as_str() : "user";
            std::string content = trim_ws(extract_content(m));

            if (role == "system" || role == "developer" || role == "user") {
                prompt += "<|im_start|>user\n" + content + "<|im_end|>\n";
            } else if (role == "assistant") {
                std::string rc;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_str()) {
                    rc = trim_ws(m["reasoning_content"].as_str());
                } else if (m.contains("reasoning") && m["reasoning"].is_str()) {
                    rc = trim_ws(m["reasoning"].as_str());
                }
                prompt += "<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" + content;

                if (m.contains("tool_calls") && m["tool_calls"].is_arr() && !m["tool_calls"].arr.empty()) {
                    const auto& tcs = m["tool_calls"].arr;
                    for (size_t ti = 0; ti < tcs.size(); ++ti) {
                        const JsonValue& tc = (tcs[ti].contains("function") && tcs[ti]["function"].is_obj()) ? tcs[ti]["function"] : tcs[ti];
                        std::string fname = (tc.contains("name") && tc["name"].is_str()) ? tc["name"].as_str() : "";
                        if (ti == 0) {
                            prompt += content.empty() ? "<tool_call>\n<function=" + fname + ">\n"
                                                      : "\n\n<tool_call>\n<function=" + fname + ">\n";
                        } else {
                            prompt += "\n<tool_call>\n<function=" + fname + ">\n";
                        }
                        if (tc.contains("arguments")) {
                            JsonValue args_obj;
                            if (tc["arguments"].is_str()) {
                                try { args_obj = JsonParser::parse(tc["arguments"].as_str()); } catch (...) {}
                            } else if (tc["arguments"].is_obj()) {
                                args_obj = tc["arguments"];
                            }
                            if (args_obj.is_obj()) {
                                for (const auto& kv : args_obj.obj) {
                                    std::string aval = kv.second.is_str() ? kv.second.as_str() : json_dump(kv.second);
                                    prompt += "<parameter=" + kv.first + ">\n" + aval + "\n</parameter>\n";
                                }
                            }
                        }
                        prompt += "</function>\n</tool_call>";
                    }
                }
                prompt += "<|im_end|>\n";
            } else if (role == "tool") {
                bool prev_is_tool = (i > start_idx && msgs[i - 1].contains("role") && msgs[i - 1]["role"].as_str() == "tool");
                bool next_is_tool = (i + 1 < msgs.size() && msgs[i + 1].contains("role") && msgs[i + 1]["role"].as_str() == "tool");
                if (!prev_is_tool) prompt += "<|im_start|>user";
                prompt += "\n<tool_response>\n" + content + "\n</tool_response>";
                if (!next_is_tool) prompt += "<|im_end|>\n";
            }
        }
        out_turn_end_len = prompt.size();

        prompt += "<|im_start|>assistant\n";
        if (enable_thinking) {
            prompt += "<think>\n";
        } else {
            prompt += "<think>\n\n</think>\n\n";
        }
        return prompt;
    }

    static SamplingParams parse_sampling(const JsonValue& req) {
        auto get_int = [&](const char* k, int def) -> int {
            return (req.contains(k) && (req[k].type == JsonValue::Int || req[k].type == JsonValue::Double))
                   ? (int)req[k].as_int(def) : def;
        };
        auto get_float = [&](const char* k, float def) -> float {
            return (req.contains(k) && (req[k].type == JsonValue::Int || req[k].type == JsonValue::Double))
                   ? (float)req[k].as_double(def) : def;
        };
        SamplingParams s;
        s.temperature = get_float("temperature", 0.0f);
        if (s.temperature < 0.0f) s.temperature = 0.0f;
        s.top_p = get_float("top_p", 1.0f);
        if (s.top_p <= 0.0f || s.top_p > 1.0f) s.top_p = 1.0f;
        s.min_p = get_float("min_p", 0.0f);
        if (s.min_p < 0.0f || s.min_p >= 1.0f) s.min_p = 0.0f;
        s.top_k = get_int("top_k", 0);
        if (s.top_k < 0) s.top_k = 0;
        if (req.contains("seed") && (req["seed"].type == JsonValue::Int || req["seed"].type == JsonValue::Double)) {
            s.seed = (uint64_t)req["seed"].as_int(0);
        }
        return s;
    }

    static std::vector<std::string> parse_stops(const JsonValue& req) {
        std::vector<std::string> stops;
        if (req.contains("stop")) {
            if (req["stop"].is_str() && !req["stop"].as_str().empty()) {
                stops.push_back(req["stop"].as_str());
            } else if (req["stop"].is_arr()) {
                for (const auto& v : req["stop"].arr) {
                    if (v.is_str() && !v.as_str().empty()) stops.push_back(v.as_str());
                }
            }
        }
        return stops;
    }

    void handle_chat_completions(int fd, const std::string& body) {
        if (state_.load() != 2 || !engine_) {
            send_json(fd, 503, "Service Unavailable",
                      "{\"error\":{\"message\":\"Engine is still loading or warming GPU pages. Check /health.\"}}");
            return;
        }

        JsonValue req;
        try {
            req = JsonParser::parse(body);
        } catch (...) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON payload\"}}");
            return;
        }

        auto get_bool = [&](const char* k, bool def) -> bool {
            return (req.contains(k) && req[k].type == JsonValue::Bool) ? req[k].b : def;
        };
        auto get_int = [&](const char* k, int def) -> int {
            return (req.contains(k) && (req[k].type == JsonValue::Int || req[k].type == JsonValue::Double))
                   ? (int)req[k].as_int(def) : def;
        };

        bool stream = get_bool("stream", false);
        int max_tokens = get_int("max_tokens", get_int("max_completion_tokens", 4096));
        if (max_tokens < 1) max_tokens = 1;
        if (max_tokens > 128000) max_tokens = 128000;
        int mtp_k_override = req.contains("mtp_k") ? get_int("mtp_k", -1) : -1;

        SamplingParams sampling = parse_sampling(req);
        std::vector<std::string> stops = parse_stops(req);
        std::string effort = normalize_effort(req);
        bool enable_thinking = (effort != "off");
        bool has_tools = req.contains("tools") && req["tools"].is_arr() && !req["tools"].arr.empty();
        ToolSchemaMap tool_schemas = has_tools ? build_tool_schema_map(req) : ToolSchemaMap{};

        const QwenTokenizer& tok = engine_->tokenizer();

        size_t sys_end_len = 0, turn_end_len = 0;
        std::vector<ImageData> images;
        std::vector<minicpmo::AudioData> audios;
        std::string full_prompt;
        if (arch_ == ModelArch::Qwen4Moe || arch_ == ModelArch::MiniCPMO) {
            full_prompt = build_qwen4_chat_prompt(req, effort, sys_end_len, turn_end_len, images, &audios, arch_ == ModelArch::MiniCPMO);
        } else if (arch_ == ModelArch::NemoChonk) {
            full_prompt = build_nemochonk_chat_prompt(req, effort, sys_end_len, turn_end_len);
        } else if (arch_ == ModelArch::MuseGlimmer) {
            full_prompt = build_muse_glimmer_chat_prompt(req, effort, sys_end_len, turn_end_len);
        } else {
            full_prompt = build_flash_next_chat_prompt(req, enable_thinking, effort, sys_end_len, turn_end_len);
        }

        auto ids = tok.encode(full_prompt);
        if (ids.empty()) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Empty prompt\"}}");
            return;
        }
        if ((int)ids.size() >= cfg_.load.max_ctx - 16) {
            send_json(fd, 400, "Bad Request",
                      "{\"error\":{\"message\":\"Prompt exceeds max_ctx (" + std::to_string(cfg_.load.max_ctx) + ")\"}}");
            return;
        }

        std::vector<int> checkpoint_hints;
        if (sys_end_len > 0 && sys_end_len < full_prompt.size()) {
            int cp = (int)tok.encode(full_prompt.substr(0, sys_end_len)).size();
            if (cp > 0 && cp < (int)ids.size()) checkpoint_hints.push_back(cp);
        }
        if (turn_end_len > sys_end_len && turn_end_len <= full_prompt.size()) {
            int cp = (turn_end_len == full_prompt.size())
                ? ((int)ids.size() - 1) // -1 so both exact-prompt retries and follow-up turns hit the cache
                : (int)tok.encode(full_prompt.substr(0, turn_end_len)).size();
            if (cp > 0 && cp < (int)ids.size()) checkpoint_hints.push_back(cp);
        }

        std::lock_guard<std::mutex> infer_lock(infer_mu_);
        busy_.store(true);

        using Clock = std::chrono::steady_clock;
        auto req_t0 = Clock::now();
        int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string req_id = "chatcmpl-bm-" + std::to_string(created_ts);

        uint64_t aux_hits_before = engine_->aux_hits();
        uint64_t aux_miss_before = engine_->aux_misses();

        if (stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\n" + cors_headers() +
                              "Content-Type: text/event-stream; charset=utf-8\r\n"
                              "Cache-Control: no-cache\r\n"
                              "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) {
                busy_.store(false);
                return;
            }
        }

        // Send SSE comments every 15s during long prefills so clients (e.g. Node undici 300s bodyTimeout) never drop the stream
        std::atomic<bool> prefill_done{false};
        std::thread keepalive_thr;
        if (stream) {
            keepalive_thr = std::thread([fd, &prefill_done]() {
                int ticks = 0;
                while (!prefill_done.load(std::memory_order_acquire)) {
                    usleep(50000); // 50ms wakeup so join() is fast
                    if (++ticks >= 300 && !prefill_done.load(std::memory_order_acquire)) { // every 15s
                        ticks = 0;
                        if (!send_str(fd, ": keepalive\n\n")) break;
                    }
                }
            });
        }

        auto tp0 = Clock::now();
        PrefillResult pf;
        if (auto* mc = dynamic_cast<minicpmo::MiniCPMOEngine*>(engine_.get());
            mc && (!images.empty() || !audios.empty())) {
            mc->prefill_omni(ids, images, audios, sampling, pf);
        } else if (!images.empty() && info_.supports_vision) {
            pf = engine_->prefill_multimodal(ids, images, sampling);
        } else {
            pf = engine_->prefill_cached(ids, checkpoint_hints, sampling);
        }
        prefill_done.store(true, std::memory_order_release);
        if (keepalive_thr.joinable()) keepalive_thr.join();
        int32_t cur_tok = pf.first_token;
        auto tp1 = Clock::now();
        double prefill_ms = (pf.prefill_ms > 0.0) ? pf.prefill_ms : std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double ttft_ms = std::chrono::duration<double, std::milli>(tp1 - req_t0).count();
        size_t effective_prompt_tokens = (pf.expanded_prompt_tokens > 0) ? (size_t)pf.expanded_prompt_tokens : ids.size();

        enum ParseState { IN_THINK, AFTER_THINK_WS, IN_CONTENT, IN_TOOL_CALL, MG_HEADER };
        bool is_mistral = (arch_ == ModelArch::NemoChonk);
        bool is_mg = (arch_ == ModelArch::MuseGlimmer);
        bool mg_forced_user = is_mg && !enable_thinking && !has_tools;
        ParseState pstate = is_mg ? (mg_forced_user ? IN_CONTENT : MG_HEADER)
                                  : ((!is_mistral && enable_thinking) ? IN_THINK : IN_CONTENT);
        std::string utf8_pending;
        std::string parse_buf;
        std::string tool_buf;

        std::string full_reasoning;
        std::string full_content;
        std::vector<ParsedToolCall> parsed_tools;
        bool client_alive = true;
        bool hit_stop = false;
        int emitted_tokens = 0;

        auto send_delta_field = [&](const char* field, const std::string& delta) -> bool {
            if (delta.empty()) return true;
            if (strcmp(field, "reasoning_content") == 0) full_reasoning += delta;
            else full_content += delta;
            if (!stream) return true;
            std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                             std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                             "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field) + "\":\"" +
                             json_escape(delta) + "\"},\"finish_reason\":null}]}\n\n";
            return send_str(fd, ev);
        };

        auto emit_tool_call = [&](const ParsedToolCall& tc, int idx) -> bool {
            parsed_tools.push_back(tc);
            if (!stream) return true;
            std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                             std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                             "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                             std::to_string(idx) + ",\"id\":\"" + json_escape(tc.id) +
                             "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.name) +
                             "\",\"arguments\":\"" + json_escape(tc.arguments_json) +
                             "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(fd, ev);
        };

        auto parse_mistral_tc = [&](const std::string& raw, int call_idx, ParsedToolCall& out) -> bool {
            size_t args_pos = raw.find("[ARGS]");
            if (args_pos == std::string::npos) return false;
            std::string head = raw.substr(0, args_pos);
            out.id = "call_bm_" + std::to_string(call_idx);
            size_t cid_pos = head.find("[CALL_ID]");
            if (cid_pos != std::string::npos) {
                out.name = trim_ws(head.substr(0, cid_pos));
                std::string cid = trim_ws(head.substr(cid_pos + 9));
                if (!cid.empty()) out.id = cid;
            } else {
                out.name = trim_ws(head);
            }
            std::string a = trim_ws(raw.substr(args_pos + 6));
            out.arguments_json = a.empty() ? "{}" : a;
            return !out.name.empty();
        };

        auto feed_text = [&](const std::string& piece, bool flush_all) -> bool {
            parse_buf += piece;

            // Dedicated Muse-Glimmer channel/recipient streaming parser:
            //   to=self<|message|>...<|eom|> -> reasoning_content
            //   to=user<|message|>...<|eot|> / to=commentary<|message|>...<|eom|> -> content
            //   <atem:function_calls>...</atem:function_calls> -> tool_calls
            if (is_mg) {
                const std::string MSG_TAG = "<|message|>";
                const std::string EOM_TAG = "<|eom|>";
                const std::string ATEM_START = "<atem:function_calls>";
                const std::string ATEM_END = "</atem:function_calls>";

                while (!parse_buf.empty() || (flush_all && pstate == IN_TOOL_CALL && !tool_buf.empty())) {
                    if (pstate == MG_HEADER) {
                        size_t mp = parse_buf.find(MSG_TAG);
                        if (mp != std::string::npos) {
                            std::string hdr = parse_buf.substr(0, mp);
                            parse_buf.erase(0, mp + MSG_TAG.size());
                            if (hdr.find("to=self") != std::string::npos) {
                                pstate = IN_THINK;
                            } else if (hdr.find("to=user") != std::string::npos || hdr.find("to=commentary") != std::string::npos) {
                                pstate = IN_CONTENT;
                            } else if (has_tools && hdr.find("to=") != std::string::npos) {
                                pstate = IN_CONTENT; // will catch <atem:function_calls> immediately
                            } else {
                                pstate = IN_CONTENT;
                            }
                            continue;
                        }
                        if (flush_all) {
                            // Never saw <|message|>; emit raw as content
                            if (!send_delta_field("content", parse_buf)) return false;
                            parse_buf.clear();
                        }
                        break;
                    } else if (pstate == IN_THINK) {
                        size_t ep = parse_buf.find(EOM_TAG);
                        if (ep != std::string::npos) {
                            if (!send_delta_field("reasoning_content", parse_buf.substr(0, ep))) return false;
                            parse_buf.erase(0, ep + EOM_TAG.size());
                            pstate = MG_HEADER;
                            continue;
                        }
                        if (flush_all) {
                            if (!send_delta_field("reasoning_content", parse_buf)) return false;
                            parse_buf.clear();
                            break;
                        }
                        size_t hold = partial_tag_suffix(parse_buf, EOM_TAG);
                        if (parse_buf.size() > hold) {
                            if (!send_delta_field("reasoning_content", parse_buf.substr(0, parse_buf.size() - hold))) return false;
                            parse_buf.erase(0, parse_buf.size() - hold);
                        }
                        break;
                    } else if (pstate == IN_CONTENT) {
                        size_t ep = parse_buf.find(EOM_TAG);
                        size_t ap = has_tools ? parse_buf.find(ATEM_START) : std::string::npos;
                        if (ap != std::string::npos && (ep == std::string::npos || ap < ep)) {
                            if (!send_delta_field("content", parse_buf.substr(0, ap))) return false;
                            parse_buf.erase(0, ap + ATEM_START.size());
                            tool_buf.clear();
                            pstate = IN_TOOL_CALL;
                            continue;
                        }
                        if (ep != std::string::npos) {
                            if (!send_delta_field("content", parse_buf.substr(0, ep))) return false;
                            parse_buf.erase(0, ep + EOM_TAG.size());
                            pstate = MG_HEADER;
                            continue;
                        }
                        if (flush_all) {
                            if (!send_delta_field("content", parse_buf)) return false;
                            parse_buf.clear();
                            break;
                        }
                        size_t hold = partial_tag_suffix(parse_buf, EOM_TAG);
                        if (has_tools) hold = std::max(hold, partial_tag_suffix(parse_buf, ATEM_START));
                        if (parse_buf.size() > hold) {
                            if (!send_delta_field("content", parse_buf.substr(0, parse_buf.size() - hold))) return false;
                            parse_buf.erase(0, parse_buf.size() - hold);
                        }
                        break;
                    } else if (pstate == IN_TOOL_CALL) {
                        tool_buf += parse_buf;
                        parse_buf.clear();
                        size_t end_pos = tool_buf.find(ATEM_END);
                        if (end_pos != std::string::npos) {
                            std::string block = tool_buf.substr(0, end_pos);
                            std::string rest = tool_buf.substr(end_pos + ATEM_END.size());
                            tool_buf.clear();
                            ParsedToolCall tc;
                            if (parse_atem_tool_call(block, (int)parsed_tools.size(), tc, &tool_schemas)) {
                                if (!emit_tool_call(tc, (int)parsed_tools.size())) return false;
                            }
                            parse_buf = rest;
                            pstate = IN_CONTENT;
                            continue;
                        }
                        if (flush_all && !tool_buf.empty()) {
                            ParsedToolCall tc;
                            if (parse_atem_tool_call(tool_buf, (int)parsed_tools.size(), tc, &tool_schemas)) {
                                if (!emit_tool_call(tc, (int)parsed_tools.size())) return false;
                            }
                            tool_buf.clear();
                        }
                        break;
                    }
                }
                return true;
            }

            const std::string START_THINK = is_mistral ? "[THINK]"      : "<think>";
            const std::string END_THINK   = is_mistral ? "[/THINK]"     : "</think>";
            const std::string START_TC    = is_mistral ? "[TOOL_CALLS]" : "<tool_call>";
            const std::string END_TC      = is_mistral ? "[TOOL_CALLS]" : "</tool_call>";

            while (!parse_buf.empty() || (flush_all && pstate == IN_TOOL_CALL && !tool_buf.empty())) {
                if (pstate == IN_THINK) {
                    size_t pos = parse_buf.find(END_THINK);
                    if (pos != std::string::npos) {
                        if (!send_delta_field("reasoning_content", parse_buf.substr(0, pos))) return false;
                        parse_buf.erase(0, pos + END_THINK.size());
                        pstate = AFTER_THINK_WS;
                        continue;
                    }
                    if (flush_all) {
                        if (!send_delta_field("reasoning_content", parse_buf)) return false;
                        parse_buf.clear();
                        break;
                    }
                    size_t hold = partial_tag_suffix(parse_buf, END_THINK);
                    if (parse_buf.size() > hold) {
                        if (!send_delta_field("reasoning_content", parse_buf.substr(0, parse_buf.size() - hold))) return false;
                        parse_buf.erase(0, parse_buf.size() - hold);
                    }
                    break;
                } else if (pstate == AFTER_THINK_WS) {
                    size_t j = 0;
                    while (j < parse_buf.size() && (parse_buf[j] == '\n' || parse_buf[j] == '\r')) ++j;
                    parse_buf.erase(0, j);
                    if (!parse_buf.empty()) pstate = IN_CONTENT;
                    else break;
                } else if (pstate == IN_CONTENT) {
                    if (is_mistral) {
                        size_t tp = parse_buf.find(START_THINK);
                        size_t cp = has_tools ? parse_buf.find(START_TC) : std::string::npos;
                        if (tp != std::string::npos && (cp == std::string::npos || tp < cp)) {
                            if (!send_delta_field("content", parse_buf.substr(0, tp))) return false;
                            parse_buf.erase(0, tp + START_THINK.size());
                            pstate = IN_THINK;
                            continue;
                        }
                        if (cp != std::string::npos) {
                            if (!send_delta_field("content", parse_buf.substr(0, cp))) return false;
                            parse_buf.erase(0, cp + START_TC.size());
                            tool_buf.clear();
                            pstate = IN_TOOL_CALL;
                            continue;
                        }
                        if (flush_all) {
                            if (!send_delta_field("content", parse_buf)) return false;
                            parse_buf.clear();
                            break;
                        }
                        size_t hold = partial_tag_suffix(parse_buf, START_THINK);
                        if (has_tools) hold = std::max(hold, partial_tag_suffix(parse_buf, START_TC));
                        if (parse_buf.size() > hold) {
                            if (!send_delta_field("content", parse_buf.substr(0, parse_buf.size() - hold))) return false;
                            parse_buf.erase(0, parse_buf.size() - hold);
                        }
                        break;
                    } else if (has_tools) {
                        size_t pos = parse_buf.find(START_TC);
                        if (pos != std::string::npos) {
                            if (!send_delta_field("content", parse_buf.substr(0, pos))) return false;
                            parse_buf.erase(0, pos + START_TC.size());
                            tool_buf.clear();
                            pstate = IN_TOOL_CALL;
                            continue;
                        }
                        if (flush_all) {
                            if (!send_delta_field("content", parse_buf)) return false;
                            parse_buf.clear();
                            break;
                        }
                        size_t hold = partial_tag_suffix(parse_buf, START_TC);
                        if (parse_buf.size() > hold) {
                            if (!send_delta_field("content", parse_buf.substr(0, parse_buf.size() - hold))) return false;
                            parse_buf.erase(0, parse_buf.size() - hold);
                        }
                        break;
                    } else {
                        if (!send_delta_field("content", parse_buf)) return false;
                        parse_buf.clear();
                        break;
                    }
                } else if (pstate == IN_TOOL_CALL) {
                    tool_buf += parse_buf;
                    parse_buf.clear();
                    size_t end_pos = tool_buf.find(END_TC);
                    if (end_pos != std::string::npos) {
                        std::string block = tool_buf.substr(0, end_pos);
                        std::string rest = tool_buf.substr(end_pos + END_TC.size());
                        tool_buf.clear();
                        ParsedToolCall tc;
                        bool ok_tc = is_mistral ? parse_mistral_tc(block, (int)parsed_tools.size(), tc)
                                                : parse_qwen_tool_call(block, (int)parsed_tools.size(), tc, &tool_schemas);
                        if (ok_tc) {
                            if (!emit_tool_call(tc, (int)parsed_tools.size())) return false;
                        }
                        parse_buf = rest;
                        pstate = is_mistral ? IN_TOOL_CALL : AFTER_THINK_WS;
                        continue;
                    }
                    if (flush_all && !tool_buf.empty()) {
                        ParsedToolCall tc;
                        bool ok_tc = is_mistral ? parse_mistral_tc(tool_buf, (int)parsed_tools.size(), tc)
                                                : parse_qwen_tool_call(tool_buf, (int)parsed_tools.size(), tc, &tool_schemas);
                        if (ok_tc) {
                            if (!emit_tool_call(tc, (int)parsed_tools.size())) return false;
                        }
                        tool_buf.clear();
                    }
                    break;
                }
            }
            return true;
        };

        auto is_stop_tok = [&](int32_t t) {
            return (t == info_.eos_token_id || t == info_.im_end_token_id);
        };

        auto check_stop_str = [&]() -> bool {
            if (stops.empty()) return false;
            for (const auto& s : stops) {
                if (full_content.size() >= s.size() &&
                    full_content.compare(full_content.size() - s.size(), s.size(), s) == 0) {
                    return true;
                }
            }
            return false;
        };

        if (is_stop_tok(cur_tok)) {
            hit_stop = true;
        } else {
            emitted_tokens++;
            utf8_pending += tok.decode_token(cur_tok);
            std::string clean = pop_valid_utf8(utf8_pending);
            if (!feed_text(clean, false)) client_alive = false;
            if (check_stop_str()) hit_stop = true;
        }

        StreamStats ss{};
        auto td0 = Clock::now();
        if (!hit_stop && client_alive && emitted_tokens < max_tokens && engine_->current_pos() < cfg_.load.max_ctx - 2) {
            int rem = std::min(max_tokens - emitted_tokens, cfg_.load.max_ctx - 2 - engine_->current_pos());
            ss = engine_->generate_stream(
                cur_tok, rem, info_.eos_token_id, info_.im_end_token_id, sampling,
                [&](int32_t nt) -> bool {
                    emitted_tokens++;
                    utf8_pending += tok.decode_token(nt);
                    std::string clean = pop_valid_utf8(utf8_pending);
                    if (!feed_text(clean, false)) { client_alive = false; return false; }
                    if (check_stop_str()) { hit_stop = true; return false; }
                    return emitted_tokens < max_tokens;
                },
                mtp_k_override);
            if (ss.hit_eos) hit_stop = true;
        }
        auto td1 = Clock::now();

        if (client_alive) {
            feed_text(utf8_pending, true);
            utf8_pending.clear();
        }

        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        double prefill_tps = (pf.computed_tokens > 0 && prefill_ms > 0.0) ? (pf.computed_tokens * 1000.0 / prefill_ms) : 0.0;
        double decode_tps  = (ss.generated_tokens > 0 && decode_ms > 0.0) ? (ss.generated_tokens * 1000.0 / decode_ms) : 0.0;
        double avg_tok_round = (ss.spec_rounds > 0) ? ((double)ss.generated_tokens / ss.spec_rounds) : 1.0;
        uint64_t aux_hits_req = engine_->aux_hits() - aux_hits_before;
        uint64_t aux_miss_req = engine_->aux_misses() - aux_miss_before;

        {
            std::lock_guard<std::mutex> lk(status_mu_);
            last_prefill_tps_ = prefill_tps;
            last_decode_tps_  = decode_tps;
            last_spec_al_     = avg_tok_round;
        }

        char metrics_json[768];
        snprintf(metrics_json, sizeof(metrics_json),
                 "{\"arch\":\"%s\",\"spec_mode\":\"%s\","
                 "\"prefill_tokens\":%zu,\"cached_tokens\":%d,\"computed_tokens\":%d,\"completion_tokens\":%d,"
                 "\"vision_images\":%zu,\"vision_ms\":%.1f,"
                 "\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"ttft_ms\":%.1f,"
                 "\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.2f,\"avg_tok_round\":%.2f,"
                 "\"spec_rounds\":%d,\"spec_drafted\":%d,\"spec_accepted\":%d,"
                 "\"aux_cpu_ms\":%.2f,\"aux_hits\":%llu,\"aux_misses\":%llu}",
                 arch_name(arch_), json_escape(info_.spec_mode).c_str(),
                 effective_prompt_tokens, pf.cached_tokens, pf.computed_tokens, emitted_tokens,
                 images.size(), pf.vision_ms,
                 prefill_ms, decode_ms, ttft_ms, prefill_tps, decode_tps, avg_tok_round,
                 ss.spec_rounds, ss.spec_drafted, ss.spec_accepted,
                 pf.aux_ms + ss.aux_ms,
                 (unsigned long long)aux_hits_req, (unsigned long long)aux_miss_req);

        const char* finish_reason = !parsed_tools.empty()
            ? "tool_calls"
            : ((!hit_stop && emitted_tokens >= max_tokens) ? "length" : "stop");

        fprintf(stderr, "[baremetal/%s] %zu prompt (%d cached, %d new, %zu img/%.0fms) -> %d gen (%zu tools) | pp %.1f tok/s (%.0f ms) | tg %.2f tok/s (AL=%.2f)\n",
                arch_name(arch_), effective_prompt_tokens, pf.cached_tokens, pf.computed_tokens, images.size(), pf.vision_ms,
                emitted_tokens, parsed_tools.size(), prefill_tps, prefill_ms, decode_tps, avg_tok_round);
        fflush(stderr);

        if (stream) {
            if (client_alive) {
                std::string fin = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                  std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                                  "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}],"
                                  "\"usage\":{\"prompt_tokens\":" + std::to_string(effective_prompt_tokens) +
                                  ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(pf.cached_tokens) +
                                  "},\"completion_tokens\":" + std::to_string(emitted_tokens) +
                                  ",\"total_tokens\":" + std::to_string(effective_prompt_tokens + emitted_tokens) +
                                  "},\"baremetal_metrics\":" + metrics_json + "}\n\n"
                                  "data: [DONE]\n\n";
                send_str(fd, fin);
            }
        } else {
            std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(full_content) + "\"";
            if (!full_reasoning.empty()) {
                msg_json += ",\"reasoning_content\":\"" + json_escape(full_reasoning) + "\"";
            }
            if (!parsed_tools.empty()) {
                msg_json += ",\"tool_calls\":[";
                for (size_t ti = 0; ti < parsed_tools.size(); ++ti) {
                    if (ti > 0) msg_json += ",";
                    msg_json += "{\"id\":\"" + json_escape(parsed_tools[ti].id) +
                                "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(parsed_tools[ti].name) +
                                "\",\"arguments\":\"" + json_escape(parsed_tools[ti].arguments_json) + "\"}}";
                }
                msg_json += "]";
            }
            msg_json += "}";

            std::string resp = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
                               std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                               "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                               ",\"finish_reason\":\"" + finish_reason + "\"}],"
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(effective_prompt_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(pf.cached_tokens) +
                               "},\"completion_tokens\":" + std::to_string(emitted_tokens) +
                               ",\"total_tokens\":" + std::to_string(effective_prompt_tokens + emitted_tokens) +
                               "},\"baremetal_metrics\":" + metrics_json + "}";
            send_json(fd, 200, "OK", resp);
        }
        busy_.store(false);
    }

    void handle_completions(int fd, const std::string& body) {
        if (state_.load() != 2 || !engine_) {
            send_json(fd, 503, "Service Unavailable",
                      "{\"error\":{\"message\":\"Engine is still loading or warming GPU pages. Check /health.\"}}");
            return;
        }
        JsonValue req;
        try {
            req = JsonParser::parse(body);
        } catch (...) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON payload\"}}");
            return;
        }
        std::string prompt = (req.contains("prompt") && req["prompt"].is_str()) ? req["prompt"].as_str() : "";
        bool stream = (req.contains("stream") && req["stream"].type == JsonValue::Bool) ? req["stream"].b : false;
        int max_tokens = (req.contains("max_tokens") && (req["max_tokens"].type == JsonValue::Int || req["max_tokens"].type == JsonValue::Double))
                         ? (int)req["max_tokens"].as_int(256) : 256;
        if (max_tokens < 1) max_tokens = 1;
        if (max_tokens > 16384) max_tokens = 16384;
        int mtp_k_override = (req.contains("mtp_k") && (req["mtp_k"].type == JsonValue::Int || req["mtp_k"].type == JsonValue::Double))
                             ? (int)req["mtp_k"].as_int(-1) : -1;
        SamplingParams sampling = parse_sampling(req);

        const QwenTokenizer& tok = engine_->tokenizer();
        auto ids = tok.encode(prompt);
        if (ids.empty()) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Empty prompt\"}}");
            return;
        }

        std::lock_guard<std::mutex> infer_lock(infer_mu_);
        busy_.store(true);

        int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string req_id = "cmpl-bm-" + std::to_string(created_ts);

        if (stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\n" + cors_headers() +
                              "Content-Type: text/event-stream; charset=utf-8\r\n"
                              "Cache-Control: no-cache\r\n"
                              "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) { busy_.store(false); return; }
        }

        PrefillResult pf = engine_->prefill_cached(ids, {}, sampling);
        int32_t cur_tok = pf.first_token;
        std::string utf8_pending, full_text;
        bool client_alive = true, hit_stop = false;
        int emitted = 0;

        auto emit_piece = [&](const std::string& p) -> bool {
            if (p.empty()) return true;
            full_text += p;
            if (!stream) return true;
            std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                             std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                             "\",\"choices\":[{\"text\":\"" + json_escape(p) + "\",\"index\":0,\"finish_reason\":null}]}\n\n";
            return send_str(fd, ev);
        };

        auto is_stop_tok = [&](int32_t t) { return (t == info_.eos_token_id || t == info_.im_end_token_id); };

        if (is_stop_tok(cur_tok)) {
            hit_stop = true;
        } else {
            emitted++;
            utf8_pending += tok.decode_token(cur_tok);
            if (!emit_piece(pop_valid_utf8(utf8_pending))) client_alive = false;
        }
        if (!hit_stop && client_alive && emitted < max_tokens && engine_->current_pos() < cfg_.load.max_ctx - 2) {
            int rem = std::min(max_tokens - emitted, cfg_.load.max_ctx - 2 - engine_->current_pos());
            StreamStats ss = engine_->generate_stream(
                cur_tok, rem, info_.eos_token_id, info_.im_end_token_id, sampling,
                [&](int32_t nt) -> bool {
                    emitted++;
                    utf8_pending += tok.decode_token(nt);
                    if (!emit_piece(pop_valid_utf8(utf8_pending))) { client_alive = false; return false; }
                    return emitted < max_tokens;
                },
                mtp_k_override);
            if (ss.hit_eos) hit_stop = true;
        }
        if (client_alive && !utf8_pending.empty()) emit_piece(utf8_pending);

        const char* fr = (!hit_stop && emitted >= max_tokens) ? "length" : "stop";
        if (stream) {
            if (client_alive) {
                std::string fin = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                                  std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                                  "\",\"choices\":[{\"text\":\"\",\"index\":0,\"finish_reason\":\"" + fr + "\"}]}\n\n"
                                  "data: [DONE]\n\n";
                send_str(fd, fin);
            }
        } else {
            std::string resp = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                               std::to_string(created_ts) + ",\"model\":\"" + json_escape(model_name_) +
                               "\",\"choices\":[{\"text\":\"" + json_escape(full_text) +
                               "\",\"index\":0,\"finish_reason\":\"" + fr + "\"}],"
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(ids.size()) +
                               ",\"completion_tokens\":" + std::to_string(emitted) +
                               ",\"total_tokens\":" + std::to_string(ids.size() + emitted) + "}}";
            send_json(fd, 200, "OK", resp);
        }
        busy_.store(false);
    }

    void handle_audio_speech(int fd, const std::string& body) {
        if (state_.load() != 2 || !engine_) {
            send_json(fd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Model is still loading\"}}");
            return;
        }
        auto* mc = dynamic_cast<minicpmo::MiniCPMOEngine*>(engine_.get());
        if (!mc) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Active model does not support TTS (/v1/audio/speech)\"}}");
            return;
        }
        JsonValue req;
        try {
            req = JsonParser::parse(body);
        } catch (...) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
            return;
        }
        std::string input = req.contains("input") && req["input"].is_str() ? req["input"].as_str() : "";
        if (input.empty()) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing 'input' text\"}}");
            return;
        }
        int max_toks = req.contains("max_tokens") ? (int)req["max_tokens"].as_int(250) : 250;
        float temp = req.contains("temperature") ? (float)req["temperature"].as_double(0.7) : 0.7f;

        std::lock_guard<std::mutex> lk(infer_mu_);
        busy_.store(true);
        minicpmo::TTSResult tts;
        bool ok = mc->synthesize_speech(input, std::clamp(max_toks, 10, 2000), temp, tts);
        busy_.store(false);
        if (!ok || tts.wav_bytes.empty()) {
            send_json(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"TTS synthesis failed\"}}");
            return;
        }
        std::string hdr = "HTTP/1.1 200 OK\r\n"
                          "Content-Type: audio/wav\r\n"
                          "Content-Length: " + std::to_string(tts.wav_bytes.size()) + "\r\n"
                          "X-TTS-Tokens: " + std::to_string(tts.speech_tokens.size()) + "\r\n" +
                          cors_headers() + "Connection: close\r\n\r\n";
        send_all(fd, hdr.data(), hdr.size());
        send_all(fd, (const char*)tts.wav_bytes.data(), tts.wav_bytes.size());
    }

    void handle_client(int fd) {
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        std::string raw;
        raw.reserve(4096);
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_length = 0;

        while (true) {
            ssize_t n = recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdrs = raw.substr(0, header_end);
                    std::string lower = hdrs;
                    for (char& c : lower) if (c >= 'A' && c <= 'Z') c += 32;
                    size_t cl = lower.find("content-length:");
                    if (cl != std::string::npos) {
                        size_t eol = lower.find("\r\n", cl);
                        std::string val = hdrs.substr(cl + 15, (eol == std::string::npos ? hdrs.size() : eol) - (cl + 15));
                        try { content_length = (size_t)std::stoul(val); } catch (...) { content_length = 0; }
                    }
                }
            }
            if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) break;
            if (raw.size() > 64 * 1024 * 1024) break;
        }

        if (header_end == std::string::npos) {
            close(fd);
            return;
        }

        std::string req_line = raw.substr(0, raw.find("\r\n"));
        std::istringstream iss(req_line);
        std::string method, path;
        iss >> method >> path;
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);

        std::string body = (raw.size() >= header_end + 4) ? raw.substr(header_end + 4, content_length) : "";

        if (method == "OPTIONS") {
            std::string resp = "HTTP/1.1 204 No Content\r\n" + cors_headers() + "Connection: close\r\n\r\n";
            send_str(fd, resp);
        } else if (method == "GET" && (path == "/" || path == "/showcase" || path == "/showcase.html")) {
            std::string sp = cfg_.showcase_path.empty() ? "showcase.html" : cfg_.showcase_path;
            send_html_file(fd, sp);
        } else if (method == "GET" && path == "/health") {
            handle_health(fd);
        } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            handle_models(fd);
        } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            handle_chat_completions(fd, body);
        } else if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
            handle_completions(fd, body);
        } else if (method == "POST" && (path == "/v1/audio/speech" || path == "/audio/speech")) {
            handle_audio_speech(fd, body);
        } else if (method == "POST" && path == "/v1/music/generate") {
            handle_music_generate(fd, body);
        } else if (method == "POST" && path == "/v1/music/cancel") {
            handle_music_cancel(fd);
        } else if (method == "GET" && path == "/v1/music/library") {
            handle_music_library(fd);
        } else if (method == "DELETE" && path.rfind("/v1/music/track/", 0) == 0) {
            handle_music_delete(fd, path.substr(16));
        } else if (method == "GET" && path.rfind("/v1/music/audio/", 0) == 0) {
            handle_music_audio(fd, path.substr(16));
        } else {
            send_json(fd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        }
        close(fd);
    }

public:
    explicit HttpServer(const ServerConfig& cfg) : cfg_(cfg) {
        model_name_ = basename_of(cfg_.load.model_dir);
    }

    int run() {
        signal(SIGPIPE, SIG_IGN);

        arch_ = detect_arch(cfg_.load.model_dir);
        if (arch_ == ModelArch::Unknown) {
            fprintf(stderr, "[baremetal-server] Unsupported or missing config.json in %s\n", cfg_.load.model_dir.c_str());
            return 1;
        }
        engine_ = create_engine(arch_);
        if (!engine_) {
            fprintf(stderr, "[baremetal-server] Failed to construct engine for arch %s\n", arch_name(arch_));
            return 1;
        }

        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("socket"); return 1; }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)cfg_.port);
        inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);

        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0) {
            perror("bind");
            close(srv);
            return 1;
        }
        if (listen(srv, 16) < 0) {
            perror("listen");
            close(srv);
            return 1;
        }

        fprintf(stderr, "[baremetal-server] Listening on http://%s:%d (arch: %s, model: %s, max_ctx: %d)\n",
                cfg_.host.c_str(), cfg_.port, arch_label(arch_), model_name_.c_str(), cfg_.load.max_ctx);
        fflush(stderr);

        std::thread loader([this]() {
            using Clock = std::chrono::steady_clock;
            auto t0 = Clock::now();
            if (!engine_->load(cfg_.load)) {
                std::lock_guard<std::mutex> lk(status_mu_);
                stage_msg_ = "Engine initialization failed";
                state_.store(-1);
                return;
            }
            info_ = engine_->info();
            auto t1 = Clock::now();
            {
                std::lock_guard<std::mutex> lk(status_mu_);
                load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
                stage_msg_ = "Warming M1 Ultra GPU pipelines...";
            }
            state_.store(1);

            auto tw0 = Clock::now();
            {
                std::lock_guard<std::mutex> lk(infer_mu_);
                engine_->warm_pipelines();
            }
            auto tw1 = Clock::now();
            {
                std::lock_guard<std::mutex> lk(status_mu_);
                warm_ms_ = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                stage_msg_ = "Ready";
            }
            state_.store(2);
            fprintf(stderr, "[baremetal-server] READY (%s | spec=%s | load=%.0f ms, warm=%.0f ms, core=%.2f GB, max_ctx=%d)\n",
                    arch_label(arch_), info_.spec_mode.c_str(), load_ms_, warm_ms_,
                    (double)info_.core_weight_bytes / 1e9, cfg_.load.max_ctx);
            fflush(stderr);
            if (cfg_.on_ready && arch_ != ModelArch::AceMusic) {
                cfg_.on_ready(model_name_, cfg_.port, cfg_.load.max_ctx, info_.supports_vision);
            }
        });
        loader.detach();

        while (running_.load()) {
            sockaddr_in cli{};
            socklen_t clilen = sizeof(cli);
            int cfd = accept(srv, (sockaddr*)&cli, &clilen);
            if (cfd < 0) continue;
            std::thread(&HttpServer::handle_client, this, cfd).detach();
        }
        close(srv);
        return 0;
    }
};

} // namespace baremetal
