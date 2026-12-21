#import <Foundation/Foundation.h>
#include "../core/http_server.hpp"
#include "../core/json.hpp"
#include "../core/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

using namespace baremetal;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
        printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        printf("[FAIL] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    }
}

// Reference pre-tokenizer using macOS ICU NSRegularExpression with Qwen's exact regex
static std::vector<std::string> icu_qwen_pretokenize(const std::string& s) {
    NSString* pattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    NSError* err = nil;
    NSRegularExpression* rx = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&err];
    if (!rx) return {};
    NSString* ns = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    NSArray<NSTextCheckingResult*>* matches = [rx matchesInString:ns options:0 range:NSMakeRange(0, ns.length)];
    std::vector<std::string> out;
    for (NSTextCheckingResult* m in matches) {
        NSString* sub = [ns substringWithRange:m.range];
        out.emplace_back([sub UTF8String]);
    }
    return out;
}

static std::string join_chunks(const std::vector<std::string>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ", ";
        out += "\"" + json_escape(v[i]) + "\"";
    }
    out += "]";
    return out;
}

// Expose pre_tokenize via a tiny subclass probe? pre_tokenize is private in QwenTokenizer;
// instead verify via real tokenizer encode/decode AND exact ICU parity helper on loaded models!
static void test_strict_json_parser() {
    auto throws_strict = [](const std::string& s) {
        try {
            (void)JsonParser::parse_strict(s);
            return false;
        } catch (...) {
            return true;
        }
    };

    check(throws_strict("---\nname: sketchfab-rip\n---\n"),
          "JsonParser rejects YAML frontmatter '---' (must not parse as 0)");
    check(throws_strict("-"),
          "JsonParser rejects lone '-'");
    check(throws_strict("- item one\n- item two"),
          "JsonParser rejects markdown bullet list");
    check(throws_strict("1. First step\n2. Second step"),
          "JsonParser::parse_strict rejects numbered markdown list");
    check(throws_strict("{\"a\": 1} trailing text"),
          "JsonParser::parse_strict rejects trailing non-whitespace");
    check(throws_strict("12."),
          "JsonParser rejects trailing dot without fraction digits");
    check(throws_strict("1e+"),
          "JsonParser rejects exponent without digits");

    JsonValue n = JsonParser::parse_strict("-42.5e-1");
    check(n.type == JsonValue::Double && n.d < -4.24 && n.d > -4.26,
          "JsonParser::parse_strict accepts valid negative scientific float");
}

static void test_tool_call_parser() {
    // OpenAI tools request with Pi-like write / edit / bash schemas
    std::string req_json = R"({
      "tools": [
        {
          "type": "function",
          "function": {
            "name": "write",
            "parameters": {
              "type": "object",
              "properties": {
                "path":    {"type": "string"},
                "content": {"type": "string"}
              },
              "required": ["path", "content"]
            }
          }
        },
        {
          "type": "function",
          "function": {
            "name": "bash",
            "parameters": {
              "type": "object",
              "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"}
              }
            }
          }
        },
        {
          "type": "function",
          "function": {
            "name": "config_set",
            "parameters": {
              "type": "object",
              "properties": {
                "enabled": {"type": "boolean"},
                "options": {"type": "object"},
                "tags":    {"type": "array"}
              }
            }
          }
        }
      ]
    })";
    JsonValue req = JsonParser::parse_strict(req_json);
    ToolSchemaMap schemas = build_tool_schema_map(req);

    // 1. Path with leading slash, hidden dot-dir, hyphen, extension + YAML frontmatter Markdown content
    const std::string expected_path = "/Users/admin/.agents/skills/sketchfab-rip/SKILL.md";
    const std::string expected_md =
        "---\n"
        "name: sketchfab-rip\n"
        "description: Download & extract Sketchfab 3D models (JSON-like: {\"ok\": true}).\n"
        "---\n\n"
        "# Sketchfab Rip\n"
        "- Run `/Users/admin/.agents/skills/sketchfab-rip/scripts/verify_glb.py`\n"
        "1. Check `struct.unpack('<4sII', d[:12])`\n"
        "```python\n"
        "print(\"hello\\nworld\")\n"
        "```";

    std::string xml_write =
        "\n<function=write>\n"
        "<parameter=path>\n" + expected_path + "\n</parameter>\n"
        "<parameter=content>\n" + expected_md + "\n</parameter>\n"
        "</function>\n";

    // Test WITH schema
    {
        ParsedToolCall tc;
        bool ok = parse_qwen_tool_call(xml_write, 0, tc, &schemas);
        JsonValue args = JsonParser::parse_strict(tc.arguments_json);
        check(ok && tc.name == "write", "XML write tool call parsed (with schema)");
        check(args["path"].is_str() && args["path"].as_str() == expected_path,
              "Path preserved verbatim without injected spaces",
              args["path"].is_str() ? args["path"].as_str() : "not-string");
        check(args["content"].is_str() && args["content"].as_str() == expected_md,
              "YAML frontmatter + multiline markdown content serialized as exact string (with schema)",
              args["content"].is_str() ? "string mismatch" : "NON-STRING TYPE!");
    }

    // Test WITHOUT schema (fallback path must ALSO never turn YAML frontmatter into 0!)
    {
        ParsedToolCall tc;
        bool ok = parse_qwen_tool_call(xml_write, 1, tc, nullptr);
        JsonValue args = JsonParser::parse_strict(tc.arguments_json);
        check(ok && args["content"].is_str() && args["content"].as_str() == expected_md,
              "YAML frontmatter content stays string even WITHOUT schema");
    }

    // 2. Pure JSON / number / boolean file content inside write(content=...) MUST remain a string!
    for (const std::string& raw_content : {
             std::string("{\"model\": \"oQ6e\", \"paths\": [\"/Users/admin/.agents/skills/sketchfab-rip/SKILL.md\"]}"),
             std::string("[1, 2, 3]"),
             std::string("true"),
             std::string("0"),
             std::string("-123.45"),
         }) {
        std::string blk = "<function=write>\n<parameter=path>\n/tmp/test.json\n</parameter>\n"
                          "<parameter=content>\n" + raw_content + "\n</parameter>\n</function>";
        ParsedToolCall tc;
        bool ok = parse_qwen_tool_call(blk, 2, tc, &schemas);
        JsonValue args = JsonParser::parse_strict(tc.arguments_json);
        check(ok && args["content"].is_str() && args["content"].as_str() == raw_content,
              ("Schema string enforcement on write(content=" + raw_content.substr(0, 18) + ")").c_str());
    }

    // 3. Non-string schema params (integer, boolean, object, array) still coerce properly
    {
        std::string blk = "<function=bash>\n<parameter=command>\ncd /Users/admin/.agents/skills/sketchfab-rip && ls\n</parameter>\n"
                          "<parameter=timeout>\n120\n</parameter>\n</function>";
        ParsedToolCall tc;
        bool ok = parse_qwen_tool_call(blk, 3, tc, &schemas);
        JsonValue args = JsonParser::parse_strict(tc.arguments_json);
        check(ok && args["command"].is_str() && args["timeout"].type == JsonValue::Int && args["timeout"].i == 120,
              "Schema integer coercion on bash(timeout=120)");
    }
    {
        std::string blk = "<function=config_set>\n<parameter=enabled>\ntrue\n</parameter>\n"
                          "<parameter=options>\n{\"a\":1}\n</parameter>\n"
                          "<parameter=tags>\n[\"x\",\"y\"]\n</parameter>\n</function>";
        ParsedToolCall tc;
        bool ok = parse_qwen_tool_call(blk, 4, tc, &schemas);
        JsonValue args = JsonParser::parse_strict(tc.arguments_json);
        check(ok && args["enabled"].type == JsonValue::Bool && args["enabled"].b &&
              args["options"].is_obj() && args["tags"].is_arr() && args["tags"].arr.size() == 2,
              "Schema bool/object/array coercion on config_set");
    }

    // 4. JSON-fallback tool call where model emitted non-string object for string-typed content
    {
        std::string jblk = R"({"name": "write", "arguments": {"path": "/tmp/a.json", "content": {"hello": "world"}}})";
        ParsedToolCall tc;
        bool ok = parse_qwen_tool_call(jblk, 5, tc, &schemas);
        JsonValue args = JsonParser::parse_strict(tc.arguments_json);
        check(ok && args["content"].is_str() && args["content"].as_str() == "{\"hello\":\"world\"}",
              "JSON fallback coerces non-string content object to JSON string per schema");
    }
}

static void test_tokenizer_paths_and_parity() {
    const std::string home = getenv("HOME") ? getenv("HOME") : "/Users/admin";
    const std::vector<std::string> model_dirs = {
        home + "/.mlx-serve/models/yomie4343/Qwen3.8-Flash-Next-Uncensored-MLX-Serve-mixed-4-8bit",
        home + "/.mlx-serve/models/vanch007/Qwen4-35B-A3B-Uncensored-oQ6e-mtp",
    };

    const std::vector<std::string> samples = {
        "/Users/admin/.agents/skills/sketchfab-rip/SKILL.md",
        "/Users/admin/.agents/skills/sketchfab-rip/scripts/verify_glb.py",
        "cd /tmp/SketchFang && .venv/bin/python verify_glb.py out/Lordess_Lakshmi.glb 2>/dev/null",
        "magic, ver, length = struct.unpack('<4sII', d[:12])\n",
        "---\nname: sketchfab-rip\ndescription: Don't break paths! It's 12345.\n---\n",
        "<tool_call>\n<function=write>\n<parameter=path>\n/Users/admin/.agents/skills/sketchfab-rip/SKILL.md\n</parameter>\n</function>\n</tool_call>",
    };

    for (const auto& dir : model_dirs) {
        if (access(dir.c_str(), R_OK) != 0) continue;
        QwenTokenizer tok;
        if (!tok.load(dir)) continue;

        std::string label = dir.substr(dir.find_last_of('/') + 1);
        bool all_rt_ok = true;
        bool all_icu_ok = true;

        for (const auto& s : samples) {
            auto ids = tok.encode(s);
            std::string rt = tok.decode(ids);
            if (rt != s) {
                all_rt_ok = false;
                printf("  [DIFF %s] expected=%s got=%s\n", label.c_str(), json_escape(s).c_str(), json_escape(rt).c_str());
            }
            // Also verify encoding matches ICU regex chunking!
            auto ref_chunks = icu_qwen_pretokenize(s);
            // Re-encode each ICU chunk independently only when no special tokens present
            if (s.find("<tool_call>") == std::string::npos) {
                std::vector<int32_t> ref_ids;
                for (const auto& ch : ref_chunks) {
                    auto cids = tok.encode(ch);
                    ref_ids.insert(ref_ids.end(), cids.begin(), cids.end());
                }
                if (ids != ref_ids) {
                    all_icu_ok = false;
                    printf("  [TOKEN-ID DIFF %s] input=%s\n    got=%zu toks, icu=%zu toks (chunks=%s)\n",
                           label.c_str(), json_escape(s).c_str(), ids.size(), ref_ids.size(), join_chunks(ref_chunks).c_str());
                }
            }
        }
        check(all_rt_ok, ("Tokenizer exact roundtrip on " + label).c_str());
        check(all_icu_ok, ("Tokenizer exact ICU Qwen-regex token-ID parity on " + label).c_str());

        // Verify native merged path tokens are actually produced (not fractured into "/" + "Users"!)
        auto path_ids = tok.encode("/Users/admin/.agents/skills/sketchfab-rip/SKILL.md");
        bool has_merged_users = false, has_merged_admin = false, has_merged_md = false;
        for (int32_t id : path_ids) {
            std::string piece = tok.decode_token(id);
            if (piece == "/Users") has_merged_users = true;
            if (piece == "/admin") has_merged_admin = true;
            if (piece == ".md")    has_merged_md = true;
        }
        check(has_merged_users && has_merged_admin && has_merged_md,
              ("Native merged path tokens (/Users, /admin, .md) emitted on " + label).c_str());
    }

    // Also test Tekken v15 tokenizer (NemoChonk) if available locally
    const std::vector<std::string> tekken_dirs = {
        home + "/.mlx-serve/models/TokenAI-zer/NemoChonk-Nano-95B-A7B-Preview-4bit-MLX",
        home + "/.mlx-serve/models/dsif2012/NemoChonk-Nano-95B-A7B-Preview-MLX-MXFP4-BF16-MTP",
    };
    for (const auto& tdir : tekken_dirs) {
        if (access((tdir + "/tekken.json").c_str(), R_OK) != 0) continue;
        QwenTokenizer tok;
        bool loaded = tok.load(tdir);
        check(loaded && tok.is_tekken() && tok.bos_id == 1 && tok.eos_id == 2,
              "Tekken v15 tokenizer loads with BOS=1, EOS=2");
        if (!loaded) break;

        std::string v15_prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]What is 17 * 23?[/INST]";
        auto vids = tok.encode(v15_prompt);
        check(vids.size() > 6 && vids[0] == 1 && vids[1] == 36 && vids.back() == 4,
              "Tekken v15 encodes control tokens (<s>=1, [MODEL_SETTINGS]=36, [/INST]=4)");
        check(tok.decode(vids) == v15_prompt, "Tekken v15 exact prompt roundtrip");

        bool rt_ok = true;
        for (const auto& s : samples) {
            if (tok.decode(tok.encode(s)) != s) rt_ok = false;
        }
        check(rt_ok, "Tekken v15 exact roundtrip on code/paths/punctuation");
        break;
    }

    // Muse-Glimmer-1.5 ATEM tool-call parser & o200k-style tokenizer tests
    {
        ToolSchemaMap schemas;
        schemas["write_file"]["path"] = "string";
        schemas["write_file"]["content"] = "string";
        schemas["write_file"]["overwrite"] = "boolean";
        schemas["write_file"]["line_count"] = "integer";
        std::string atem_block =
            "\n<atem:invoke name=\"write_file\">\n"
            "<atem:parameter name=\"path\">/Users/admin/test.md</atem:parameter>\n"
            "<atem:parameter name=\"content\">---\ntitle: 123\n---\n</atem:parameter>\n"
            "<atem:parameter name=\"overwrite\">true</atem:parameter>\n"
            "<atem:parameter name=\"line_count\">42</atem:parameter>\n"
            "</atem:invoke>\n";
        ParsedToolCall tc;
        bool parsed = parse_atem_tool_call(atem_block, 0, tc, &schemas);
        JsonValue args;
        bool valid_json = false;
        if (parsed) {
            try { args = JsonParser::parse_strict(tc.arguments_json); valid_json = args.is_obj(); } catch (...) {}
        }
        check(parsed && valid_json && tc.name == "write_file" &&
              args["path"].as_str() == "/Users/admin/test.md" &&
              args["content"].as_str() == "---\ntitle: 123\n---\n" &&
              args["overwrite"].type == JsonValue::Bool && args["overwrite"].b == true &&
              args["line_count"].as_int() == 42,
              "Muse-Glimmer <atem:function_calls> XML parser + schema coercion");

        std::string mg_dir = home + "/.mlx-serve/models/merge-pt/Muse-Glimmer-1.5-30B-oQ8e";
        if (access((mg_dir + "/tokenizer.json").c_str(), R_OK) == 0) {
            QwenTokenizer tok;
            bool loaded = tok.load(mg_dir);
            check(loaded && tok.bos_id == 200000 && tok.eos_id == 200001 && tok.im_end_id == 200008,
                  "Muse-Glimmer tokenizer loads (BOS=200000, EOS=200001, EOT=200008)");
            std::string mg_prompt = "<|begin_of_text|><|start|>user<|message|>Compute 123456 + 789.<|eot|><|start|>assistant to=user<|message|>";
            auto ids = tok.encode(mg_prompt);
            check(ids.size() > 6 && ids[0] == 200000 && ids[1] == 200022 && tok.decode(ids) == mg_prompt,
                  "Muse-Glimmer tokenizer exact control tokens & roundtrip");
            bool rt_ok = true;
            for (const auto& s : samples) {
                if (tok.decode(tok.encode(s)) != s) rt_ok = false;
            }
            check(rt_ok, "Muse-Glimmer tokenizer exact roundtrip on code/paths/punctuation");
        }
    }
}

int main() {
    @autoreleasepool {
        test_strict_json_parser();
        test_tool_call_parser();
        test_tokenizer_paths_and_parity();
    }
    printf("\n=== TOOL & TOKENIZER TEST SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
