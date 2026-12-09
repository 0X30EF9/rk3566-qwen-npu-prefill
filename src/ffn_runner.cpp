#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

struct Backend {
    Backend() { llama_backend_init(); ggml_backend_load_all(); }
    ~Backend() { llama_backend_free(); }
};

int arg(const char * input, int high, const char * label, int low = 1) {
    size_t used = 0;
    const std::string s(input);
    const int n = std::stoi(s, &used, 10);
    if (used != s.size() || n < low || n > high) {
        throw std::runtime_error(std::string(label) + " is outside allowed range");
    }
    return n;
}

int env_number(const char * name, int fallback, int low, int high) {
    const char * value = std::getenv(name);
    if (!value) {
        return fallback;
    }
    size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(value, &used, 10);
    } catch (...) {
        throw std::runtime_error(std::string(name) + " must be an integer");
    }
    if (value[used] != '\0' || n < low || n > high) {
        throw std::runtime_error(std::string(name) + " is outside allowed range");
    }
    return n;
}

bool env_flag(const char * name) {
    const char * value = std::getenv(name);
    if (!value || std::string(value) == "0") {
        return false;
    }
    if (std::string(value) != "1") {
        throw std::runtime_error(std::string(name) + " must be 0 or 1");
    }
    return true;
}

std::vector<std::string> ffn_ops() {
    const std::array<std::string, 3> names{"gate", "up", "down"};
    const char * value = std::getenv("TSPI_FFN_OPS");
    if (!value) {
        return std::vector<std::string>(names.begin(), names.end());
    }
    std::vector<std::string> ops;
    const std::string list(value);
    size_t begin = 0;
    for (;;) {
        const size_t end = list.find(',', begin);
        const std::string op = list.substr(begin, end == std::string::npos ? end : end - begin);
        if (std::find(names.begin(), names.end(), op) == names.end() ||
            std::find(ops.begin(), ops.end(), op) != ops.end()) {
            throw std::runtime_error("TSPI_FFN_OPS must be a comma-separated subset of gate,up,down");
        }
        ops.push_back(op);
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    return ops;
}

std::string join_ops(const std::vector<std::string> & ops) {
    std::string joined;
    for (const auto & op : ops) {
        if (!joined.empty()) {
            joined += ',';
        }
        joined += op;
    }
    return joined;
}

std::string read_prompt(const char * filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("could not open prompt file");
    }
    const auto size = file.tellg();
    if (size <= 0 || size > 1024 * 1024) {
        throw std::runtime_error("prompt file must contain 1 to 1048576 bytes");
    }
    std::string content(static_cast<size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(&content[0], static_cast<std::streamsize>(size))) {
        throw std::runtime_error("could not read prompt file");
    }
    if (content.find('\0') != std::string::npos) {
        throw std::runtime_error("prompt contains a NUL byte");
    }
    if (content.compare(0, 3, "\xEF\xBB\xBF") == 0) {
        content.erase(0, 3);
    }
    return content;
}

std::string format_prompt(const llama_model * model, const std::string & user) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl || !*tmpl) {
        throw std::runtime_error("GGUF does not provide a chat template");
    }
    const llama_chat_message message{"user", user.c_str()};
    std::vector<char> buffer(user.size() * 2 + 256);
    int n = llama_chat_apply_template(tmpl, &message, 1, true, buffer.data(),
                                      static_cast<int32_t>(buffer.size()));
    if (n > static_cast<int32_t>(buffer.size())) {
        buffer.resize(n);
        n = llama_chat_apply_template(tmpl, &message, 1, true, buffer.data(),
                                      static_cast<int32_t>(buffer.size()));
    }
    if (n <= 0 || n > static_cast<int32_t>(buffer.size())) {
        throw std::runtime_error("could not apply the GGUF chat template");
    }
    return std::string(buffer.data(), static_cast<size_t>(n));
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & prompt) {
    const auto bytes = static_cast<int32_t>(prompt.size());
    const auto needed = llama_tokenize(vocab, prompt.data(), bytes, nullptr, 0, true, true);
    if (needed >= 0 || needed == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("could not measure prompt token count");
    }
    std::vector<llama_token> tokens(-needed);
    const auto n = llama_tokenize(vocab, prompt.data(), bytes, tokens.data(),
                                  static_cast<int32_t>(tokens.size()), true, true);
    if (n <= 0) {
        throw std::runtime_error("could not tokenize prompt");
    }
    tokens.resize(n);
    return tokens;
}

double seconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

void eval(llama_context * ctx, llama_token * tokens, int n) {
    const int status = llama_decode(ctx, llama_batch_get_one(tokens, n));
    if (status != 0) {
        throw std::runtime_error("llama_decode status " + std::to_string(status));
    }
    llama_synchronize(ctx);
}

void prefill(llama_context * ctx, std::vector<llama_token> & tokens) {
    const size_t batch = llama_n_batch(ctx);
    if (!batch) {
        throw std::runtime_error("llama context has no batch capacity");
    }
    for (size_t offset = 0; offset < tokens.size(); offset += batch) {
        const auto count = std::min(batch, tokens.size() - offset);
        eval(ctx, tokens.data() + offset, static_cast<int>(count));
    }
}

void append_piece(std::string & text, const llama_vocab * vocab, llama_token id) {
    char small[128];
    int n = llama_token_to_piece(vocab, id, small, sizeof small, 0, false);
    if (n >= 0) {
        text.append(small, static_cast<size_t>(n));
        return;
    }
    if (n == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("could not size token piece");
    }
    std::vector<char> piece(-n);
    n = llama_token_to_piece(vocab, id, piece.data(), static_cast<int32_t>(piece.size()), 0, false);
    if (n < 0 || static_cast<size_t>(n) > piece.size()) {
        throw std::runtime_error("could not decode token piece");
    }
    text.append(piece.data(), static_cast<size_t>(n));
}

void dump_json_string(const std::string & value) {
    constexpr char hex[] = "0123456789abcdef";
    std::cout << '"';
    for (size_t i = 0; i < value.size();) {
        const auto c = static_cast<unsigned char>(value[i]);
        if (c == '"' || c == '\\') {
            std::cout << '\\' << static_cast<char>(c);
            ++i;
        } else if (c < 0x20) {
            std::cout << "\\u00" << hex[c >> 4] << hex[c & 15];
            ++i;
        } else if (c < 0x80) {
            std::cout << static_cast<char>(c);
            ++i;
        } else {
            const size_t bytes = c >= 0xc2 && c <= 0xdf ? 2 :
                                 c >= 0xe0 && c <= 0xef ? 3 :
                                 c >= 0xf0 && c <= 0xf4 ? 4 : 0;
            bool valid = bytes && bytes <= value.size() - i;
            for (size_t j = 1; valid && j < bytes; ++j) {
                const auto d = static_cast<unsigned char>(value[i + j]);
                valid = d >= 0x80 && d <= 0xbf;
                if (j == 1) {
                    valid = valid && (c != 0xe0 || d >= 0xa0) &&
                            (c != 0xed || d <= 0x9f) && (c != 0xf0 || d >= 0x90) &&
                            (c != 0xf4 || d <= 0x8f);
                }
            }
            if (valid) {
                std::cout.write(value.data() + i, static_cast<std::streamsize>(bytes));
                i += bytes;
            } else {
                std::cout << "\\ufffd";
                ++i;
            }
        }
    }
    std::cout << '"';
}

double speed(size_t tokens, double elapsed) {
    return elapsed > 0 ? static_cast<double>(tokens) / elapsed : 0.0;
}

using TopLogits = std::array<std::pair<float,llama_token>,5>;
TopLogits top_logits(llama_context * ctx, const llama_vocab * vocab) {
    TopLogits top;
    top.fill({-std::numeric_limits<float>::infinity(), LLAMA_TOKEN_NULL});
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) throw std::runtime_error("first-token logits unavailable");
    const int n=llama_vocab_n_tokens(vocab);
    for (int i=0;i<n;++i) {
        if(!std::isfinite(logits[i]) || logits[i]<=top.back().first) continue;
        for(size_t rank=0;rank<top.size();++rank) if(logits[i]>top[rank].first) {
            for(size_t q=top.size()-1;q>rank;--q) top[q]=top[q-1];
            top[rank]={logits[i],i}; break;
        }
    }
    return top;
}
void emit_top_logits(const TopLogits& top) {
    std::cout << ",\"first_token_top5\":[";
    bool comma=false;
    for(const auto& [logit,id]:top) if(id!=LLAMA_TOKEN_NULL) {
        if(comma) std::cout << ',';
        std::cout << '[' << id << ',' << logit << ']';
        comma=true;
    }
    std::cout << ']';
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 6) {
        std::cerr << "usage: ffn_runner MODEL PROMPTFILE [REPEATS=3] [GENERATED=24] [THREADS=4]\nUse REPEATS=0 for a single inference without benchmark warmup.\n";
        return 2;
    }
    try {
        const int repeats = argc >= 4 ? arg(argv[3], 100, "repeats", 0) : 3;
        const int generated = argc >= 5 ? arg(argv[4], 8192, "generated") : 24;
        const int threads = argc >= 6 ? arg(argv[5], 64, "threads") : 4;
        const int layers = env_number("TSPI_FFN_LAYERS", 1, 0, 256);
        const int microbatch = env_number("TSPI_FFN_MICROBATCH", 128, 32, 128);
        const bool prefill_only = env_flag("TSPI_FFN_PREFILL_ONLY");
        const auto ops = ffn_ops();
        const auto ops_text = join_ops(ops);
        const auto user = read_prompt(argv[2]);

        const auto load_begin = Clock::now();
        Backend backend;
        auto model_config = llama_model_default_params();
        model_config.n_gpu_layers = 0;
        // Only the selected FFN weights retain the ordinary GGUF row layout.
        // Use the same overrides in both CPU and hybrid processes.
        std::vector<std::string> patterns;
        for (int layer = 0; layer < layers; ++layer) {
            for (const auto & op : ops) {
                patterns.push_back("^blk\\." + std::to_string(layer) + "\\.ffn_" + op + "\\.weight$");
            }
        }
        std::vector<llama_model_tensor_buft_override> buft_overrides;
        if (!patterns.empty()) {
            auto * cpu = ggml_backend_cpu_buffer_type();
            for (const auto & pattern : patterns) {
                buft_overrides.push_back({pattern.c_str(), cpu});
            }
            buft_overrides.push_back({nullptr, nullptr});
            model_config.tensor_buft_overrides = buft_overrides.data();
        }
        Model model(llama_model_load_from_file(argv[1], model_config), llama_model_free);
        if (!model || llama_model_has_encoder(model.get()) || !llama_model_has_decoder(model.get())) {
            throw std::runtime_error("could not load a decoder-only model");
        }

        const auto model_ready = Clock::now();
        if (layers > llama_model_n_layer(model.get())) {
            throw std::runtime_error("TSPI_FFN_LAYERS exceeds the model layer count");
        }
        const auto * vocab = llama_model_get_vocab(model.get());
        const char * raw = std::getenv("TSPI_RAW_CHATML");
        auto tokens = tokenize(vocab, raw && std::string(raw) == "1" ? user : format_prompt(model.get(), user));
        const auto needed = tokens.size() + static_cast<size_t>(prefill_only ? 1 : generated);
        const auto model_context = llama_model_n_ctx_train(model.get());
        if (model_context < 1 || needed > static_cast<size_t>(model_context)) {
            throw std::runtime_error("prompt plus generation exceeds the model context length");
        }

        auto params = llama_context_default_params();
        params.n_ctx = static_cast<uint32_t>(needed);
        params.n_batch = static_cast<uint32_t>(std::min<size_t>(tokens.size(), 512));
        params.n_ubatch = std::min<uint32_t>(params.n_batch, static_cast<uint32_t>(microbatch));
        params.n_threads = threads;
        params.n_threads_batch = threads;
        params.op_offload = false;
        params.offload_kqv = false;
        params.no_perf = true;
        const auto context_begin = Clock::now();
        Context ctx(llama_init_from_model(model.get(), params), llama_free);
        const auto context_ready = Clock::now();
        if (!ctx) {
            throw std::runtime_error("could not create llama context");
        }
        auto memory = llama_get_memory(ctx.get());
        if (!memory) {
            throw std::runtime_error("context does not expose token memory");
        }
        Sampler sampler(llama_sampler_init_greedy(), llama_sampler_free);
        if (!sampler) {
            throw std::runtime_error("could not create greedy sampler");
        }

        std::cout.imbue(std::locale::classic());
        std::cout << std::fixed << std::setprecision(6);

        const bool single_pass = repeats == 0;
        if (!single_pass) {
            // Run the real prompt before any evaluation has initialized the projection cache.
            const auto cold_begin = Clock::now();
            prefill(ctx.get(), tokens);
            const auto cold_logits = Clock::now();
            llama_token warm = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (warm == LLAMA_TOKEN_NULL) {
                throw std::runtime_error("warmup produced no token");
            }
            const auto cold_first = Clock::now();
            const auto cold_top = top_logits(ctx.get(), vocab);
            double warm_decode_s = 0.0;
            if (!prefill_only && !llama_vocab_is_eog(vocab, warm)) {
                const auto start = Clock::now();
                eval(ctx.get(), &warm, 1);
                warm_decode_s = seconds(start, Clock::now());
            }
            const auto cold_prefill = seconds(cold_begin, cold_logits);
            std::cout << "{\"phase\":\"warmup\",\"run\":0"
                      << ",\"prompt_tokens\":" << tokens.size()
                      << ",\"ffn_layers\":" << layers
                      << ",\"ffn_ops\":";
            dump_json_string(ops_text);
            std::cout << ",\"threads\":" << threads
                      << ",\"batch\":" << llama_n_batch(ctx.get())
                      << ",\"ubatch\":" << llama_n_ubatch(ctx.get())
                      << ",\"prefill_only\":" << (prefill_only ? "true" : "false")
                      << ",\"model_load_seconds\":" << seconds(load_begin, model_ready)
                      << ",\"context_create_seconds\":" << seconds(context_begin, context_ready)
                      << ",\"prefill_seconds\":" << cold_prefill
                      << ",\"prefill_tps\":" << speed(tokens.size(), cold_prefill)
                      << ",\"first_token_seconds\":" << seconds(cold_begin, cold_first)
                      << ",\"post_context_first_token_seconds\":" << seconds(context_ready, cold_first)
                      << ",\"wall_first_token_seconds\":" << seconds(load_begin, cold_first)
                      << ",\"first_token_id\":" << warm
                      << ",\"warmup_decode_seconds\":" << warm_decode_s;
            emit_top_logits(cold_top);
            std::cout << "}\n" << std::flush;
        }

        for (int run = 1; run <= std::max(1, repeats); ++run) {
            if (!single_pass) {
                llama_memory_clear(memory, true);
                llama_sampler_reset(sampler.get());
            }

            const auto start = Clock::now();
            prefill(ctx.get(), tokens);
            const auto prefill_end = Clock::now();
            llama_token next = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (next == LLAMA_TOKEN_NULL) {
                throw std::runtime_error("greedy sampler produced no token");
            }
            const auto first = Clock::now();
            const auto warm_top = top_logits(ctx.get(), vocab);

            const llama_token first_token = next;
            std::vector<llama_token> ids;
            if (!prefill_only) {
                ids.reserve(generated);
            }
            size_t decode_steps = 0;
            double decode_s = 0;
            llama_token stop_token = LLAMA_TOKEN_NULL;
            for (int i = 0; !prefill_only && i < generated; ++i) {
                if (llama_vocab_is_eog(vocab, next)) {
                    stop_token = next;
                    break;
                }
                ids.push_back(next);
                if (i + 1 != generated) {
                    const auto begin = Clock::now();
                    eval(ctx.get(), &next, 1);
                    next = llama_sampler_sample(sampler.get(), ctx.get(), -1);
                    decode_s += seconds(begin, Clock::now());
                    ++decode_steps;
                    if (next == LLAMA_TOKEN_NULL) {
                        throw std::runtime_error("greedy sampler produced no token");
                    }
                }
            }

            const auto prefill_s = seconds(start, prefill_end);
            std::string output;
            for (auto id : ids) {
                append_piece(output, vocab, id);
            }
            std::cout << "{\"phase\":\"" << (single_pass ? "cold" : "measured")
                      << "\",\"run\":" << run
                      << ",\"ffn_layers\":" << layers
                      << ",\"ffn_ops\":";
            dump_json_string(ops_text);
            std::cout << ",\"prefill_only\":" << (prefill_only ? "true" : "false")
                      << ",\"first_token_id\":" << first_token
                      << ",\"prompt_tokens\":" << tokens.size()
                      << ",\"generated_tokens\":" << ids.size()
                      << ",\"max_generated_tokens\":" << (prefill_only ? 0 : generated)
                      << ",\"threads\":" << threads
                      << ",\"batch\":" << llama_n_batch(ctx.get())
                      << ",\"ubatch\":" << llama_n_ubatch(ctx.get())
                      << ",\"prefill_seconds\":" << prefill_s
                      << ",\"prefill_tps\":" << speed(tokens.size(), prefill_s)
                      << ",\"first_token_seconds\":" << seconds(start, first)
                      << ",\"decode_steps\":" << decode_steps
                      << ",\"decode_seconds\":" << decode_s
                      << ",\"decode_tps\":" << speed(decode_steps, decode_s)
                      << ",\"stop_token\":";
            if (stop_token == LLAMA_TOKEN_NULL) {
                std::cout << "null";
            } else {
                std::cout << stop_token;
            }
            if (single_pass) {
                std::cout << ",\"wall_first_token_seconds\":" << seconds(load_begin, first);
            }
            std::cout << ",\"token_ids\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << ids[i];
            }
            std::cout << ']';
            emit_top_logits(warm_top);
            std::cout << ",\"text\":";
            dump_json_string(output);
            std::cout << "}\n" << std::flush;
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "ffn_runner: " << error.what() << '\n';
        return 1;
    }
}
