// The CLI (ADR-016: thin app over the core library; ADR-025: output safety).
// Conventions: generated text -> stdout; all commentary/stats -> stderr; one
// flag style; exit codes follow the error taxonomy (ADR-023).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "engine/bench.h"
#include "engine/chat.h"
#include "engine/generate.h"
#include "engine/model.h"
#include "engine/ops.h"
#include "engine/platform.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "engine/sanitize.h"
#include "engine/speculative.h"
#include "engine/tokenizer.h"

using namespace engine;

namespace {

int exit_code_for(ErrorKind k) {
    switch (k) {
        case ErrorKind::Usage:    return 2;
        case ErrorKind::File:     return 3;
        case ErrorKind::Format:   return 4;
        case ErrorKind::Resource: return 5;
        case ErrorKind::Internal: return 70;
    }
    return 1;
}

// Double-click launches (Explorer) get a console that dies with the process,
// so anything we printed vanishes instantly. Detect that case and hold the
// window open; launches from an existing terminal are unaffected.
void hold_window_if_double_clicked() {
    if (!console_is_own_window()) return;
    std::fprintf(stderr,
                 "\nThis is a command-line tool. Open PowerShell in this folder"
                 " and run, e.g.:\n"
                 "  .\\llm.exe --model .\\model.gguf --chat --prompt \"Hello\""
                 " --n 64\n\nPress Enter to close this window...");
    (void)std::getchar();
}

int fail(const Error& e) {
    // error: prefix carries the meaning in text (not color alone; ADR-025).
    std::fprintf(stderr, "error: [%s] %s\n", to_string(e.kind), e.message.c_str());
    hold_window_if_double_clicked();
    return exit_code_for(e.kind);
}

uint64_t file_size(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return 0;
    std::streamsize s = f.tellg();
    return s < 0 ? 0 : static_cast<uint64_t>(s);
}

std::string default_tokenizer_path(const std::string& model_path) {
    size_t slash = model_path.find_last_of("/\\");
    std::string dir = (slash == std::string::npos) ? "." : model_path.substr(0, slash);
    return dir + "/tokenizer.bin";
}

void print_usage() {
    std::printf(
        "llm - CPU LLM inference engine\n\n"
        "Usage: llm --model PATH [options]\n\n"
        "Options:\n"
        "  --model PATH       Model file (.lem or .gguf). Required.\n"
        "  --tokenizer PATH   Tokenizer (.bin). Default: <model dir>/tokenizer.bin\n"
        "  --prompt STR       Prompt text. Default: \"Hello\"\n"
        "  --n N              Max new tokens. Default: 128\n"
        "  --ctx N            Context length. Default: min(model, 512)\n"
        "  --threads N        Worker threads. Default: hardware concurrency\n"
        "  --temp F           Temperature (0 = greedy). Default: 0\n"
        "  --top-k N          Top-k (0 = off). Default: 0\n"
        "  --top-p F          Top-p nucleus (1 = off). Default: 1\n"
        "  --min-p F          Min-p (0 = off). Default: 0\n"
        "  --seed N           RNG seed. Default: 0\n"
        "  --chat             Wrap the prompt in the instruct chat template so the\n"
        "                     model answers and stops (Llama-3 format).\n"
        "  --system STR       System prompt (implies chat structure).\n"
        "  --spec PATH        Draft model for SuperSpec speculative decoding\n"
        "                     (repeatable; enables multi-drafter). Greedy verify.\n"
        "  --kv-budget N      Initial-Key Cache: cap live KV slots at N (0=off,\n"
        "                     full attention). Bounded memory for long context.\n"
        "  --kv-initial N     Protected initial (sink) tokens. Default: 4\n"
        "  --kv-recent N      Protected recent tokens. Default: 64\n"
        "  --kv-window N      Score Sum window. Default: 3\n"
        "  --perplexity PATH  Score a UTF-8 text file instead of generating:\n"
        "                     chunked next-token perplexity over --ctx windows.\n"
        "  --no-color         Disable color in status messages.\n"
        "  --help             Show this help.\n");
}

struct Args {
    std::string model, tokenizer, prompt = "Hello";
    uint32_t n = 128, ctx = 0, threads = 0, seed = 0, top_k = 0;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    std::vector<std::string> spec_drafts;
    uint32_t kv_budget = 0;   // 0 = full attention; >0 enables Initial-Key Cache
    uint32_t kv_initial = 4, kv_recent = 64, kv_window = 3;
    std::string system;       // optional chat system prompt
    std::string perplexity;   // text file to score instead of generating
    bool chat = false;        // wrap prompt in the instruct chat template
    bool no_color = false, help = false;
};

// Tiny arg parser. Returns a Usage error message on malformed flags.
Result<Args> parse_args(int argc, char** argv) {
    Args a;
    auto need = [&](int& i) -> const char* {
        if (i + 1 >= argc) return nullptr;
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string f = argv[i];
        const char* v = nullptr;
        if (f == "--help" || f == "-h") { a.help = true; }
        else if (f == "--no-color") { a.no_color = true; }
        else if (f == "--chat") { a.chat = true; }
        else if (f == "--system") { if (!(v = need(i))) return usage_error("--system needs a value"); a.system = v; }
        else if (f == "--model") { if (!(v = need(i))) return usage_error("--model needs a value"); a.model = v; }
        else if (f == "--tokenizer") { if (!(v = need(i))) return usage_error("--tokenizer needs a value"); a.tokenizer = v; }
        else if (f == "--prompt") { if (!(v = need(i))) return usage_error("--prompt needs a value"); a.prompt = v; }
        else if (f == "--spec") { if (!(v = need(i))) return usage_error("--spec needs a value"); a.spec_drafts.push_back(v); }
        else if (f == "--perplexity") { if (!(v = need(i))) return usage_error("--perplexity needs a value"); a.perplexity = v; }
        else if (f == "--kv-budget") { if (!(v = need(i))) return usage_error("--kv-budget needs a value"); a.kv_budget = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--kv-initial") { if (!(v = need(i))) return usage_error("--kv-initial needs a value"); a.kv_initial = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--kv-recent") { if (!(v = need(i))) return usage_error("--kv-recent needs a value"); a.kv_recent = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--kv-window") { if (!(v = need(i))) return usage_error("--kv-window needs a value"); a.kv_window = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--n") { if (!(v = need(i))) return usage_error("--n needs a value"); a.n = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--ctx") { if (!(v = need(i))) return usage_error("--ctx needs a value"); a.ctx = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--threads") { if (!(v = need(i))) return usage_error("--threads needs a value"); a.threads = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--seed") { if (!(v = need(i))) return usage_error("--seed needs a value"); a.seed = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--top-k") { if (!(v = need(i))) return usage_error("--top-k needs a value"); a.top_k = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); }
        else if (f == "--temp") { if (!(v = need(i))) return usage_error("--temp needs a value"); a.temp = std::strtof(v, nullptr); }
        else if (f == "--top-p") { if (!(v = need(i))) return usage_error("--top-p needs a value"); a.top_p = std::strtof(v, nullptr); }
        else if (f == "--min-p") { if (!(v = need(i))) return usage_error("--min-p needs a value"); a.min_p = std::strtof(v, nullptr); }
        else return usage_error("unknown flag: " + f);
    }
    return Result<Args>(std::move(a));
}

// Streaming callback: decode one token, sanitize, write to stdout, flush.
struct Streamer {
    const Tokenizer* tok;
    void operator()(int32_t id) const {
        auto d = tok->decode({id});
        if (!d) return;  // out-of-range guarded in tokenizer
        std::string s = sanitize_for_terminal(d.value());
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
    }
};

}  // namespace

int main(int argc, char** argv) {
    enable_utf8_console();

    auto ar = parse_args(argc, argv);
    if (!ar) return fail(ar.error());
    Args args = std::move(ar.value());

    if (args.help || args.model.empty()) {
        print_usage();
        hold_window_if_double_clicked();
        return args.help ? 0 : 2;
    }

    // Load model (format sniffed by magic).
    auto mr = load_model(args.model);
    if (!mr) return fail(mr.error());
    Model model = std::move(mr.value());

    // Tokenizer: prefer the GGUF-embedded vocab; otherwise load a .bin.
    bool embedded = model.embedded_tokenizer() != nullptr;
    auto tok_result = embedded
                          ? Tokenizer::from_gguf(model)
                          : Tokenizer::load(args.tokenizer.empty()
                                                ? default_tokenizer_path(args.model)
                                                : args.tokenizer);
    if (!tok_result) return fail(tok_result.error());
    Tokenizer tok = std::move(tok_result.value());
    if (embedded) {
        std::fprintf(stderr, "tokenizer: embedded GGUF (%s) vocab=%u\n",
                     model.embedded_tokenizer()->model_type.c_str(),
                     tok.vocab_size());
        if (tok.vocab_size() < model.hp.vocab_size)
            return fail(format_error("embedded tokenizer vocab smaller than model"));
    } else if (tok.vocab_size() != model.hp.vocab_size) {
        return fail(format_error("tokenizer vocab (" +
                                 std::to_string(tok.vocab_size()) +
                                 ") != model vocab (" +
                                 std::to_string(model.hp.vocab_size) + ")"));
    }

    // Context and threads.
    uint32_t ctx = args.ctx ? args.ctx : std::min<uint32_t>(model.hp.max_seq, 512);
    if (ctx > model.hp.max_seq) ctx = model.hp.max_seq;
    uint32_t threads = args.threads ? args.threads : std::thread::hardware_concurrency();
    if (threads == 0) threads = 1;

    // Memory preflight (ADR-023): refuse before grinding into swap.
    const uint64_t weights_bytes = file_size(args.model);
    const uint64_t avail = available_memory_bytes();
    if (avail > 0) {
        auto s = preflight_memory(model.hp, ctx, weights_bytes,
                                  static_cast<uint64_t>(avail * 0.9));
        if (!s) return fail(s.error());
    }

    // ---- Perplexity mode: score a text file instead of generating ----
    if (!args.perplexity.empty()) {
        std::ifstream pf(args.perplexity, std::ios::binary);
        if (!pf) return fail(file_error("cannot open " + args.perplexity));
        std::string text((std::istreambuf_iterator<char>(pf)),
                         std::istreambuf_iterator<char>());
        std::vector<int32_t> toks = tok.encode(text, /*add_bos=*/true);
        std::fprintf(stderr, "perplexity: %zu tokens, windows of %u\n",
                     toks.size(), ctx);
        Timer clock;
        auto pr = perplexity(model, toks, ctx, threads,
                             [&](uint64_t done, uint64_t total) {
                                 std::fprintf(stderr,
                                              "perplexity: %llu/%llu scored\r",
                                              static_cast<unsigned long long>(done),
                                              static_cast<unsigned long long>(total));
                             });
        if (!pr) return fail(pr.error());
        const PplResult& r = pr.value();
        const double secs = clock.seconds();
        std::fputc('\n', stderr);
        std::fprintf(stderr, "perplexity: %llu tokens in %.1fs (%.1f tok/s)\n",
                     static_cast<unsigned long long>(r.n_predicted), secs,
                     secs > 0 ? static_cast<double>(r.n_predicted) / secs : 0.0);
        std::printf("ppl = %.4f (nll = %.4f nats/token over %llu tokens)\n",
                    r.ppl(), r.n_predicted ? r.nll_sum / r.n_predicted : 0.0,
                    static_cast<unsigned long long>(r.n_predicted));
        hold_window_if_double_clicked();
        return 0;
    }

    // Encode the prompt. In chat mode, wrap it in the Llama-3 template and stop
    // on <|eot_id|> so the assistant answers and halts (not "continuation bias").
    std::vector<int32_t> prompt;
    std::vector<int32_t> stop_ids;
    const bool want_chat = args.chat || !args.system.empty();
    if (want_chat) {
        prompt = llama3_chat_prompt(tok, args.system, args.prompt);
        if (prompt.empty()) {
            std::fprintf(stderr,
                         "warning: model lacks Llama-3 chat tokens; using raw prompt\n");
            prompt = tok.encode(args.prompt, /*add_bos=*/true);
        } else {
            int32_t eot = llama3_eot_id(tok);
            if (eot >= 0) stop_ids.push_back(eot);
            std::fprintf(stderr, "chat: Llama-3 template, %zu prompt tokens\n",
                         prompt.size());
        }
    } else {
        prompt = tok.encode(args.prompt, /*add_bos=*/true);
    }
    if (prompt.empty()) return fail(usage_error("prompt encoded to zero tokens"));
    // With the Initial-Key Cache the prompt is evicted online during prefill,
    // so it may exceed the context; otherwise it must fit.
    const bool kv_long_ctx = args.kv_budget > 0 && args.spec_drafts.empty();
    if (!kv_long_ctx && prompt.size() > ctx)
        return fail(resource_error("prompt (" + std::to_string(prompt.size()) +
                                   " tokens) exceeds context " + std::to_string(ctx)));

    std::fprintf(stderr, "model=%s ctx=%u threads=%u simd=%s vocab=%u layers=%u\n",
                 args.model.c_str(), ctx, threads, backend_name(),
                 model.hp.vocab_size, model.hp.n_layers);

    Streamer stream{&tok};
    Timer clock;
    GenResult result;

    if (!args.spec_drafts.empty()) {
        // ---- SuperSpec multi-drafter speculative decoding (greedy verify) ----
        if (args.temp > 0.0f)
            std::fprintf(stderr,
                         "note: --spec uses greedy verification; --temp ignored\n");
        std::vector<Model> drafts;
        for (const std::string& p : args.spec_drafts) {
            auto dm = load_model(p);
            if (!dm) return fail(dm.error());
            drafts.push_back(std::move(dm.value()));
        }
        std::vector<const Model*> draft_ptrs;
        for (Model& d : drafts) draft_ptrs.push_back(&d);

        auto ss = SuperSpec::create(model, draft_ptrs, ctx);
        if (!ss) return fail(ss.error());
        auto gr = ss.value().generate(prompt, args.n, stream, stop_ids);
        if (!gr) return fail(gr.error());
        result = std::move(gr.value());
        const SpecMetrics& m = ss.value().metrics();
        std::fputc('\n', stdout);
        std::fprintf(stderr,
                     "spec: drafters=%zu rounds=%llu acceptance=%.1f%% "
                     "proposed=%llu accepted=%llu\n",
                     m.drafters.size(),
                     static_cast<unsigned long long>(m.rounds),
                     m.acceptance_rate() * 100.0,
                     static_cast<unsigned long long>(m.proposed),
                     static_cast<unsigned long long>(m.accepted));
    } else {
        // ---- Plain autoregressive generation ----
        KVSelectConfig sel;
        if (args.kv_budget > 0) {
            sel.enabled = true;
            sel.budget = args.kv_budget;
            sel.initial = args.kv_initial;
            sel.recent = args.kv_recent;
            sel.score_window = args.kv_window;
        }
        auto rt = Runtime::create(model, ctx, threads, sel);
        if (!rt) return fail(rt.error());
        if (args.kv_budget > 0)
            std::fprintf(stderr, "kv: Initial-Key Cache %s (budget=%u initial=%u recent=%u window=%u)\n",
                         rt.value().kv_select_active() ? "active" : "fallback(full)",
                         sel.budget, sel.initial, sel.recent, sel.score_window);
        SamplerConfig sc;
        sc.greedy = (args.temp <= 0.0f);
        sc.temperature = args.temp;
        sc.top_k = static_cast<int>(args.top_k);
        sc.top_p = args.top_p;
        sc.min_p = args.min_p;
        sc.seed = args.seed;
        Sampler sampler(sc);
        auto gr = generate(rt.value(), sampler, prompt, args.n, stream, stop_ids);
        if (!gr) return fail(gr.error());
        result = std::move(gr.value());
        std::fputc('\n', stdout);
    }

    const double secs = clock.seconds();
    const size_t gen = result.tokens.size();
    std::fprintf(stderr, "stop=%s generated=%zu tokens in %.3fs (%.1f tok/s)\n",
                 to_string(result.reason), gen, secs,
                 secs > 0 ? static_cast<double>(gen) / secs : 0.0);
    hold_window_if_double_clicked();
    return 0;
}
