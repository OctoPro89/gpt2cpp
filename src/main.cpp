// gpt2 - a from-scratch GPT-2 engine in C++17 (no ML libraries).
//
//   gpt2 info      --model m.bin
//   gpt2 generate  --model m.bin --tokenizer t.bin --prompt "..."  [sampling options]
//   gpt2 chat      --model m.bin --tokenizer t.bin                 [sampling options]
//   gpt2 tokenize  --tokenizer t.bin --input text.txt --output data.bin
//   gpt2 train     --data data.bin (--init m.bin | --scratch) [options]
//   gpt2 logits    --model m.bin --tokens 1,2,3
//   gpt2 bench     [--small]
//
// Common options: --threads N   (default: all hardware threads)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "data.hpp"
#include "gpt2.hpp"
#include "sampler.hpp"
#include "threadpool.hpp"
#include "tokenizer.hpp"

using namespace gpt;
using Clock = std::chrono::steady_clock;

namespace {
    double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

    struct Args {
        std::string cmd;
        std::unordered_map<std::string, std::string> kv;

        static Args parse(int argc, char** argv) {
            Args a;
            if (argc >= 2) a.cmd = argv[1];
            for (int i = 2; i < argc; ++i) {
                std::string k = argv[i];
                if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + k);
                k = k.substr(2);
                if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
                    a.kv[k] = argv[++i];
                else
                    a.kv[k] = "1";  // bare flag
            }
            return a;
        }
        bool has(const std::string& k) const { return kv.count(k) > 0; }
        std::string str(const std::string& k, const std::string& def) const {
            auto it = kv.find(k);
            return it == kv.end() ? def : it->second;
        }
        std::string req(const std::string& k) const {
            auto it = kv.find(k);
            if (it == kv.end()) throw std::runtime_error("missing required option --" + k);
            return it->second;
        }
        int integer(const std::string& k, int def) const { return has(k) ? std::stoi(kv.at(k)) : def; }
        float real(const std::string& k, float def) const { return has(k) ? std::stof(kv.at(k)) : def; }
        uint64_t u64(const std::string& k, uint64_t def) const { return has(k) ? std::stoull(kv.at(k)) : def; }
    };

    void setup_threads(const Args& a) {
        ThreadPool::set_global_threads(size_t(a.integer("threads", 0)));
        std::fprintf(stderr, "[threads: %zu]\n", ThreadPool::global().size());
    }

    SamplerConfig sampler_config(const Args& a) {
        SamplerConfig c;
        c.temperature = a.real("temp", c.temperature);
        c.top_k = a.integer("top-k", c.top_k);
        c.top_p = a.real("top-p", c.top_p);
        c.repetition_penalty = a.real("repeat-penalty", c.repetition_penalty);
        return c;
    }

    uint64_t seed_from(const Args& a) {
        return a.has("seed") ? a.u64("seed", 0) : uint64_t(Clock::now().time_since_epoch().count());
    }

    std::string read_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open file: " + path);
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }

    // info

    int cmd_info(const Args& a) {
        GPT2 m = GPT2::load(a.req("model"));
        const Config& c = m.config();
        std::printf("max_seq_len        %d\nvocab_size         %d\npadded_vocab_size  %d\nlayers             %d\n"
                    "heads              %d\nchannels           %d\nparameters         %zu (%.1fM)\n",
                    c.max_seq_len, c.vocab_size, c.padded_vocab_size, c.num_layers, c.num_heads, c.channels,
                    m.num_parameters(), double(m.num_parameters()) / 1e6);
        return 0;
    }

    //  generate

    int cmd_generate(const Args& a) {
        setup_threads(a);
        GPT2 model = GPT2::load(a.req("model"));
        Tokenizer tok = Tokenizer::load(a.req("tokenizer"));
        const Config& cfg = model.config();
        if (tok.vocab_size() > cfg.vocab_size) throw std::runtime_error("tokenizer vocabulary is larger than the model's");

        std::string prompt = a.has("prompt-file") ? read_file(a.req("prompt-file")) : a.str("prompt", "");
        std::vector<int> ctx = tok.encode(prompt);
        if (ctx.empty()) ctx.push_back(tok.eot_token());  // unconditional generation starts from <|endoftext|>
        if (int(ctx.size()) >= cfg.max_seq_len) throw std::runtime_error("prompt does not fit in the context window");
        const int max_new = std::min(a.integer("max-tokens", 128), cfg.max_seq_len - int(ctx.size()));

        Sampler sampler(sampler_config(a), seed_from(a));
        KVCache cache = model.make_cache();
        std::vector<float> logits(size_t(cfg.padded_vocab_size));

        auto t0 = Clock::now();
        model.forward_cached(cache, ctx.data(), int(ctx.size()), logits.data());
        const double prefill_s = seconds_since(t0);

        std::fwrite(prompt.data(), 1, prompt.size(), stdout);
        std::vector<int> generated;
        t0 = Clock::now();
        for (int i = 0; i < max_new; ++i) {
            const int t = sampler.sample(logits.data(), cfg.vocab_size, generated);
            if (t == tok.eot_token()) break;
            generated.push_back(t);
            const std::string& s = tok.token_bytes(t);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::fflush(stdout);
            if (i + 1 < max_new) model.forward_cached(cache, &t, 1, logits.data());
        }
        const double dec_s = seconds_since(t0);
        std::printf("\n");
        std::fprintf(stderr, "[prefill %zu tokens: %.2fs | decode %zu tokens: %.2fs = %.1f tok/s]\n", ctx.size(),
                     prefill_s, generated.size(), dec_s, dec_s > 0 ? double(generated.size()) / dec_s : 0.0);
        return 0;
    }

    // chat

    const char* kPreamble =
        "The following is a conversation between a Human and a helpful, friendly AI assistant. "
        "The AI gives clear, honest, concise answers.\n\n"
        "Human: Hi there!\n"
        "AI: Hello! How can I help you today?\n"
        "Human: What is the capital of France?\n"
        "AI: The capital of France is Paris.\n";

    int cmd_chat(const Args& a) {
        setup_threads(a);
        GPT2 model = GPT2::load(a.req("model"));
        Tokenizer tok = Tokenizer::load(a.req("tokenizer"));
        const Config& cfg = model.config();
        const int V = cfg.vocab_size, maxT = cfg.max_seq_len;
        const int max_reply = std::min(a.integer("max-reply", 100), maxT / 2);
        Sampler sampler(sampler_config(a), seed_from(a));

        const std::vector<int> preamble = tok.encode(a.has("preamble-file") ? read_file(a.req("preamble-file")) : kPreamble);
        const std::vector<int> newline = tok.encode("\n");
        if (int(preamble.size()) + max_reply + 64 > maxT)
            throw std::runtime_error("model context window (" + std::to_string(maxT) + " tokens) is too small for the chat preamble");
        std::vector<char> has_newline(size_t(V), 0);
        for (int id = 0; id < std::min(V, tok.vocab_size()); ++id) has_newline[size_t(id)] = tok.token_bytes(id).find('\n') != std::string::npos;

        std::deque<std::vector<int>> turns;  // token history, oldest first (dropped when the window fills)
        KVCache cache = model.make_cache();
        std::vector<float> logits(size_t(cfg.padded_vocab_size));

        auto rebuild = [&] {  // re-prefill preamble + remaining turns
            std::vector<int> ctx = preamble;
            for (const auto& t : turns) ctx.insert(ctx.end(), t.begin(), t.end());
            cache.reset();
            model.forward_cached(cache, ctx.data(), int(ctx.size()), logits.data());
        };
        rebuild();

        std::printf("GPT-2 chat (%.0fM parameters). Commands: /reset, /quit\n", double(model.num_parameters()) / 1e6);
        std::printf("Note: base GPT-2 is a text-completion model, not an instruction-tuned assistant.\n");
        std::string line;
        for (;;) {
            std::printf("\nYou: ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line) || line == "/quit") break;
            if (line == "/reset") {
                turns.clear();
                rebuild();
                std::printf("(conversation cleared)\n");
                continue;
            }
            if (line.empty()) continue;

            const std::vector<int> user = tok.encode("Human: " + line + "\nAI:");
            if (int(preamble.size() + user.size()) + max_reply > maxT) {
                std::printf("(message too long for the context window)\n");
                continue;
            }

            // Evict the oldest turns until the history, this message and a full reply fit in the window.
            size_t history = preamble.size();
            for (const auto& t : turns) history += t.size();
            bool dropped = false;
            while (history + user.size() + size_t(max_reply) > size_t(maxT) && !turns.empty()) {
                history -= turns.front().size();
                turns.pop_front();
                dropped = true;
            }
            if (dropped) rebuild();
            model.forward_cached(cache, user.data(), int(user.size()), logits.data());

            std::vector<int> turn = user, reply;
            bool ended_line = false;
            std::printf("AI:");
            for (int i = 0; i < max_reply; ++i) {
                if (i == 0)  // the reply must contain at least some text
                    for (int id = 0; id < V; ++id)
                        if (has_newline[size_t(id)]) logits[size_t(id)] = -INFINITY;
                const int t = sampler.sample(logits.data(), V, reply);
                if (t == tok.eot_token()) break;
                const std::string& bytes = tok.token_bytes(t);
                const size_t nl = bytes.find('\n');
                std::fwrite(bytes.data(), 1, nl == std::string::npos ? bytes.size() : nl, stdout);
                std::fflush(stdout);
                turn.push_back(t);
                reply.push_back(t);
                if (cache.length + 1 > maxT) break;
                model.forward_cached(cache, &t, 1, logits.data());
                if (nl != std::string::npos) {  // a reply is one paragraph: stop at the first newline
                    ended_line = true;
                    break;
                }
            }
            if (!ended_line && cache.length + int(newline.size()) <= maxT) {
                model.forward_cached(cache, newline.data(), int(newline.size()), logits.data());
                turn.insert(turn.end(), newline.begin(), newline.end());
            }
            std::printf("\n");
            turns.push_back(std::move(turn));
        }
        return 0;
    }

    // tokenize
    int cmd_tokenize(const Args& a) {
        Tokenizer tok = Tokenizer::load(a.req("tokenizer"));
        const std::string text = read_file(a.req("input"));
        auto t0 = Clock::now();
        std::vector<int> ids = tok.encode(text);
        // GPT-2 convention: documents are separated by <|endoftext|>; add one at the start.
        ids.insert(ids.begin(), tok.eot_token());
        write_token_file(a.req("output"), ids);
        std::printf("%zu bytes -> %zu tokens in %.2fs, wrote %s\n", text.size(), ids.size(), seconds_since(t0),
                    a.req("output").c_str());
        return 0;
    }

    // train
    float evaluate(GPT2& model, DataLoader& loader, int B, int T, int batches) {
        std::vector<int> x, y;
        double sum = 0;
        for (int i = 0; i < batches; ++i) {
            loader.next_batch(x, y);
            sum += model.forward(x.data(), y.data(), B, T);
        }
        return float(sum / batches);
    }

    int round_up(int v, int m) { return (v + m - 1) / m * m; }

    int cmd_train(const Args& a) {
        setup_threads(a);
        const uint64_t seed = seed_from(a);
        const std::vector<int> tokens = read_token_file(a.req("data"));

        GPT2 model;
        if (a.has("init")) {
            model = GPT2::load(a.req("init"));
        } else if (a.has("scratch")) {
            Config c;
            c.num_layers = a.integer("layers", 6);
            c.num_heads = a.integer("heads", 6);
            c.channels = a.integer("embd", 384);
            c.max_seq_len = a.integer("ctx", 256);
            c.vocab_size = a.has("tokenizer") ? Tokenizer::load(a.req("tokenizer")).vocab_size() : a.integer("vocab", 50257);
            c.padded_vocab_size = round_up(c.vocab_size, 128);
            model = GPT2::random_init(c, seed);
        } else {
            throw std::runtime_error("train needs --init <checkpoint.bin> (fine-tune) or --scratch (new random model)");
        }
        const Config& cfg = model.config();
        for (int t : tokens)
            if (t >= cfg.vocab_size) throw std::runtime_error("dataset contains token ids outside the model's vocabulary");

        const int B = a.integer("B", 4), T = a.integer("T", 64);
        if (T > cfg.max_seq_len) throw std::runtime_error("--T exceeds the model's context length");
        const int steps = a.integer("steps", 100);
        const float lr = a.real("lr", 3e-4f), min_lr_frac = a.real("min-lr-frac", 0.1f);
        const int warmup = a.integer("warmup", std::min(100, steps / 10));
        const float wd = a.real("wd", 0.01f), clip = a.real("clip", 1.0f);
        const int val_every = a.integer("val-every", 20), save_every = a.integer("save-every", 0);
        const std::string out = a.str("out", "gpt2_trained.bin");

        // Hold out the last 10% of the tokens for validation (if there is enough data).
        size_t val_n = tokens.size() / 10;
        if (val_n < size_t(T) + 2) val_n = 0;
        const size_t train_end = tokens.size() - val_n;
        DataLoader train_loader(tokens, 0, train_end, B, T, seed);
        std::unique_ptr<DataLoader> val_loader;
        if (val_n) val_loader = std::make_unique<DataLoader>(tokens, train_end, tokens.size(), B, T, seed + 1);

        std::printf("model: %.1fM params | data: %zu train / %zu val tokens | B=%d T=%d | %d steps, lr %.2e\n", double(model.num_parameters()) / 1e6, train_end, val_n, B, T, steps, lr);

        std::vector<int> x, y;
        for (int step = 1; step <= steps; ++step) {
            const auto t0 = Clock::now();
            train_loader.next_batch(x, y);
            const float loss = model.forward(x.data(), y.data(), B, T);
            if (!std::isfinite(loss)) throw std::runtime_error("loss became NaN/inf - try a lower --lr");
            model.zero_grad();
            model.backward();
            const float gn = model.grad_norm();
            if (clip > 0 && gn > clip) model.scale_grads(clip / gn);

            float cur_lr;
            if (step <= warmup) {
                cur_lr = lr * float(step) / float(std::max(1, warmup));
            } else {
                const float prog = float(step - warmup) / float(std::max(1, steps - warmup));
                cur_lr = lr * (min_lr_frac + (1.0f - min_lr_frac) * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
            }
            model.update(cur_lr, 0.9f, 0.999f, 1e-8f, wd, step);

            const double dt = seconds_since(t0);
            std::printf("step %4d/%d | loss %.4f | grad norm %.3f | lr %.2e | %.0f ms | %.0f tok/s\n", step, steps, loss, gn,
                        cur_lr, dt * 1000, double(B) * T / dt);
            std::fflush(stdout);
            if (val_loader && (step % val_every == 0 || step == steps))
                std::printf("         val loss %.4f\n", evaluate(model, *val_loader, B, T, 4));
            if (save_every > 0 && step % save_every == 0 && step != steps) model.save(out);
        }
        model.save(out);
        std::printf("saved %s\n", out.c_str());
        return 0;
    }

    // logits
    // Debug/verification helper: prints the top next-token logits for an explicit token-id prompt, so the
    // output can be compared with another implementation (see scripts/verify_against_hf.py).
    int cmd_logits(const Args& a) {
        setup_threads(a);
        GPT2 model = GPT2::load(a.req("model"));
        const Config& cfg = model.config();
        std::vector<int> ids;
        std::stringstream ss(a.req("tokens"));
        for (std::string item; std::getline(ss, item, ',');) ids.push_back(std::stoi(item));
        if (ids.empty()) throw std::runtime_error("--tokens needs a comma-separated list of ids");
        KVCache cache = model.make_cache();
        std::vector<float> logits(size_t(cfg.padded_vocab_size));
        model.forward_cached(cache, ids.data(), int(ids.size()), logits.data());
        std::vector<int> order(size_t(cfg.vocab_size));
        for (int i = 0; i < cfg.vocab_size; ++i) order[size_t(i)] = i;
        const int top = std::min(a.integer("top", 5), cfg.vocab_size);
        std::partial_sort(order.begin(), order.begin() + top, order.end(),
                          [&](int x, int y) { return logits[size_t(x)] > logits[size_t(y)]; });
        for (int i = 0; i < top; ++i) std::printf("%d %.5f\n", order[size_t(i)], logits[size_t(order[size_t(i)])]);
        return 0;
    }

    // bench
    int cmd_bench(const Args& a) {
        setup_threads(a);
        Config c;  // GPT-2 124M
        if (a.has("small")) {
            c.num_layers = 6;
            c.num_heads = 6;
            c.channels = 384;
        }
        std::printf("initialising %s random model...\n", a.has("small") ? "6-layer/384-wide" : "GPT-2 124M-shaped");
        GPT2 model = GPT2::random_init(c, 1);
        std::printf("%.1fM parameters\n", double(model.num_parameters()) / 1e6);

        KVCache cache = model.make_cache();
        std::vector<float> logits(size_t(c.padded_vocab_size));
        std::vector<int> prompt(128);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int(i * 7919 % 50000);
        auto t0 = Clock::now();
        model.forward_cached(cache, prompt.data(), int(prompt.size()), logits.data());
        double s = seconds_since(t0);
        std::printf("prefill  128 tokens : %.2fs (%.0f tok/s)\n", s, 128 / s);
        t0 = Clock::now();
        const int n = 32;
        for (int i = 0; i < n; ++i) {
            const int t = i * 31 % 50000;
            model.forward_cached(cache, &t, 1, logits.data());
        }
        s = seconds_since(t0);
        std::printf("decode   %d tokens  : %.2fs (%.1f tok/s)\n", n, s, n / s);

        const int B = a.integer("B", 4), T = a.integer("T", 64);
        std::vector<int> x(size_t(B) * T), y(size_t(B) * T);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = int(i * 131 % 50000);
            y[i] = int((i * 131 + 17) % 50000);
        }
        for (int rep = 0; rep < 2; ++rep) {
            t0 = Clock::now();
            const float loss = model.forward(x.data(), y.data(), B, T);
            const double f = seconds_since(t0);
            t0 = Clock::now();
            model.zero_grad();
            model.backward();
            const double b = seconds_since(t0);
            t0 = Clock::now();
            model.update(1e-4f, 0.9f, 0.999f, 1e-8f, 0.f, rep + 1);
            const double u = seconds_since(t0);
            std::printf("train step B=%d T=%d : fwd %.2fs + bwd %.2fs + adamw %.2fs = %.2fs (loss %.3f)\n", B, T, f, b, u,
                        f + b + u, loss);
        }
        return 0;
    }

    void usage() {
        std::fprintf(stderr,
                     "usage: gpt2 <command> [--option value ...]\n\n"
                     "  info      --model m.bin\n"
                     "  generate  --model m.bin --tokenizer t.bin [--prompt S] [--max-tokens N] [--temp F] [--top-k N]\n"
                     "            [--top-p F] [--repeat-penalty F] [--seed N] [--threads N]\n"
                     "  chat      --model m.bin --tokenizer t.bin [--max-reply N] [sampling options]\n"
                     "  tokenize  --tokenizer t.bin --input text.txt --output data.bin\n"
                     "  train     --data data.bin (--init m.bin | --scratch [--layers N --heads N --embd N --ctx N])\n"
                     "            [--tokenizer t.bin] [--B N --T N --steps N --lr F --wd F --clip F --out ckpt.bin]\n"
                     "  logits    --model m.bin --tokens 1,2,3 [--top N]   (debug: top next-token logits)\n"
                     "  bench     [--small] [--B N --T N]\n");
    }
}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = Args::parse(argc, argv);
        if (a.cmd == "info") return cmd_info(a);
        if (a.cmd == "generate") return cmd_generate(a);
        if (a.cmd == "chat") return cmd_chat(a);
        if (a.cmd == "tokenize") return cmd_tokenize(a);
        if (a.cmd == "train") return cmd_train(a);
        if (a.cmd == "bench") return cmd_bench(a);
        if (a.cmd == "logits") return cmd_logits(a);
        usage();
        return a.cmd.empty() || a.cmd == "help" ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
