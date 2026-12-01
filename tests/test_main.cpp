// Self-contained test suite (no framework). Run: ./gpt2_tests
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "data.hpp"
#include "gpt2.hpp"
#include "ops.hpp"
#include "sampler.hpp"
#include "threadpool.hpp"
#include "tokenizer.hpp"

using namespace gpt;

static int g_failed = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++g_failed;                                               \
            std::printf("    FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
        }                                                             \
    } while (0)

static Config tiny_config() {
    Config c;
    c.max_seq_len = 16;
    c.vocab_size = 50;
    c.padded_vocab_size = 64;
    c.num_layers = 2;
    c.num_heads = 2;
    c.channels = 16;
    return c;
}

static std::vector<int> random_tokens(size_t n, int V, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int> t(n);
    for (int& x : t) x = int(rng() % uint64_t(V));
    return t;
}

static void test_gradients() {
    const Config cfg = tiny_config();
    GPT2 m = GPT2::random_init(cfg, 1234, 0.2f);
    const int B = 2, T = 6;
    auto in = random_tokens(B * T, cfg.vocab_size, 1);
    auto tg = random_tokens(B * T, cfg.vocab_size, 2);

    const float loss0 = m.forward(in.data(), tg.data(), B, T);
    m.zero_grad();
    m.backward();
    std::vector<float> grads(m.grads_data(), m.grads_data() + m.num_parameters());
    std::printf("    loss=%.4f (ln V = %.4f)\n", loss0, std::log(float(cfg.vocab_size)));

    // Finite differences, sampled per tensor.
    const auto sizes = param_sizes(cfg);
    const char* names[] = {"wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb", "attprojw", "attprojb",
                           "ln2w", "ln2b", "fcw", "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb"};
    std::mt19937_64 rng(99);
    const float eps = 1e-2f;
    size_t off = 0;
    float worst = 0.f;
    for (int ti = 0; ti < kNumParamTensors; ++ti) {
        int bad = 0, checked = 0;
        float tensor_worst = 0.f;
        for (int s = 0; s < 24; ++s) {
            size_t idx = off + rng() % sizes[ti];
            float* p = m.params_data() + idx;
            const float orig = *p;
            *p = orig + eps;
            const float lp = m.forward(in.data(), tg.data(), B, T);
            *p = orig - eps;
            const float lm = m.forward(in.data(), tg.data(), B, T);
            *p = orig;
            const float numeric = (lp - lm) / (2 * eps);
            const float analytic = grads[idx];
            const float err = std::fabs(numeric - analytic);
            const float tol = 2e-3f + 0.03f * std::max(std::fabs(numeric), std::fabs(analytic));
            tensor_worst = std::max(tensor_worst, err);
            ++checked;
            if (err > tol) {
                ++bad;
                std::printf("      %s[%zu]: analytic=%.6f numeric=%.6f\n", names[ti], idx - off, analytic, numeric);
            }
        }
        worst = std::max(worst, tensor_worst);
        CHECK(bad == 0, "%s: %d/%d gradient entries disagree", names[ti], bad, checked);
        off += sizes[ti];
    }
    std::printf("    worst abs gradient error across tensors: %.2e\n", worst);
}

// The end-to-end gradient check is loose (fp32 finite differences), so the
// hand-derived elementwise derivative gets its own test over a wide input range.
static void test_gelu_op() {
    const int N = 121;
    std::vector<float> x(N), y(N), yp(N), ym(N), dx(N, 0.f), ones(N, 1.f);
    for (int i = 0; i < N; ++i) x[i] = -6.f + 0.1f * float(i);
    ops::gelu_backward(dx.data(), x.data(), ones.data(), N);
    const float eps = 1e-2f;
    float worst = 0.f;
    for (int i = 0; i < N; ++i) {
        float xp = x[i] + eps, xm = x[i] - eps, a, b;
        ops::gelu_forward(&a, &xp, 1);
        ops::gelu_forward(&b, &xm, 1);
        const float numeric = (a - b) / (2 * eps);
        worst = std::max(worst, std::fabs(numeric - dx[i]));
    }
    std::printf("    worst |analytic - numeric| GELU derivative on [-6,6]: %.2e\n", worst);
    CHECK(worst < 1e-3f, "worst=%g", worst);
    float z = 0.f, gz;
    ops::gelu_forward(&gz, &z, 1);
    CHECK(gz == 0.f, "gelu(0) == 0");
    float big = 6.f, gb;
    ops::gelu_forward(&gb, &big, 1);
    CHECK(std::fabs(gb - 6.f) < 1e-3f, "gelu(6) ~= 6");
}

static void test_kv_cache_matches_full_forward() {
    const Config cfg = tiny_config();
    GPT2 m = GPT2::random_init(cfg, 7, 0.2f);
    const int T = 12;
    auto toks = random_tokens(T, cfg.vocab_size, 5);
    m.forward(toks.data(), nullptr, 1, T);
    const int Vp = cfg.padded_vocab_size;
    std::vector<float> full(m.logits(), m.logits() + size_t(T) * Vp);

    float maxdiff = 0.f;
    std::vector<float> lg(Vp);
    // (a) one token at a time
    KVCache c1 = m.make_cache();
    for (int t = 0; t < T; ++t) {
        m.forward_cached(c1, &toks[t], 1, lg.data());
        for (int v = 0; v < cfg.vocab_size; ++v) maxdiff = std::max(maxdiff, std::fabs(lg[v] - full[size_t(t) * Vp + v]));
    }
    // (b) batched prefill of 7 tokens, then one at a time
    KVCache c2 = m.make_cache();
    m.forward_cached(c2, toks.data(), 7, lg.data());
    for (int v = 0; v < cfg.vocab_size; ++v) maxdiff = std::max(maxdiff, std::fabs(lg[v] - full[size_t(6) * Vp + v]));
    for (int t = 7; t < T; ++t) {
        m.forward_cached(c2, &toks[t], 1, lg.data());
        for (int v = 0; v < cfg.vocab_size; ++v) maxdiff = std::max(maxdiff, std::fabs(lg[v] - full[size_t(t) * Vp + v]));
    }
    std::printf("    max |logit diff| cached vs full: %.2e\n", maxdiff);
    CHECK(maxdiff < 1e-4f, "diff=%g", maxdiff);

    bool threw = false;
    try {
        m.forward_cached(c2, toks.data(), 8, lg.data());  // 12 + 8 > 16
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "overflowing the context window must throw");
}

static void test_thread_determinism() {
    const Config cfg = tiny_config();
    GPT2 m = GPT2::random_init(cfg, 3, 0.2f);
    auto in = random_tokens(2 * 8, cfg.vocab_size, 11);
    auto tg = random_tokens(2 * 8, cfg.vocab_size, 12);
    ThreadPool::set_global_threads(1);
    const float l1 = m.forward(in.data(), tg.data(), 2, 8);
    ThreadPool::set_global_threads(4);
    const float l4 = m.forward(in.data(), tg.data(), 2, 8);
    std::printf("    loss 1 thread=%.7f, 4 threads=%.7f\n", l1, l4);
    CHECK(l1 == l4, "forward pass must be bit-identical regardless of thread count");

    // Backward uses per-chunk partial sums, so allow tiny float reordering differences.
    auto grads_with = [&](size_t threads) {
        ThreadPool::set_global_threads(threads);
        m.forward(in.data(), tg.data(), 2, 8);
        m.zero_grad();
        m.backward();
        return std::vector<float>(m.grads_data(), m.grads_data() + m.num_parameters());
    };
    auto g1 = grads_with(1), g4 = grads_with(4);
    float maxd = 0.f;
    for (size_t i = 0; i < g1.size(); ++i) maxd = std::max(maxd, std::fabs(g1[i] - g4[i]));
    std::printf("    max grad diff 1 vs 4 threads: %.2e\n", maxd);
    CHECK(maxd < 1e-5f, "maxd=%g", maxd);
}

static void test_overfit_and_update() {
    const Config cfg = tiny_config();
    GPT2 m = GPT2::random_init(cfg, 42, 0.02f);
    const int B = 2, T = 8;
    auto in = random_tokens(B * T, cfg.vocab_size, 21);
    auto tg = random_tokens(B * T, cfg.vocab_size, 22);
    float first = 0.f, last = 0.f;
    for (int step = 1; step <= 200; ++step) {
        const float loss = m.forward(in.data(), tg.data(), B, T);
        if (step == 1) first = loss;
        last = loss;
        m.zero_grad();
        m.backward();
        m.update(1e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, step);
    }
    std::printf("    loss: %.4f -> %.4f after 200 AdamW steps on one batch\n", first, last);
    CHECK(first > 3.0f, "initial loss should be near ln(V)");
    CHECK(last < 0.1f * first, "model failed to memorise a single batch");
}

static void test_checkpoint_roundtrip() {
    const Config cfg = tiny_config();
    GPT2 a = GPT2::random_init(cfg, 5);
    const std::string path = "/tmp/gpt2cpp_test_ckpt.bin";
    a.save(path);
    GPT2 b = GPT2::load(path);
    CHECK(b.config().num_layers == cfg.num_layers && b.config().channels == cfg.channels &&
              b.config().padded_vocab_size == cfg.padded_vocab_size && b.config().max_seq_len == cfg.max_seq_len,
          "config mismatch");
    CHECK(a.num_parameters() == b.num_parameters(), "param count mismatch");
    CHECK(std::memcmp(a.params_data(), b.params_data(), a.num_parameters() * sizeof(float)) == 0, "weights differ");
    std::remove(path.c_str());

    bool threw = false;
    try {
        GPT2::load("/tmp/does_not_exist.bin");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "loading a missing file must throw");
}

static void test_param_count_gpt2_124m() {
    Config c;  // defaults are GPT-2 124M
    size_t n = 0;
    for (size_t s : param_sizes(c)) n += s;
    std::printf("    GPT-2 small parameter count (with padded vocab): %zu\n", n);
    CHECK(n == 124475904, "llm.c reports 124475904 parameters for gpt2_124M.bin, got %zu", n);
}

// ---------------------------------------------------------------------------
static Tokenizer make_test_tokenizer() {
    std::vector<std::string> vocab;
    for (int b = 0; b < 256; ++b) vocab.push_back(std::string(1, char(b)));
    vocab.push_back("he");   // 256
    vocab.push_back("ll");   // 257
    vocab.push_back("hell"); // 258
    vocab.push_back("hello");// 259
    vocab.push_back("<|endoftext|>");  // 260
    std::vector<Tokenizer::Merge> merges = {
        {uint32_t('h'), uint32_t('e'), 256},  // rank 0
        {uint32_t('l'), uint32_t('l'), 257},  // rank 1
        {256, 257, 258},                       // rank 2: he + ll
        {258, uint32_t('o'), 259},             // rank 3
    };
    return Tokenizer::from_tables(vocab, merges, 260);
}

static void test_tokenizer() {
    // Pre-tokenisation must match GPT-2's regex.
    auto split = [](const char* s) {
        std::vector<std::string> v;
        for (auto sv : Tokenizer::pretokenize(s)) v.emplace_back(sv);
        return v;
    };
    using V = std::vector<std::string>;
    CHECK(split("Hello, world! I'm 5  ok") == (V{"Hello", ",", " world", "!", " I", "'m", " 5", " ", " ok"}),
          "basic split");
    CHECK(split("don't you've we'll") == (V{"don", "'t", " you", "'ve", " we", "'ll"}), "contractions");
    CHECK(split("a\n\nb") == (V{"a", "\n", "\n", "b"}) || split("a\n\nb") == (V{"a", "\n\n", "b"}), "newlines");
    CHECK(split("x   ") == (V{"x", "   "}), "trailing spaces");
    CHECK(split("end.\n") == (V{"end", ".", "\n"}), "trailing newline");
    CHECK(split("1234abc") == (V{"1234", "abc"}), "digits");
    CHECK(split("") == V{}, "empty");

    Tokenizer tok = make_test_tokenizer();
    // Merge priority: h e l l o -> he, ll (rank 1) -> hell via rank 2 -> hello via rank 3.
    CHECK(tok.encode("hello") == (std::vector<int>{259}), "full merge chain");
    CHECK(tok.encode("hell") == (std::vector<int>{258}), "partial chain");
    CHECK(tok.encode("hex") == (std::vector<int>{256, int('x')}), "partial merge");

    // Round trip on arbitrary bytes, including invalid UTF-8.
    std::mt19937_64 rng(8);
    for (int it = 0; it < 200; ++it) {
        std::string s;
        const size_t len = rng() % 40;
        for (size_t i = 0; i < len; ++i) s.push_back(char(rng() & 0xFF));
        CHECK(tok.decode(tok.encode(s)) == s, "round-trip failed for iteration %d", it);
    }
    const std::string text = "Héllo wörld — 你好!\n  hello  hell";
    CHECK(tok.decode(tok.encode(text)) == text, "unicode round trip");
}

static void test_sampler_and_data() {
    // Greedy picks the argmax; top_k=1 is also deterministic.
    std::vector<float> lg = {0.1f, 3.0f, 0.2f, -1.f};
    Sampler greedy({0.f, 0, 1.f, 1.f}, 1);
    CHECK(greedy.sample(lg.data(), 4) == 1, "greedy");
    Sampler k1({1.0f, 1, 1.f, 1.f}, 1);
    for (int i = 0; i < 20; ++i) {
        std::vector<float> l2 = lg;
        CHECK(k1.sample(l2.data(), 4) == 1, "top_k=1");
    }
    // Repetition penalty can flip the argmax.
    std::vector<float> l3 = lg;
    Sampler pen({0.f, 0, 1.f, 100.f}, 1);
    CHECK(pen.sample(l3.data(), 4, {1}) != 1, "repetition penalty");
    // Sampling distribution roughly follows softmax.
    Sampler s({1.0f, 0, 1.f, 1.f}, 77);
    int counts[2] = {0, 0};
    for (int i = 0; i < 4000; ++i) {
        float l[2] = {std::log(3.f), 0.f};  // p = 0.75 / 0.25
        ++counts[s.sample(l, 2)];
    }
    const double frac = counts[0] / 4000.0;
    CHECK(std::fabs(frac - 0.75) < 0.03, "sampled fraction %.3f", frac);

    // Token file round trip and loader shapes.
    std::vector<int> toks(500);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = int(i % 50000);
    write_token_file("/tmp/gpt2cpp_test_tokens.bin", toks);
    auto back = read_token_file("/tmp/gpt2cpp_test_tokens.bin");
    CHECK(back == toks, "token file round trip");
    DataLoader dl(back, 0, back.size(), 3, 10, 1);
    std::vector<int> x, y;
    dl.next_batch(x, y);
    bool shifted = x.size() == 30 && y.size() == 30;
    for (size_t b = 0; shifted && b < 3; ++b)
        for (size_t t = 0; t < 10; ++t) shifted = shifted && (y[b * 10 + t] == back[size_t(x[b * 10 + t]) + 1]);
    CHECK(shifted, "targets must be inputs shifted by one");
    std::remove("/tmp/gpt2cpp_test_tokens.bin");
}

int main() {
    struct Test {
        const char* name;
        std::function<void()> fn;
    };
    const Test tests[] = {
        {"parameter count of GPT-2 124M", test_param_count_gpt2_124m},
        {"tokenizer", test_tokenizer},
        {"sampler + data loader", test_sampler_and_data},
        {"checkpoint round trip", test_checkpoint_roundtrip},
        {"KV-cache == full forward", test_kv_cache_matches_full_forward},
        {"GELU op vs numeric derivative", test_gelu_op},
        {"gradient check (finite differences)", test_gradients},
        {"thread-count determinism", test_thread_determinism},
        {"overfit one batch with AdamW", test_overfit_and_update},
    };
    for (const auto& t : tests) {
        const int before = g_failed;
        std::printf("[ RUN  ] %s\n", t.name);
        std::fflush(stdout);
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_failed;
            std::printf("    EXCEPTION: %s\n", e.what());
        }
        std::printf("[ %s ] %s\n", g_failed == before ? " OK " : "FAIL", t.name);
    }
    std::printf("\n%s (%d failed check(s))\n", g_failed ? "SOME TESTS FAILED" : "ALL TESTS PASSED", g_failed);
    return g_failed ? 1 : 0;
}
