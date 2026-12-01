// GPT-2 model: parameters, forward/backward (training), AdamW, KV-cached
// inference, and the llm.c fp32 checkpoint format.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

    namespace gpt {
    struct Config {
        int max_seq_len = 1024;
        int vocab_size = 50257;
        int padded_vocab_size = 50304;  // vocab rounded up for alignment; padding rows are unused
        int num_layers = 12;
        int num_heads = 12;
        int channels = 768;
    };

    constexpr int kNumParamTensors = 16;
    constexpr int kNumActTensors = 22;

    struct ParameterTensors {
        float* wte;       // (Vp, C)   token embedding, also the (tied) output projection
        float* wpe;       // (maxT, C) position embedding
        float* ln1w;      // (L, C)
        float* ln1b;      // (L, C)
        float* qkvw;      // (L, 3C, C)
        float* qkvb;      // (L, 3C)
        float* attprojw;  // (L, C, C)
        float* attprojb;  // (L, C)
        float* ln2w;      // (L, C)
        float* ln2b;      // (L, C)
        float* fcw;       // (L, 4C, C)
        float* fcb;       // (L, 4C)
        float* fcprojw;   // (L, C, 4C)
        float* fcprojb;   // (L, C)
        float* lnfw;      // (C)
        float* lnfb;      // (C)
    };

    struct ActivationTensors {
        float *encoded, *ln1, *ln1_mean, *ln1_rstd, *qkv, *atty, *att, *attproj, *residual2, *ln2, *ln2_mean,
            *ln2_rstd, *fch, *fch_gelu, *fcproj, *residual3, *lnf, *lnf_mean, *lnf_rstd, *logits, *probs, *losses;
    };

    std::array<size_t, kNumParamTensors> param_sizes(const Config& cfg);
    std::array<size_t, kNumActTensors> activation_sizes(const Config& cfg, int B, int T);

    // Per-layer key/value cache for fast autoregressive decoding.
    struct KVCache {
        std::vector<std::vector<float>> k, v;  // [layer] -> (maxT, C)
        int length = 0;                        // number of tokens currently cached
        void reset() { length = 0; }
    };

    class GPT2 {
    public:
        GPT2() = default;
        GPT2(const GPT2&) = delete;
        GPT2& operator=(const GPT2&) = delete;
        GPT2(GPT2&&) = default;
        GPT2& operator=(GPT2&&) = default;

        // llm.c fp32 checkpoint (e.g. gpt2_124M.bin, or the output of scripts/export_gpt2.py).
        static GPT2 load(const std::string& path);
        // Fresh GPT-2-style initialisation (normal(0, init_std); residual projections scaled by 1/sqrt(2L)).
        static GPT2 random_init(const Config& cfg, uint64_t seed, float init_std = 0.02f);
        void save(const std::string& path) const;

        const Config& config() const { return cfg_; }
        size_t num_parameters() const { return num_params_; }

        // ---- training ----
        // Runs the forward pass on a (B,T) batch. If targets is non-null returns the mean cross-entropy
        // loss (and enables backward()); otherwise returns -1. Logits are then available via logits().
        float forward(const int* inputs, const int* targets, int B, int T);
        void zero_grad();
        void backward();  // gradients ACCUMULATE into the grad buffer; call zero_grad() first
        float grad_norm() const;
        void scale_grads(float s);
        void update(float lr, float beta1, float beta2, float eps, float weight_decay, int step);  // AdamW; step >= 1
        const float* logits() const { return acts_.logits; }  // (B, T, Vp) from the last forward()

        // inference
        KVCache make_cache() const;
        // Feeds n tokens (appended after cache.length) and writes the next-token logits (Vp floats) of the
        // LAST token to logits_out. Prompts are processed in one batched pass; decode uses n == 1.
        void forward_cached(KVCache& cache, const int* tokens, int n, float* logits_out) const;

        // Raw access (used by tests / tooling).
        float* params_data() { return params_mem_.data(); }
        float* grads_data() { return grads_mem_.data(); }

    private:
        void init_from_config(const Config& cfg);
        void ensure_activations(int B, int T);

        Config cfg_{};
        size_t num_params_ = 0;
        std::vector<float> params_mem_, grads_mem_, m_mem_, v_mem_;
        ParameterTensors params_{}, grads_{};

        int B_ = 0, T_ = 0;
        std::vector<float> acts_mem_, grads_acts_mem_;
        ActivationTensors acts_{}, grads_acts_{};
        std::vector<int> inputs_, targets_;
        bool has_targets_ = false;
        float mean_loss_ = -1.f;
    };
}  // namespace gpt
