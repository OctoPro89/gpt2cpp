#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace gpt {
    struct SamplerConfig {
        float temperature = 0.8f;       // <= 0 means greedy (argmax)
        int top_k = 40;                 // <= 0 disables
        float top_p = 0.95f;            // >= 1 disables
        float repetition_penalty = 1.0f;  // > 1 discourages tokens in `recent` (CTRL-style)
    };

    class Sampler {
    public:
        Sampler(SamplerConfig cfg, uint64_t seed) : cfg_(cfg), rng_(seed) {}
        // Picks a token among the first V logits. `logits` is modified in place.
        int sample(float* logits, int V, const std::vector<int>& recent = {});

    private:
        SamplerConfig cfg_;
        std::mt19937_64 rng_;
    };
}  // namespace gpt
