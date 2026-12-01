#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gpt {
    int Sampler::sample(float* logits, int V, const std::vector<int>& recent) {
        if (cfg_.repetition_penalty != 1.0f) {
            std::vector<char> seen(static_cast<size_t>(V), 0);
            for (int t : recent) {
                if (t < 0 || t >= V || seen[size_t(t)]) continue;
                seen[size_t(t)] = 1;
                logits[t] = logits[t] > 0 ? logits[t] / cfg_.repetition_penalty : logits[t] * cfg_.repetition_penalty;
            }
        }
        if (cfg_.temperature <= 0.f) return int(std::max_element(logits, logits + V) - logits);

        std::vector<int> idx(static_cast<size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        auto by_logit = [&](int a, int b) { return logits[a] > logits[b]; };
        size_t keep = size_t(V);
        if (cfg_.top_k > 0 && cfg_.top_k < V) {
            keep = size_t(cfg_.top_k);
            std::nth_element(idx.begin(), idx.begin() + std::ptrdiff_t(keep), idx.end(), by_logit);
        }
        idx.resize(keep);
        std::sort(idx.begin(), idx.end(), by_logit);

        // Softmax with temperature over the candidates (sorted, so idx[0] is the max).
        std::vector<float> p(keep);
        const float maxl = logits[idx[0]];
        float sum = 0.f;
        for (size_t i = 0; i < keep; ++i) {
            p[i] = std::exp((logits[idx[i]] - maxl) / cfg_.temperature);
            sum += p[i];
        }
        for (float& v : p) v /= sum;

        if (cfg_.top_p < 1.0f) {
            float cum = 0.f;
            size_t cut = keep;
            for (size_t i = 0; i < keep; ++i) {
                cum += p[i];
                if (cum >= cfg_.top_p) {
                    cut = i + 1;
                    break;
                }
            }
            keep = cut;
            p.resize(keep);
            idx.resize(keep);
        }
        std::discrete_distribution<size_t> dist(p.begin(), p.end());
        return idx[dist(rng_)];
    }
}  // namespace gpt
