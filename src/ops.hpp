// Neural-network kernels (fp32, row-major), forward and backward.
//
// This header is the seam for future backends: a CUDA implementation only
// needs to provide the same functions. All *_backward functions ACCUMULATE
// (+=) into their gradient outputs, so callers must zero gradients first.
//
// Shape conventions: N = number of rows (B*T), C = channels, OC = output
// channels, NH = number of attention heads. Linear weights are stored as
// (OC, C), i.e. out = inp @ weight^T + bias.
#pragma once

#include <cstddef>

namespace gpt::ops {

void encoder_forward(float* out, const int* inp, const float* wte, const float* wpe, int B, int T, int C);
void encoder_backward(float* dwte, float* dwpe, const float* dout, const int* inp, int B, int T, int C);

void layernorm_forward(float* out, float* mean, float* rstd, const float* inp, const float* weight,
                       const float* bias, int N, int C);
void layernorm_backward(float* dinp, float* dweight, float* dbias, const float* dout, const float* inp,
                        const float* weight, const float* mean, const float* rstd, int N, int C);

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias, int N, int C, int OC);
void matmul_backward(float* dinp, float* dweight, float* dbias, const float* dout, const float* inp,
                     const float* weight, int N, int C, int OC);

// Causal multi-head self-attention. qkv is (B,T,3C) laid out [q|k|v]; att is
// (B,NH,T,T) post-softmax and is kept for the backward pass.
void attention_forward(float* out, float* att, const float* qkv, int B, int T, int C, int NH);
void attention_backward(float* dqkv, const float* dout, const float* qkv, const float* att, int B, int T, int C,
                        int NH);

// Inference-only attention over a KV cache. Appends k/v of the n new tokens at
// positions [pos0, pos0+n) to the cache (each (maxT, C)), then attends.
void attention_cached_forward(float* out, const float* qkv, float* kcache, float* vcache, int pos0, int n, int C,
                              int NH);

void gelu_forward(float* out, const float* inp, size_t N);  // out may alias inp
void gelu_backward(float* dinp, const float* inp, const float* dout, size_t N);

void residual_forward(float* out, const float* a, const float* b, size_t N);
void residual_backward(float* da, float* db, const float* dout, size_t N);

// Softmax over the first V of Vp logits per row (padding gets probability 0).
void softmax_forward(float* probs, const float* logits, int N, int V, int Vp);
void crossentropy_forward(float* losses, const float* probs, const int* targets, int N, int Vp);
void crossentropy_softmax_backward(float* dlogits, float dloss, const float* probs, const int* targets, int N,
                                   int V, int Vp);

}  // namespace gpt::ops
