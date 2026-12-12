/** Jeveration text-to-image: one decision pass over 128 image codes, then a 512-px code decoder. */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct JeverationParams;
struct QwenTokenizerHandle;

namespace librediffusion
{
class CachedTensorRTEngine;
class JeverationEngine;

constexpr int kJevPromptLen = 145;   // 8 chat head + 128 prompt + 9 chat tail, left padded
constexpr int kJevMaxPromptTokens = 128;
constexpr int kJevCodes = 128;
constexpr int kJevCodeDim = 64;
constexpr int kJevVocab = 8192;
constexpr int kJevClipLen = 77;
constexpr int kJevClipDim = 768;
constexpr int kJevImageSize = 512;
constexpr float kJevMaskProb = 0.6f;
constexpr float kJevStateNoise = 0.1f;

struct JeverationPaths
{
  std::string decide, clip_text, decoder, random_state, tokenizer;
  // decide.engine clip_text.engine decoder.engine random_state.safetensors tokenizer.json in dir
  static JeverationPaths from_bundle(const std::string& dir);
};

struct JeverationTokens
{
  int32_t ids[kJevPromptLen];
  int32_t mask[kJevPromptLen];
  int32_t clip[kJevClipLen];
  int prompt_tokens; // after the 128 cut
};

class JeverationPipeline
{
public:
  explicit JeverationPipeline(const JeverationPaths& paths);
  ~JeverationPipeline();
  JeverationPipeline(const JeverationPipeline&) = delete;
  JeverationPipeline& operator=(const JeverationPipeline&) = delete;

  JeverationTokens tokenize(const std::string& prompt) const;

  // Each enqueues on `stream`; the device buffers below are fixed for the pipeline's lifetime.
  void upload_tokens(const JeverationTokens& t, cudaStream_t stream); // ids/mask/clip ids
  void encode_text(cudaStream_t stream);                               // clip ids -> text_guidance
  void set_params(uint64_t seed, float temperature, cudaStream_t stream);
  void random_state(cudaStream_t stream);                              // -> state, t
  void decide(cudaStream_t stream);                                    // ids, mask, state, t -> logits
  void sample(const float* uniform, cudaStream_t stream);              // logits -> codes
  void decode(cudaStream_t stream);                                    // codes, text_guidance -> image
  void to_rgba(cudaStream_t stream);                                   // image -> rgba

  // random_state -> decide -> sample -> decode -> to_rgba, as a CUDA graph when use_graph.
  void frame(bool use_graph, cudaStream_t stream);

  int32_t* d_ids() const { return ids_; }
  int32_t* d_mask() const { return mask_; }
  int32_t* d_clip_ids() const { return clip_ids_; }
  float* d_text_guidance() const { return tg_; }
  float* d_state() const { return state_; }
  float* d_t() const { return t_; }
  float* d_logits() const { return logits_; }
  int32_t* d_codes() const { return codes_; }
  float* d_image() const { return image_; }
  unsigned char* d_rgba() const { return rgba_; }

private:
  std::unique_ptr<JeverationEngine> decide_, clip_, decoder_;
  QwenTokenizerHandle* tok_{};
  std::vector<int32_t> head_ids_, tail_ids_;
  int32_t pad_id_{};

  void* activations_{};
  float *mask_emb_{}, *codebook_std_{};
  int32_t *ids_{}, *mask_{}, *clip_ids_{}, *codes_{};
  float *tg_{}, *state_{}, *t_{}, *logits_{}, *image_{};
  unsigned char* rgba_{};
  JeverationParams* params_{};      // device
  JeverationParams* params_host_{}; // pinned

  cudaGraph_t graph_{};
  cudaGraphExec_t graph_exec_{};
  bool graph_failed_{};

  void run_frame(cudaStream_t stream);
  void free_all();
};

} // namespace librediffusion
