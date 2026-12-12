/** Jeveration: one decision pass over 128 image codes, then a 512-px code decoder. Text-to-image, or
 * image-to-image from a source frame (vision tower + image prefix + source-conditioned decoder). */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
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
// image-to-image prefix: chat head (4) + visual tokens + <|vision_end|> + instruction (<= 128) + tail (9)
constexpr int kJevVisTokens = 256;
constexpr int kJevVisDim = 2560;
constexpr int kJevI2IPrefixLen = 4 + kJevVisTokens + 1 + kJevMaxPromptTokens + 9;
constexpr int kJevI2IPositions = kJevI2IPrefixLen + kJevCodes;
constexpr float kJevMaskProb = 0.6f;
constexpr float kJevStateNoise = 0.1f;

// C API task ids; 0 is text-to-image
enum JeverationTask : int
{
  kJevTextToImage = 0,
  kJevAnime,
  kJevGhibli,
  kJevWatercolor,
  kJevColorize,
  kJevHed,
  kJevDepth,
  kJevStyle,
  kJevTaskCount
};

struct JeverationPaths
{
  std::string decide, clip_text, decoder, random_state, tokenizer;
  std::string vision, decide_i2i, source_decoder; // image-to-image, optional
  std::string decide_fp8, decide_i2i_fp8;          // FP8 decide engines, optional
  // decide.engine clip_text.engine decoder.engine random_state.safetensors tokenizer.json
  // vision.engine decide_i2i.engine source_decoder.engine decide_fp8.engine decide_i2i_fp8.engine in dir
  static JeverationPaths from_bundle(const std::string& dir);
};

struct JeverationTokens
{
  int32_t ids[kJevPromptLen];
  int32_t mask[kJevPromptLen];
  int32_t clip[kJevClipLen];
  int prompt_tokens; // after the 128 cut
};

struct JeverationI2ITokens
{
  int32_t ids[kJevI2IPrefixLen];  // left padded; 0 at the visual-token slots
  int32_t mask[kJevI2IPrefixLen];
  int32_t image_pos[kJevI2IPrefixLen]; // visual token index, -1 elsewhere
  int32_t positions[3 * kJevI2IPositions]; // rotary (t, h, w), prefix then decision tokens
  int32_t clip[kJevClipLen];               // the decoder's text
  int32_t decoder_task;
  int instruction_tokens; // after the 128 cut
};

// pipeline.i2i_texts: (the generator's instruction, the decoder's text)
std::pair<std::string, std::string>
jeveration_i2i_texts(int task, const std::string& caption, int wording);

class JeverationPipeline
{
public:
  explicit JeverationPipeline(const JeverationPaths& paths);
  ~JeverationPipeline();
  JeverationPipeline(const JeverationPipeline&) = delete;
  JeverationPipeline& operator=(const JeverationPipeline&) = delete;

  JeverationTokens tokenize(const std::string& prompt) const;
  JeverationI2ITokens tokenize_i2i(int task, const std::string& caption, int wording) const;

  bool has_i2i_files() const;
  // decide_fp8.engine, and decide_i2i_fp8.engine when the bundle has image-to-image
  bool has_fp8_files() const;
  // Selects the decide engines' precision; unloads them, the next load_t2i / load_i2i loads the new ones.
  // The text-to-image decide engine is not loaded by the constructor.
  void set_fp8(bool on);
  bool fp8() const { return fp8_; }
  // Loads vision / decide_i2i / source_decoder (no-op when loaded); throws when the bundle lacks
  // them. Out of device memory: drops the text-to-image decide engine and retries, and vice versa.
  void load_i2i();
  void load_t2i();

  // Each enqueues on `stream`; the device buffers below are fixed for the pipeline's lifetime.
  void upload_tokens(const JeverationTokens& t, cudaStream_t stream); // ids/mask/clip ids
  void encode_text(cudaStream_t stream);                               // clip ids -> text_guidance
  void set_params(uint64_t seed, float temperature, cudaStream_t stream);
  void random_state(cudaStream_t stream);                              // -> state, t
  void decide(cudaStream_t stream);                                    // ids, mask, state, t -> logits
  void sample(const float* uniform, cudaStream_t stream);              // logits -> codes
  void decode(cudaStream_t stream);                                    // codes, text_guidance -> image
  void to_rgba(cudaStream_t stream);                                   // image -> rgba

  // image-to-image
  void upload_i2i_tokens(const JeverationI2ITokens& t, cudaStream_t stream); // + clip ids, task
  // any-size RGBA8 (host or device, row pitch in bytes) -> the 512x512 source
  void set_source(const void* rgba, int W, int H, size_t pitch, bool on_device, cudaStream_t stream);
  void source_to_unit(cudaStream_t stream); // -> source [0,1], grey for colorize
  void vision(cudaStream_t stream);         // source -> vis
  void decide_i2i(cudaStream_t stream);     // i2i ids, mask, image_pos, vis, positions, state, t -> logits
  void decode_source(cudaStream_t stream);  // codes, text_guidance, source, task -> image

  // random_state -> decide -> sample -> decode -> to_rgba, as a CUDA graph when use_graph.
  void frame(bool use_graph, cudaStream_t stream);
  // random_state -> source_to_unit -> vision -> decide_i2i -> sample -> decode_source -> to_rgba
  void frame_i2i(bool use_graph, cudaStream_t stream);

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
  int32_t* d_i2i_ids() const { return i2i_ids_; }
  int32_t* d_i2i_mask() const { return i2i_mask_; }
  int32_t* d_image_pos() const { return image_pos_; }
  int32_t* d_positions() const { return positions_; }
  int32_t* d_decoder_task() const { return task_id_; }
  float* d_source() const { return source_; }
  void* d_vis() const { return vis_; } // bf16

private:
  JeverationPaths paths_;
  bool fp8_{};
  std::unique_ptr<JeverationEngine> decide_, clip_, decoder_;
  std::unique_ptr<JeverationEngine> vision_, decide_i2i_, src_decoder_;
  QwenTokenizerHandle* tok_{};
  std::vector<int32_t> head_ids_, tail_ids_, i2i_head_ids_, i2i_mid_ids_;
  int32_t pad_id_{};

  void* activations_{};
  int64_t activation_bytes_{};
  float *mask_emb_{}, *codebook_std_{};
  int32_t *ids_{}, *mask_{}, *clip_ids_{}, *codes_{};
  float *tg_{}, *state_{}, *t_{}, *logits_{}, *image_{};
  unsigned char* rgba_{};
  int32_t *i2i_ids_{}, *i2i_mask_{}, *image_pos_{}, *positions_{}, *task_id_{};
  unsigned char *src_rgba_{}, *src_stage_{};
  size_t src_stage_bytes_{};
  float* source_{};
  void* vis_{};
  JeverationParams* params_{};      // device
  JeverationParams* params_host_{}; // pinned

  struct Graph
  {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    bool failed{};
    void reset();
  };
  Graph graph_t2i_, graph_i2i_;

  static void clip_ids(const std::string& text, int32_t* out);
  void run_frame(cudaStream_t stream);
  void run_frame_i2i(cudaStream_t stream);
  void graphed(Graph& g, bool use_graph, cudaStream_t stream, void (JeverationPipeline::*run)(cudaStream_t));
  // grows the shared activation buffer to the loaded engines' largest need and rebinds every context
  void bind_activations();
  void load_decide_t2i();
  void load_i2i_engines();
  void free_all();
};

} // namespace librediffusion
