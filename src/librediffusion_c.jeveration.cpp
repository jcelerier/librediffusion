/** Jeveration C-API: text-to-image and image-to-image. */
#include "bundle_manifest.hpp"
#include "create_error.hpp"
#include "cuda_error_state.hpp"
#include "device_guard.hpp"
#include "librediffusion.jeveration.hpp"
#include "librediffusion_c.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace librediffusion;

struct librediffusion_jeveration
{
  std::unique_ptr<JeverationPipeline> pipe;
  int device{};
  cudaStream_t stream{};

  std::string prompt;
  bool have_prompt{};  // set_prompt was called (the caption of hed / depth)
  bool tokens_ready{}; // the device token buffers and text guidance match (task, wording, prompt)
  int task{};
  int wording{};
  bool have_source{};
  unsigned long long seed{1};
  unsigned long long frame{};
  bool advance{};
  float temperature{1.f};
  bool graph{true};
  std::string error;

  ~librediffusion_jeveration()
  {
    // every call syncs its stream before returning; the pipeline's cudaFree waits for the device
    pipe.reset();
    if(stream)
      cudaStreamDestroy(stream);
  }
};

namespace
{
constexpr size_t kRgbaBytes = (size_t)kJevImageSize * kJevImageSize * 4;

librediffusion_error_t run(librediffusion_jeveration_handle h, const char* what, auto&& f)
{
  try
  {
    DeviceGuard guard{h->device};
    f();
    h->error.clear();
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::invalid_argument& e)
  {
    h->error = std::string(what) + ": " + e.what();
    fprintf(stderr, "jeveration %s\n", h->error.c_str());
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    h->error = std::string(what) + ": " + e.what();
    fprintf(stderr, "jeveration %s\n", h->error.c_str());
    return dynamic_cast<const std::bad_alloc*>(&e) ? LIBREDIFFUSION_ERROR_OUT_OF_MEMORY
                                                   : LIBREDIFFUSION_ERROR_CUDA_ERROR;
  }
}

// ready to generate: a prompt for text-to-image, a source for image-to-image
bool can_generate(librediffusion_jeveration_handle h)
{
  if((h->task == kJevTextToImage || h->task == kJevStyle) && !h->have_prompt)
  {
    h->error = "generate: no prompt set";
    return false;
  }
  if(h->task != kJevTextToImage && !h->have_source)
  {
    h->error = "generate: no source image set";
    return false;
  }
  return true;
}

uint16_t to_bf16(float f)
{
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if((u & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

float from_bf16(uint16_t b)
{
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void sync(librediffusion_jeveration_handle h)
{
  if(cudaError_t e = cudaStreamSynchronize(h->stream); e != cudaSuccess)
    throw std::runtime_error(std::string("stream: ") + cudaGetErrorString(e));
}

void copy_out(void* dst, const void* src, size_t bytes, librediffusion_jeveration_handle h)
{
  if(dst)
    if(cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, h->stream); e != cudaSuccess)
      throw std::runtime_error(std::string("copy: ") + cudaGetErrorString(e));
}

uint64_t splitmix64(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// tokens + text guidance of the current (task, wording, prompt); returns the token count
int refresh_tokens(librediffusion_jeveration_handle h)
{
  h->tokens_ready = false;
  int n = 0;
  if(h->task == kJevTextToImage)
  {
    if(!h->have_prompt)
      return 0;
    const auto t = h->pipe->tokenize(h->prompt);
    h->pipe->upload_tokens(t, h->stream);
    n = t.prompt_tokens;
  }
  else
  {
    const auto t = h->pipe->tokenize_i2i(h->task, h->have_prompt ? h->prompt : std::string{}, h->wording);
    h->pipe->upload_i2i_tokens(t, h->stream);
    n = t.instruction_tokens;
  }
  h->pipe->encode_text(h->stream);
  sync(h);
  h->tokens_ready = true;
  return n;
}

void generate_to(librediffusion_jeveration_handle h, void* dst)
{
  if(!h->tokens_ready)
    refresh_tokens(h);
  h->pipe->set_params(splitmix64(h->seed ^ splitmix64(h->frame)), h->temperature, h->stream);
  if(h->task == kJevTextToImage)
    h->pipe->frame(h->graph, h->stream);
  else
    h->pipe->frame_i2i(h->graph, h->stream);
  copy_out(dst, h->pipe->d_rgba(), kRgbaBytes, h);
  sync(h);
  if(h->advance)
    ++h->frame;
}
}

extern "C" {

librediffusion_jeveration_handle
librediffusion_jeveration_create(const char* bundle_dir, int device)
{
  const int dev = resolve_device(device);
  if(dev < 0 || !bundle_dir)
  {
    set_create_error(LIBREDIFFUSION_ERROR_INVALID_ARGUMENT);
    return nullptr;
  }
  try
  {
    DeviceGuard guard{dev};
    const std::string dir = bundle_dir;
    if(const auto type = bundle_string(dir, "model_type"); type && *type != "jeveration")
    {
      fprintf(stderr, "jeveration_create: %s is a '%s' bundle\n", bundle_dir, type->c_str());
      set_create_error(LIBREDIFFUSION_ERROR_INVALID_ARGUMENT);
      return nullptr;
    }
    auto h = std::make_unique<librediffusion_jeveration>();
    h->device = dev;
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if(cudaStreamCreateWithPriority(&h->stream, cudaStreamNonBlocking, lo) != cudaSuccess)
      if(cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("cannot create a CUDA stream");
    h->pipe = std::make_unique<JeverationPipeline>(JeverationPaths::from_bundle(dir));
    set_create_error(LIBREDIFFUSION_SUCCESS);
    return h.release();
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "jeveration_create failed: %s\n", e.what());
    set_create_error(e);
    return nullptr;
  }
}

void librediffusion_jeveration_destroy(librediffusion_jeveration_handle h)
{
  if(!h)
    return;
  DeviceGuard guard{h->device};
  delete h;
}

const char* librediffusion_jeveration_last_error(librediffusion_jeveration_handle h)
{
  return h ? h->error.c_str() : "";
}

int librediffusion_jeveration_set_prompt(librediffusion_jeveration_handle h, const char* prompt)
{
  if(!h || !prompt)
    return -1;
  if(h->have_prompt && h->prompt == prompt && h->tokens_ready)
    return 0;
  h->prompt = prompt;
  h->have_prompt = true;
  // anime / ghibli / watercolor and colorize read fixed instructions
  if(h->task != kJevTextToImage && h->task != kJevHed && h->task != kJevDepth && h->task != kJevStyle
     && h->tokens_ready)
    return 0;
  int n = -1;
  const auto err = run(h, "set_prompt", [&] { n = refresh_tokens(h); });
  if(err != LIBREDIFFUSION_SUCCESS)
  {
    if(h->task == kJevTextToImage || h->task == kJevStyle)
      h->have_prompt = false;
    return -1;
  }
  return n;
}

void librediffusion_jeveration_set_seed(librediffusion_jeveration_handle h, unsigned long long seed)
{
  if(h)
  {
    h->seed = seed;
    h->frame = 0;
  }
}

void librediffusion_jeveration_set_seed_mode(librediffusion_jeveration_handle h, int advance)
{
  if(h)
    h->advance = advance != 0;
}

librediffusion_error_t
librediffusion_jeveration_set_temperature(librediffusion_jeveration_handle h, float temperature)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!(temperature >= 0.f) || temperature > 100.f)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->temperature = temperature;
  return LIBREDIFFUSION_SUCCESS;
}

void librediffusion_jeveration_set_cuda_graph(librediffusion_jeveration_handle h, int enabled)
{
  if(h)
    h->graph = enabled != 0;
}

void librediffusion_jeveration_dims(librediffusion_jeveration_handle h, int* H, int* W)
{
  if(H)
    *H = h ? kJevImageSize : 0;
  if(W)
    *W = h ? kJevImageSize : 0;
}

librediffusion_error_t
librediffusion_jeveration_set_task(librediffusion_jeveration_handle h, int task, int wording)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(task < 0 || task >= kJevTaskCount || wording < 0 || wording > 2)
  {
    h->error = "set_task: unknown task or wording";
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  }
  if(task == h->task && wording == h->wording && h->tokens_ready)
    return LIBREDIFFUSION_SUCCESS;
  if(task != kJevTextToImage && !h->pipe->has_i2i_files())
  {
    h->error = "set_task: this bundle has no image-to-image engines (vision.engine, decide_i2i.engine, "
               "source_decoder.engine); rebuild it with train-lora.py --type jeveration";
    fprintf(stderr, "jeveration %s\n", h->error.c_str());
    return LIBREDIFFUSION_ERROR_FILE_NOT_FOUND;
  }
  return run(h, "set_task", [&] {
    if(task == kJevTextToImage)
      h->pipe->load_t2i();
    else
      h->pipe->load_i2i();
    h->task = task;
    h->wording = wording;
    refresh_tokens(h);
  });
}

librediffusion_error_t librediffusion_jeveration_set_fp8(librediffusion_jeveration_handle h, int enabled)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  const bool on = enabled != 0;
  if(on == h->pipe->fp8())
    return LIBREDIFFUSION_SUCCESS;
  if(on && !h->pipe->has_fp8_files())
  {
    h->error = "set_fp8: this bundle has no FP8 decide engines (decide_fp8.engine, decide_i2i_fp8.engine); "
               "rebuild it with train-lora.py --type jeveration --fp8";
    fprintf(stderr, "jeveration %s\n", h->error.c_str());
    return LIBREDIFFUSION_ERROR_FILE_NOT_FOUND;
  }
  return run(h, "set_fp8", [&] {
    h->pipe->set_fp8(on);
    if(h->task == kJevTextToImage)
      h->pipe->load_t2i();
    else
      h->pipe->load_i2i();
  });
}

int librediffusion_jeveration_get_fp8(librediffusion_jeveration_handle h)
{
  return h && h->pipe->fp8() ? 1 : 0;
}

int librediffusion_jeveration_has_fp8(librediffusion_jeveration_handle h)
{
  return h && h->pipe->has_fp8_files() ? 1 : 0;
}

int librediffusion_jeveration_get_task(librediffusion_jeveration_handle h)
{
  return h ? h->task : -1;
}

int librediffusion_jeveration_has_image_to_image(librediffusion_jeveration_handle h)
{
  return h && h->pipe->has_i2i_files() ? 1 : 0;
}

librediffusion_error_t librediffusion_jeveration_set_source(
    librediffusion_jeveration_handle h, const unsigned char* rgba, int width, int height)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!rgba || width <= 0 || height <= 0)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  return run(h, "set_source", [&] {
    h->have_source = false;
    h->pipe->set_source(rgba, width, height, (size_t)width * 4, false, h->stream);
    sync(h);
    h->have_source = true;
  });
}

librediffusion_error_t librediffusion_jeveration_set_source_dev(
    librediffusion_jeveration_handle h, const void* rgba_dev, int width, int height, size_t pitch)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!rgba_dev || width <= 0 || height <= 0)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  return run(h, "set_source_dev", [&] {
    h->have_source = false;
    h->pipe->set_source(rgba_dev, width, height, pitch ? pitch : (size_t)width * 4, true, h->stream);
    sync(h);
    h->have_source = true;
  });
}

librediffusion_error_t
librediffusion_jeveration_generate(librediffusion_jeveration_handle h, unsigned char* rgba_out)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!rgba_out)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  if(!can_generate(h))
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  return run(h, "generate", [&] { generate_to(h, rgba_out); });
}

librediffusion_error_t
librediffusion_jeveration_generate_dev(librediffusion_jeveration_handle h, void* rgba_dev)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!rgba_dev)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  if(!can_generate(h))
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  return run(h, "generate_dev", [&] { generate_to(h, rgba_dev); });
}

int librediffusion_jeveration_tokenize(
    librediffusion_jeveration_handle h, const char* prompt, int32_t* ids, int32_t* mask,
    int32_t* clip_ids)
{
  if(!h || !prompt)
    return -1;
  int n = -1;
  const auto err = run(h, "tokenize", [&] {
    const auto t = h->pipe->tokenize(prompt);
    if(ids)
      std::memcpy(ids, t.ids, sizeof(t.ids));
    if(mask)
      std::memcpy(mask, t.mask, sizeof(t.mask));
    if(clip_ids)
      std::memcpy(clip_ids, t.clip, sizeof(t.clip));
    n = t.prompt_tokens;
  });
  return err == LIBREDIFFUSION_SUCCESS ? n : -1;
}

librediffusion_error_t librediffusion_jeveration_encode_text(
    librediffusion_jeveration_handle h, const int32_t* clip_ids, float* text_guidance)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!clip_ids || !text_guidance)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->tokens_ready = false;
  return run(h, "encode_text", [&] {
    copy_out(h->pipe->d_clip_ids(), clip_ids, kJevClipLen * 4, h);
    h->pipe->encode_text(h->stream);
    copy_out(text_guidance, h->pipe->d_text_guidance(), (size_t)kJevClipLen * kJevClipDim * 4, h);
    sync(h);
  });
}

librediffusion_error_t librediffusion_jeveration_random_state(
    librediffusion_jeveration_handle h, unsigned long long seed, float* state, float* t)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  return run(h, "random_state", [&] {
    h->pipe->set_params(seed, h->temperature, h->stream);
    h->pipe->random_state(h->stream);
    copy_out(state, h->pipe->d_state(), (size_t)kJevCodes * kJevCodeDim * 4, h);
    copy_out(t, h->pipe->d_t(), 4, h);
    sync(h);
  });
}

librediffusion_error_t librediffusion_jeveration_decide(
    librediffusion_jeveration_handle h, const int32_t* ids, const int32_t* mask, const float* state,
    const float* t, float* logits)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!ids || !mask || !state || !t || !logits)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->tokens_ready = false;
  return run(h, "decide", [&] {
    copy_out(h->pipe->d_ids(), ids, kJevPromptLen * 4, h);
    copy_out(h->pipe->d_mask(), mask, kJevPromptLen * 4, h);
    copy_out(h->pipe->d_state(), state, (size_t)kJevCodes * kJevCodeDim * 4, h);
    copy_out(h->pipe->d_t(), t, 4, h);
    h->pipe->load_t2i();
    h->pipe->decide(h->stream);
    copy_out(logits, h->pipe->d_logits(), (size_t)kJevCodes * kJevVocab * 4, h);
    sync(h);
  });
}

librediffusion_error_t librediffusion_jeveration_sample(
    librediffusion_jeveration_handle h, const float* logits, const float* uniform,
    unsigned long long seed, float temperature, int32_t* codes)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!logits || !codes)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  return run(h, "sample", [&] {
    const size_t n = (size_t)kJevCodes * kJevVocab;
    float* d_u = nullptr;
    if(uniform)
    {
      if(cudaMalloc(&d_u, n * 4) != cudaSuccess)
        throw std::runtime_error("cudaMalloc");
    }
    try
    {
      copy_out(h->pipe->d_logits(), logits, n * 4, h);
      copy_out(d_u, uniform, n * 4, h);
      h->pipe->set_params(seed, temperature, h->stream);
      h->pipe->sample(d_u, h->stream);
      copy_out(codes, h->pipe->d_codes(), kJevCodes * 4, h);
      sync(h);
    }
    catch(...)
    {
      cudaStreamSynchronize(h->stream);
      cudaFree(d_u);
      throw;
    }
    cudaFree(d_u);
  });
}

librediffusion_error_t librediffusion_jeveration_decode(
    librediffusion_jeveration_handle h, const int32_t* codes, const float* text_guidance,
    float* image, unsigned char* rgba_out)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!codes || !text_guidance)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->tokens_ready = false;
  return run(h, "decode", [&] {
    copy_out(h->pipe->d_codes(), codes, kJevCodes * 4, h);
    copy_out(h->pipe->d_text_guidance(), text_guidance, (size_t)kJevClipLen * kJevClipDim * 4, h);
    h->pipe->decode(h->stream);
    h->pipe->to_rgba(h->stream);
    copy_out(image, h->pipe->d_image(), (size_t)3 * kJevImageSize * kJevImageSize * 4, h);
    copy_out(rgba_out, h->pipe->d_rgba(), kRgbaBytes, h);
    sync(h);
  });
}

int librediffusion_jeveration_tokenize_i2i(
    librediffusion_jeveration_handle h, int task, int wording, const char* caption, int32_t* ids,
    int32_t* mask, int32_t* image_pos, int32_t* positions, int32_t* clip_ids, int32_t* decoder_task)
{
  if(!h)
    return -1;
  int n = -1;
  const auto err = run(h, "tokenize_i2i", [&] {
    const auto t = h->pipe->tokenize_i2i(task, caption ? caption : "", wording);
    if(ids)
      std::memcpy(ids, t.ids, sizeof(t.ids));
    if(mask)
      std::memcpy(mask, t.mask, sizeof(t.mask));
    if(image_pos)
      std::memcpy(image_pos, t.image_pos, sizeof(t.image_pos));
    if(positions)
      std::memcpy(positions, t.positions, sizeof(t.positions));
    if(clip_ids)
      std::memcpy(clip_ids, t.clip, sizeof(t.clip));
    if(decoder_task)
      *decoder_task = t.decoder_task;
    n = t.instruction_tokens;
  });
  return err == LIBREDIFFUSION_SUCCESS ? n : -1;
}

librediffusion_error_t librediffusion_jeveration_prepare_source(
    librediffusion_jeveration_handle h, const unsigned char* rgba, int width, int height, int gray,
    float* source)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!rgba || !source || width <= 0 || height <= 0)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->tokens_ready = false;
  h->have_source = false;
  return run(h, "prepare_source", [&] {
    const int32_t task = gray ? 3 : 4;
    copy_out(h->pipe->d_decoder_task(), &task, 4, h);
    h->pipe->set_source(rgba, width, height, (size_t)width * 4, false, h->stream);
    h->pipe->source_to_unit(h->stream);
    copy_out(source, h->pipe->d_source(), (size_t)3 * kJevImageSize * kJevImageSize * 4, h);
    sync(h);
  });
}

librediffusion_error_t
librediffusion_jeveration_vision(librediffusion_jeveration_handle h, const float* source, float* vis)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!source || !vis)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  return run(h, "vision", [&] {
    h->pipe->load_i2i();
    copy_out(h->pipe->d_source(), source, (size_t)3 * kJevImageSize * kJevImageSize * 4, h);
    h->pipe->vision(h->stream);
    std::vector<uint16_t> b((size_t)kJevVisTokens * kJevVisDim);
    copy_out(b.data(), h->pipe->d_vis(), b.size() * 2, h);
    sync(h);
    for(size_t i = 0; i < b.size(); ++i)
      vis[i] = from_bf16(b[i]);
  });
}

librediffusion_error_t librediffusion_jeveration_decide_i2i(
    librediffusion_jeveration_handle h, const int32_t* ids, const int32_t* mask,
    const int32_t* image_pos, const int32_t* positions, const float* vis, const float* state,
    const float* t, float* logits)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!ids || !mask || !image_pos || !positions || !vis || !state || !t || !logits)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->tokens_ready = false;
  return run(h, "decide_i2i", [&] {
    h->pipe->load_i2i();
    std::vector<uint16_t> b((size_t)kJevVisTokens * kJevVisDim);
    for(size_t i = 0; i < b.size(); ++i)
      b[i] = to_bf16(vis[i]);
    copy_out(h->pipe->d_i2i_ids(), ids, kJevI2IPrefixLen * 4, h);
    copy_out(h->pipe->d_i2i_mask(), mask, kJevI2IPrefixLen * 4, h);
    copy_out(h->pipe->d_image_pos(), image_pos, kJevI2IPrefixLen * 4, h);
    copy_out(h->pipe->d_positions(), positions, 3 * kJevI2IPositions * 4, h);
    copy_out(h->pipe->d_vis(), b.data(), b.size() * 2, h);
    copy_out(h->pipe->d_state(), state, (size_t)kJevCodes * kJevCodeDim * 4, h);
    copy_out(h->pipe->d_t(), t, 4, h);
    h->pipe->decide_i2i(h->stream);
    copy_out(logits, h->pipe->d_logits(), (size_t)kJevCodes * kJevVocab * 4, h);
    sync(h);
  });
}

librediffusion_error_t librediffusion_jeveration_decode_source(
    librediffusion_jeveration_handle h, const int32_t* codes, const float* text_guidance,
    const float* source, int decoder_task, float* image, unsigned char* rgba_out)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!codes || !text_guidance || !source || decoder_task < 1 || decoder_task > 4)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  h->tokens_ready = false;
  return run(h, "decode_source", [&] {
    h->pipe->load_i2i();
    const int32_t task = decoder_task;
    copy_out(h->pipe->d_codes(), codes, kJevCodes * 4, h);
    copy_out(h->pipe->d_text_guidance(), text_guidance, (size_t)kJevClipLen * kJevClipDim * 4, h);
    copy_out(h->pipe->d_source(), source, (size_t)3 * kJevImageSize * kJevImageSize * 4, h);
    copy_out(h->pipe->d_decoder_task(), &task, 4, h);
    h->pipe->decode_source(h->stream);
    h->pipe->to_rgba(h->stream);
    copy_out(image, h->pipe->d_image(), (size_t)3 * kJevImageSize * kJevImageSize * 4, h);
    copy_out(rgba_out, h->pipe->d_rgba(), kRgbaBytes, h);
    sync(h);
  });
}

} // extern "C"
