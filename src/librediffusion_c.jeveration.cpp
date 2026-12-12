/** Jeveration text-to-image C-API. */
#include "bundle_manifest.hpp"
#include "create_error.hpp"
#include "cuda_error_state.hpp"
#include "device_guard.hpp"
#include "librediffusion.jeveration.hpp"
#include "librediffusion_c.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

using namespace librediffusion;

struct librediffusion_jeveration
{
  std::unique_ptr<JeverationPipeline> pipe;
  int device{};
  cudaStream_t stream{};

  std::string prompt;
  bool have_prompt{};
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
    return LIBREDIFFUSION_ERROR_CUDA_ERROR;
  }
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

void generate_to(librediffusion_jeveration_handle h, void* dst)
{
  if(!h->have_prompt)
    throw std::runtime_error("no prompt set");
  h->pipe->set_params(splitmix64(h->seed ^ splitmix64(h->frame)), h->temperature, h->stream);
  h->pipe->frame(h->graph, h->stream);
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
  if(h->have_prompt && h->prompt == prompt)
    return 0;
  int n = -1;
  h->have_prompt = false;
  const auto err = run(h, "set_prompt", [&] {
    const auto t = h->pipe->tokenize(prompt);
    h->pipe->upload_tokens(t, h->stream);
    h->pipe->encode_text(h->stream);
    sync(h);
    n = t.prompt_tokens;
  });
  if(err != LIBREDIFFUSION_SUCCESS)
    return -1;
  h->prompt = prompt;
  h->have_prompt = true;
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
librediffusion_jeveration_generate(librediffusion_jeveration_handle h, unsigned char* rgba_out)
{
  if(!h)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(!rgba_out)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  if(!h->have_prompt)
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
  if(!h->have_prompt)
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
  h->have_prompt = false;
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
  h->have_prompt = false;
  return run(h, "decide", [&] {
    copy_out(h->pipe->d_ids(), ids, kJevPromptLen * 4, h);
    copy_out(h->pipe->d_mask(), mask, kJevPromptLen * 4, h);
    copy_out(h->pipe->d_state(), state, (size_t)kJevCodes * kJevCodeDim * 4, h);
    copy_out(h->pipe->d_t(), t, 4, h);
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
  h->have_prompt = false;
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

} // extern "C"
