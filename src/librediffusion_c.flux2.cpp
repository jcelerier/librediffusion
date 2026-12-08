/** FLUX.2-klein C-API implementation (with streaming). */
#include "librediffusion.flux2.hpp"
#include "device_guard.hpp"
#include "librediffusion_c.h"
#include "cuda_error_state.hpp"
#include "create_error.hpp"
#include "kernels.hpp"
#include "qwen_tokenizer_c.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>

using namespace librediffusion;

namespace
{
// RAII scope-guard for the per-call device temporaries in the one-shot (non-streaming) entry points:
// frees every registered buffer on scope exit, including the early-return-via-throw path, so a throw
// from denoise_decode (TRT enqueue failure, etc.) can't leak VRAM. cudaFree(nullptr) is a no-op.
struct CudaFreeGuard
{
  std::vector<void*> ptrs;
  void* add(void* p) { ptrs.push_back(p); return p; }
  ~CudaFreeGuard() { for(void* p : ptrs) cudaFree(p); }
  CudaFreeGuard() = default;
  CudaFreeGuard(const CudaFreeGuard&) = delete;
  CudaFreeGuard& operator=(const CudaFreeGuard&) = delete;
};

void check_cuda(cudaError_t e)
{
  if(e == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}

struct librediffusion_flux2
{
  std::unique_ptr<Flux2Pipeline> pipe;
  int device{0};
};

extern "C" {

librediffusion_flux2_handle librediffusion_flux2_create(
    const char* transformer_engine, const char* qwen_engine, const char* vae_decoder_engine,
    const char* vae_encoder_engine, int device)
{
  const int dev = resolve_device(device);
  if(dev < 0)
  {
    fprintf(stderr, "flux2_create: device %d is not a valid CUDA device ordinal\n", device);
    set_create_error(LIBREDIFFUSION_ERROR_INVALID_ARGUMENT);
    return nullptr;
  }
  try
  {
    DeviceGuard guard{dev};
    Flux2EnginePaths p;
    p.transformer = transformer_engine ? transformer_engine : "";
    p.qwen = qwen_engine ? qwen_engine : "";
    p.vae_decoder = vae_decoder_engine ? vae_decoder_engine : "";
    p.vae_encoder = vae_encoder_engine ? vae_encoder_engine : "";
    auto h = std::make_unique<librediffusion_flux2>();
    h->device = dev;
    h->pipe = std::make_unique<Flux2Pipeline>(p);
    set_create_error(LIBREDIFFUSION_SUCCESS);
    return h.release();
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "flux2_create failed: %s\n", e.what());
    set_create_error(e);
    return nullptr;
  }
}

void librediffusion_flux2_destroy(librediffusion_flux2_handle h)
{
  if(!h)
    return;
  DeviceGuard guard{h->device};
  delete h;
}

int librediffusion_flux2_text_width(librediffusion_flux2_handle h)
{
  return h ? h->pipe->text_width() : 0;
}

librediffusion_error_t librediffusion_flux2_encode_text(
    librediffusion_flux2_handle h, const void* input_ids, const void* attention_mask, void* ehs_out,
    int Lt)
{
  if(!h || !h->pipe) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  DeviceGuard guard{h->device};
  try
  {
    h->pipe->encode_text(
        (const int64_t*)input_ids, (const int64_t*)attention_mask, (__nv_bfloat16*)ehs_out, Lt, 0);
    cudaStreamSynchronize(0);
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "flux2_encode_text failed: %s\n", e.what());
    return LIBREDIFFUSION_ERROR_INTERNAL;
  }
}

librediffusion_error_t librediffusion_flux2_txt2img(
    librediffusion_flux2_handle h, const void* init_noise, const void* ehs, const void* bn_mean,
    const void* bn_std, int Th, int Tw, int Lt, int num_steps,
    unsigned char* rgba_host, float* out_final_latent_host)
{
  if(!h || !h->pipe) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  DeviceGuard guard{h->device};
  try
  {
    const int Lp = Th * Tw;
    const int H = Th * 2 * 8, W = Tw * 2 * 8;
    cudaStream_t stream = 0;

    CudaFreeGuard g;
    // build ids on device
    float *img_ids = nullptr, *txt_ids = nullptr;
    cudaMalloc(&img_ids, (long)Lp * 4 * sizeof(float)); g.add(img_ids);
    cudaMalloc(&txt_ids, (long)Lt * 4 * sizeof(float)); g.add(txt_ids);
    launch_klein_img_ids(img_ids, Th, Tw, stream);
    launch_klein_txt_ids(txt_ids, Lt, stream);

    unsigned char* rgba_dev = nullptr;
    cudaMalloc(&rgba_dev, (long)H * W * 4); g.add(rgba_dev);
    __nv_bfloat16* final_lat = nullptr;
    if(out_final_latent_host)
    {
      cudaMalloc(&final_lat, (long)Lp * 128 * sizeof(__nv_bfloat16)); g.add(final_lat);
    }

    h->pipe->denoise_decode(
        (const __nv_bfloat16*)init_noise, (const __nv_bfloat16*)ehs, img_ids, txt_ids,
        (const float*)bn_mean, (const float*)bn_std, Lp, Lt, Th, Tw, num_steps,
        rgba_dev, final_lat, stream);

    cudaMemcpy(rgba_host, rgba_dev, (long)H * W * 4, cudaMemcpyDeviceToHost);
    if(out_final_latent_host && final_lat)
    {
      // bf16 -> fp32 on device, then copy
      float* f32 = nullptr;
      cudaMalloc(&f32, (long)Lp * 128 * sizeof(float)); g.add(f32);
      launch_klein_bf16_to_fp32(final_lat, f32, (long)Lp * 128, stream);
      cudaStreamSynchronize(stream);
      cudaMemcpy(out_final_latent_host, f32, (long)Lp * 128 * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "flux2_txt2img failed: %s\n", e.what());
    return LIBREDIFFUSION_ERROR_INTERNAL;
  }
}

librediffusion_error_t librediffusion_flux2_txt2img_ref(
    librediffusion_flux2_handle h, const void* init_noise, const void* ref_tokens, const void* ehs,
    const void* ref_ids, const void* bn_mean, const void* bn_std, int Th, int Tw, int Lt,
    int num_steps, unsigned char* rgba_host, float* out_final_latent_host)
{
  if(!h || !h->pipe) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  DeviceGuard guard{h->device};
  try
  {
    const int Lp = Th * Tw;
    const int H = Th * 2 * 8, W = Tw * 2 * 8;
    cudaStream_t stream = 0;

    CudaFreeGuard g;
    float *img_ids = nullptr, *txt_ids = nullptr;
    cudaMalloc(&img_ids, (long)Lp * 4 * sizeof(float)); g.add(img_ids);
    cudaMalloc(&txt_ids, (long)Lt * 4 * sizeof(float)); g.add(txt_ids);
    launch_klein_img_ids(img_ids, Th, Tw, stream);
    launch_klein_txt_ids(txt_ids, Lt, stream);

    unsigned char* rgba_dev = nullptr;
    cudaMalloc(&rgba_dev, (long)H * W * 4); g.add(rgba_dev);
    __nv_bfloat16* final_lat = nullptr;
    if(out_final_latent_host)
    {
      cudaMalloc(&final_lat, (long)Lp * 128 * sizeof(__nv_bfloat16)); g.add(final_lat);
    }

    h->pipe->denoise_decode_ref(
        (const __nv_bfloat16*)init_noise, (const __nv_bfloat16*)ref_tokens, (const __nv_bfloat16*)ehs,
        img_ids, (const float*)ref_ids, txt_ids, (const float*)bn_mean, (const float*)bn_std,
        Lp, Lt, Th, Tw, num_steps, rgba_dev, final_lat, stream);

    cudaMemcpy(rgba_host, rgba_dev, (long)H * W * 4, cudaMemcpyDeviceToHost);
    if(out_final_latent_host && final_lat)
    {
      float* f32 = nullptr;
      cudaMalloc(&f32, (long)Lp * 128 * sizeof(float)); g.add(f32);
      launch_klein_bf16_to_fp32(final_lat, f32, (long)Lp * 128, stream);
      cudaStreamSynchronize(stream);
      cudaMemcpy(out_final_latent_host, f32, (long)Lp * 128 * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "flux2_txt2img_ref failed: %s\n", e.what());
    return LIBREDIFFUSION_ERROR_INTERNAL;
  }
}

} // extern "C"

// ===================== streaming =====================

struct librediffusion_flux2_stream
{
  std::unique_ptr<Flux2Pipeline> pipe;
  static constexpr int Lt = 512;
  int Th = 36, Tw = 20, num_steps = 2;
  unsigned long long seed = 52ull;

  // Owned NON-default CUDA stream. Using stream 0 (the legacy default) implicitly serializes against
  // EVERY other stream device-wide, so klein diffusion would block the render thread's RIFE stream.
  // A dedicated non-blocking stream lets diffusion overlap with foreground interpolation/IO.
  cudaStream_t stream = nullptr;

  // device buffers held resident for the streaming loop
  float* bn_mean = nullptr;     // [128] fp32
  float* bn_std = nullptr;      // [128] fp32
  float* img_ids = nullptr;     // [Lp,4] fp32  (noisy-latent ids, fixed)
  float* txt_ids = nullptr;     // [Lt,4] fp32  (fixed)
  __nv_bfloat16* init_noise = nullptr;   // [Lp,128] bf16 fixed-seed pure noise
  struct Prompt
  {
    __nv_bfloat16* ehs{};   // [Lt, pipe->text_width()] bf16; negative allocated only for CFG
    std::string text;
    bool valid{};
  };
  Prompt positive, negative;
  int64_t* token_inputs{}; // [2,Lt] ids followed by mask; reused for both prompts
  float guidance_scale{1.f};
  // per-frame reference scratch
  __nv_bfloat16* ref_tokens = nullptr;   // [Lp,128] bf16
  float* ref_ids = nullptr;              // [Lp,4] fp32
  unsigned char* in_rgba_dev = nullptr;  // [H*W*4]
  unsigned char* out_rgba_dev = nullptr; // [H*W*4]

  bool have_reference = false;  // ref_tokens/ref_ids are valid (set via set_reference)
  float strength = 1.0f;        // img2img strength (1=edit-from-noise; <1 preserves more reference)
  std::vector<float> schedule;  // explicit FlowMatch sigma list (native scale). empty -> num_steps+strength.
  float* mask_dev = nullptr;    // inpaint mask, device [Lp] (1=regenerate, 0=keep)
  bool have_mask = false;       // mask_dev holds a valid inpaint mask
  int device = 0;

  ~librediffusion_flux2_stream()
  {
    cudaFree(bn_mean); cudaFree(bn_std); cudaFree(img_ids); cudaFree(txt_ids);
    cudaFree(init_noise); cudaFree(ref_tokens); cudaFree(ref_ids); cudaFree(mask_dev);
    cudaFree(in_rgba_dev); cudaFree(out_rgba_dev);
    cudaFree(positive.ehs); cudaFree(negative.ehs); cudaFree(token_inputs);
    if(stream) cudaStreamDestroy(stream);
  }

  int encode_prompt(Prompt& cache, const char* text)
  {
    if(cache.valid && cache.text == text) return 0;
    DeviceGuard guard{device};
    cache.valid = false;
    int64_t inputs[2 * Lt];
    const int n = qwen_tokenizer_encode_chat(text, Lt, inputs, inputs + Lt);
    if(n < 0) throw std::runtime_error("failed to tokenize Klein prompt");
    if(!cache.ehs)
      check_cuda(cudaMalloc(&cache.ehs, size_t(Lt) * pipe->text_width() * sizeof(*cache.ehs)));
    check_cuda(cudaMemcpyAsync(token_inputs, inputs, sizeof(inputs), cudaMemcpyHostToDevice, stream));
    pipe->encode_text(token_inputs, token_inputs + Lt, cache.ehs, Lt, stream);
    check_cuda(cudaStreamSynchronize(stream));
    cache.text = text;
    cache.valid = true;
    return n;
  }
};

extern "C" {

librediffusion_flux2_stream_handle librediffusion_flux2_stream_create(
    const char* transformer_engine, const char* qwen_engine, const char* vae_decoder_engine,
    const char* vae_encoder_engine, const char* tokenizer_json, int Th, int Tw,
    unsigned long long seed, int device)
{
  const int dev = resolve_device(device);
  if(dev < 0)
  {
    fprintf(stderr, "flux2_stream_create: device %d is not a valid CUDA device ordinal\n", device);
    set_create_error(LIBREDIFFUSION_ERROR_INVALID_ARGUMENT);
    return nullptr;
  }
  try
  {
    DeviceGuard guard{dev};
    if(Th <= 0 || Tw <= 0)
      throw std::runtime_error(
          "klein token grid must be positive (got Th=" + std::to_string(Th) + ", Tw="
          + std::to_string(Tw) + ")");
    if(!vae_encoder_engine || !vae_encoder_engine[0])
      throw std::runtime_error("stream needs a vae_encoder engine (reference path)");
    if(!tokenizer_json || qwen_tokenizer_load(tokenizer_json) != 0)
      throw std::runtime_error("failed to load qwen tokenizer.json");

    Flux2EnginePaths p;
    p.transformer = transformer_engine ? transformer_engine : "";
    p.qwen = qwen_engine ? qwen_engine : "";
    p.vae_decoder = vae_decoder_engine ? vae_decoder_engine : "";
    p.vae_encoder = vae_encoder_engine;

    auto s = std::make_unique<librediffusion_flux2_stream>();
    s->device = dev;
    s->pipe = std::make_unique<Flux2Pipeline>(p);
    s->Th = Th; s->Tw = Tw; s->seed = seed;
    // LOW-priority non-blocking stream: background diffusion yields GPU scheduling to the render
    // thread's high-priority RIFE stream (see librediffusion.rife.cpp). Non-blocking so it never
    // serializes against other streams the way the default stream 0 does.
    {
      int lo = 0, hi = 0;
      cudaDeviceGetStreamPriorityRange(&lo, &hi); // lo = numerically-largest (lowest) priority
      if(cudaStreamCreateWithPriority(&s->stream, cudaStreamNonBlocking, lo) != cudaSuccess)
        check_cuda(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
    }
    const int Lp = Th * Tw;
    const int H = Th * 2 * 8, W = Tw * 2 * 8;

    check_cuda(cudaMalloc(&s->bn_mean, 128 * sizeof(float)));
    check_cuda(cudaMalloc(&s->bn_std, 128 * sizeof(float)));
    check_cuda(cudaMalloc(&s->img_ids, (long)Lp * 4 * sizeof(float)));
    check_cuda(cudaMalloc(&s->txt_ids, (long)s->Lt * 4 * sizeof(float)));
    check_cuda(cudaMalloc(&s->init_noise, (long)Lp * 128 * sizeof(__nv_bfloat16)));
    check_cuda(cudaMalloc(&s->token_inputs, 2 * s->Lt * sizeof(int64_t)));
    check_cuda(cudaMalloc(&s->ref_tokens, (long)Lp * 128 * sizeof(__nv_bfloat16)));
    check_cuda(cudaMalloc(&s->ref_ids, (long)Lp * 4 * sizeof(float)));
    check_cuda(cudaMalloc(&s->in_rgba_dev, (long)H * W * 4));
    check_cuda(cudaMalloc(&s->out_rgba_dev, (long)H * W * 4));
    check_cuda(cudaMalloc(&s->mask_dev, (long)Lp * sizeof(float)));

    // fixed ids + fixed-seed pure noise (built once; never reseeded per frame)
    launch_klein_img_ids(s->img_ids, Th, Tw, s->stream);
    launch_klein_txt_ids(s->txt_ids, s->Lt, s->stream);
    launch_klein_randn_bf16(s->init_noise, s->seed, (long)Lp * 128, s->stream);
    check_cuda(cudaStreamSynchronize(s->stream));
    set_create_error(LIBREDIFFUSION_SUCCESS);
    return s.release();
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "flux2_stream_create failed: %s\n", e.what());
    set_create_error(e);
    return nullptr;
  }
}

void librediffusion_flux2_stream_destroy(librediffusion_flux2_stream_handle s)
{
  if(!s)
    return;
  DeviceGuard guard{s->device};
  delete s;
}

librediffusion_error_t
librediffusion_flux2_stream_set_steps(librediffusion_flux2_stream_handle s, int num_steps)
{
  if(!s)
    return LIBREDIFFUSION_ERROR_NOT_INITIALIZED;
  if(num_steps <= 0)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  s->num_steps = num_steps;
  return LIBREDIFFUSION_SUCCESS;
}

void librediffusion_flux2_stream_set_strength(librediffusion_flux2_stream_handle s, float strength)
{
  if(s) s->strength = strength < 0.f ? 0.f : (strength > 1.f ? 1.f : strength);
}

void librediffusion_flux2_stream_set_mask(
    librediffusion_flux2_stream_handle s, const unsigned char* mask_rgba, int H, int W)
{
  if(!s) return;
  if(!mask_rgba || H <= 0 || W <= 0) { s->have_mask = false; return; }
  const int Th = s->Th, Tw = s->Tw, Lp = Th * Tw;
  // Area-average the host RGBA mask [H,W] down to one value per token (the Th x Tw token grid). White
  // (high luminance) = regenerate (mask=1), black = keep. Off the hot path (only when the mask changes).
  std::vector<float> m((size_t)Lp, 0.f);
  for(int ty = 0; ty < Th; ++ty)
    for(int tx = 0; tx < Tw; ++tx)
    {
      const int y0 = ty * H / Th, y1 = (ty + 1) * H / Th;
      const int x0 = tx * W / Tw, x1 = (tx + 1) * W / Tw;
      double acc = 0.0; long cnt = 0;
      for(int y = y0; y < y1; ++y)
        for(int x = x0; x < x1; ++x)
        {
          const unsigned char* px = mask_rgba + ((long)y * W + x) * 4;
          acc += (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]) / 255.0;  // luminance 0..1
          ++cnt;
        }
      m[(size_t)ty * Tw + tx] = cnt ? (float)(acc / cnt) : 0.f;
    }
  cudaMemcpy(s->mask_dev, m.data(), (size_t)Lp * sizeof(float), cudaMemcpyHostToDevice);
  s->have_mask = true;
}

void librediffusion_flux2_stream_set_schedule(
    librediffusion_flux2_stream_handle s, const float* sigmas, int n)
{
  if(!s) return;
  s->schedule.clear();
  // sigmas are the FlowMatch native scale (high->low, in [0,1]); clamp + keep verbatim. n<=0 clears
  // it -> fall back to set_steps/set_strength.
  for(int i = 0; i < n && sigmas; ++i)
  {
    float v = sigmas[i];
    s->schedule.push_back(v < 0.f ? 0.f : (v > 1.f ? 1.f : v));
  }
}

/* Caller sets the bn buffers (model VAE batch-norm) once after create. host fp32 [128] each. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_bn(
    librediffusion_flux2_stream_handle s, const float* bn_mean_host, const float* bn_std_host)
{
  if(!s || !bn_mean_host || !bn_std_host) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  DeviceGuard guard{s->device};
  cudaMemcpy(s->bn_mean, bn_mean_host, 128 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(s->bn_std, bn_std_host, 128 * sizeof(float), cudaMemcpyHostToDevice);
  return LIBREDIFFUSION_SUCCESS;
}

int librediffusion_flux2_stream_set_prompt(librediffusion_flux2_stream_handle s, const char* prompt)
{
  if(!s || !prompt) return -1;
  try
  {
    return s->encode_prompt(s->positive, prompt);
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "stream_set_prompt failed: %s\n", e.what());
    return -1;
  }
}

librediffusion_error_t librediffusion_flux2_stream_set_guidance(
    librediffusion_flux2_stream_handle s, float guidance_scale, const char* negative_prompt)
{
  if(!s || !std::isfinite(guidance_scale) || guidance_scale < 1.f)
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  try
  {
    if(guidance_scale > 1.f)
    {
      s->encode_prompt(s->negative, negative_prompt ? negative_prompt : "");
    }
    s->guidance_scale = guidance_scale;
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "stream_set_guidance failed: %s\n", e.what());
    return dynamic_cast<const std::bad_alloc*>(&e) ? LIBREDIFFUSION_ERROR_OUT_OF_MEMORY
                                                   : LIBREDIFFUSION_ERROR_INTERNAL;
  }
}

/* VAE-encode a reference frame -> cached ref_tokens/ref_ids. Call ONLY when the reference
 * image changed (the node hashes it); then run frames via flux2_stream_frame_cached, which
 * skips this (expensive) VAE-encoder pass. */
librediffusion_error_t librediffusion_flux2_stream_set_reference(
    librediffusion_flux2_stream_handle s, const unsigned char* input_rgba)
{
  if(!s || !input_rgba) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  DeviceGuard guard{s->device};
  try
  {
    const int Th = s->Th, Tw = s->Tw;
    const int H = Th * 2 * 8, W = Tw * 2 * 8;
    cudaStream_t stream = s->stream;
    s->have_reference = false;
    check_cuda(cudaMemcpyAsync(s->in_rgba_dev, input_rgba, (long)H * W * 4, cudaMemcpyHostToDevice, stream));
    // VAE-encode reference frame -> reference tokens + reference ids (T offset = 10 for image 0)
    s->pipe->encode_reference(
        s->in_rgba_dev, s->bn_mean, s->bn_std, Th, Tw, 10.0f, s->ref_tokens, s->ref_ids, stream);
    s->have_reference = true;
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "stream_set_reference failed: %s\n", e.what());
    return LIBREDIFFUSION_ERROR_INTERNAL;
  }
}

/* Run one frame using the CACHED reference (set via set_reference). No VAE-encode here. */
librediffusion_error_t librediffusion_flux2_stream_frame_cached(
    librediffusion_flux2_stream_handle s, unsigned char* output_rgba)
{
  if(!s || !output_rgba) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  DeviceGuard guard{s->device};
  if(!s->positive.valid || !s->have_reference || (s->guidance_scale > 1.f && !s->negative.valid))
    return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  try
  {
    const int Th = s->Th, Tw = s->Tw, Lp = Th * Tw;
    const int H = Th * 2 * 8, W = Tw * 2 * 8;
    cudaStream_t stream = s->stream;
    // denoise from fixed-seed pure noise + cached encoder embeds + CACHED reference tokens
    s->pipe->denoise_decode_ref(
        s->init_noise, s->ref_tokens, s->positive.ehs, s->img_ids, s->ref_ids, s->txt_ids,
        s->bn_mean, s->bn_std, Lp, s->Lt, Th, Tw, s->num_steps, s->out_rgba_dev, nullptr, stream,
        s->strength, s->schedule.empty() ? nullptr : s->schedule.data(), (int)s->schedule.size(),
        s->have_mask ? s->mask_dev : nullptr,
        s->guidance_scale > 1.f ? s->negative.ehs : nullptr, s->guidance_scale);
    // out_rgba_dev is produced on s->stream (non-blocking). The D->H copy must wait for it: async
    // on the SAME stream + sync that stream (a default-stream cudaMemcpy would NOT order against a
    // non-blocking stream -> stale read).
    check_cuda(cudaMemcpyAsync(output_rgba, s->out_rgba_dev, (long)H * W * 4, cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));
    return LIBREDIFFUSION_SUCCESS;
  }
  catch(const std::exception& e)
  {
    librediffusion::drain_cuda_error();
    fprintf(stderr, "stream_frame_cached failed: %s\n", e.what());
    return LIBREDIFFUSION_ERROR_INTERNAL;
  }
}

librediffusion_error_t librediffusion_flux2_stream_frame(
    librediffusion_flux2_stream_handle s, const unsigned char* input_rgba,
    unsigned char* output_rgba)
{
  if(!s || !input_rgba || !output_rgba) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  if(!s->positive.valid) return LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
  auto err = librediffusion_flux2_stream_set_reference(s, input_rgba);
  return err == LIBREDIFFUSION_SUCCESS ? librediffusion_flux2_stream_frame_cached(s, output_rgba) : err;
}

void librediffusion_flux2_stream_dims(librediffusion_flux2_stream_handle s, int* H, int* W)
{
  if(!s) return;
  if(H) *H = s->Th * 2 * 8;
  if(W) *W = s->Tw * 2 * 8;
}

} // extern "C"
