/**
 * Jeveration kernels: the per-frame random state, Gumbel-max code sampling, image -> RGBA8.
 * RNG: a splitmix64 counter hash of a 64-bit frame seed read from device memory, so a captured CUDA
 * graph picks up new seeds.
 */
#include <cuda_runtime.h>

#include <kernels.hpp>

namespace
{
constexpr int kCodes = 128, kDim = 64, kVocab = 8192;
constexpr unsigned long long kGumbelCounter = 1ull << 32;

// element `counter` of the stream `seed`
__device__ inline unsigned long long splitmix64(unsigned long long x)
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
__device__ inline unsigned long long rand64(unsigned long long seed, unsigned long long counter)
{
  return splitmix64(seed ^ splitmix64(counter));
}
// (0, 1) from 32 bits; 1.0f after rounding for the top few values
__device__ inline float uniform32(unsigned int x)
{
  return ((float)x + 0.5f) * 2.3283064365386963e-10f;
}

// One block of kCodes threads, one per position.
// masked ~ U < rho; code ~ U{0..8191}; state = a*(masked ? mask_emb : codebook_std[code]) + sigma*N(0,1)
__global__ void k_jev_random_state(
    const float* mask_emb, const float* codebook_std, const JeverationParams* p, float rho,
    float sigma, float* state, float* t)
{
  const int i = threadIdx.x;
  const unsigned long long base = (unsigned long long)i << 8;
  const unsigned long long r0 = rand64(p->seed, base);
  const bool masked = uniform32((unsigned int)r0) < rho;
  const unsigned int code = (unsigned int)(r0 >> 32) & (kVocab - 1);
  const float* src = masked ? mask_emb : codebook_std + (size_t)code * kDim;
  const float a = sqrtf(1.f - sigma * sigma);
  float* out = state + (size_t)i * kDim;
  for(int c = 0; c < kDim; c += 2)
  {
    const unsigned long long r = rand64(p->seed, base + 1 + c / 2);
    const float u0 = uniform32((unsigned int)r), u1 = uniform32((unsigned int)(r >> 32));
    const float rad = sqrtf(-2.f * logf(u0));
    float sn, cs;
    sincospif(2.f * u1, &sn, &cs);
    out[c] = a * src[c] + sigma * rad * cs;
    out[c + 1] = a * src[c + 1] + sigma * rad * sn;
  }
  const int n = __syncthreads_count(masked);
  if(i == 0)
    t[0] = (float)n / (float)kCodes;
}

// One block per position: argmax_k(logits/T + g_k). g = -log(E), E = -log1p(-w) ~ Exp(1) with w
// uniform, so the large g (small E) keep full precision. uniform != null: g = -log(-log(u)) in fp64
// from the given noise [kCodes, kVocab] (validation). T == 0: plain argmax.
template <int Threads>
__global__ void k_jev_gumbel(
    const float* logits, const float* uniform, const JeverationParams* p, int* codes)
{
  const int row = blockIdx.x;
  const float* lr = logits + (size_t)row * kVocab;
  const float temp = p->temperature;
  const float inv_t = temp > 0.f ? 1.f / temp : 0.f;
  const unsigned long long seed = p->seed ^ 0x9e3779b97f4a7c15ull;
  float best = -INFINITY;
  int arg = 0;
  for(int k = threadIdx.x; k < kVocab; k += Threads)
  {
    const size_t idx = (size_t)row * kVocab + k;
    float v;
    if(temp <= 0.f)
      v = lr[k];
    else if(uniform)
      v = (float)((double)lr[k] * (double)inv_t - log(-log((double)uniform[idx])));
    else
    {
      const float w = uniform32((unsigned int)(rand64(seed, kGumbelCounter + idx) >> 32)); // w == 1: g = -inf
      v = lr[k] * inv_t - logf(-log1pf(-w));
    }
    if(v > best)
    {
      best = v;
      arg = k;
    }
  }
  __shared__ float sv[Threads];
  __shared__ int si[Threads];
  sv[threadIdx.x] = best;
  si[threadIdx.x] = arg;
  __syncthreads();
  for(int off = Threads / 2; off > 0; off >>= 1)
  {
    if(threadIdx.x < off)
    {
      const float ov = sv[threadIdx.x + off];
      const int oi = si[threadIdx.x + off];
      if(ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x]))
      {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if(threadIdx.x == 0)
    codes[row] = si[0];
}

// fp32 CHW [3,H,W] -> RGBA8, round(clamp(x,0,1)*255) with ties to even (torch.round)
__global__ void k_jev_to_rgba(const float* img, unsigned char* out, int HW)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= HW)
    return;
  uchar4 px;
  float v[3];
  for(int c = 0; c < 3; ++c)
    v[c] = rintf(fminf(fmaxf(img[(size_t)c * HW + i], 0.f), 1.f) * 255.f);
  px.x = (unsigned char)v[0];
  px.y = (unsigned char)v[1];
  px.z = (unsigned char)v[2];
  px.w = 255;
  reinterpret_cast<uchar4*>(out)[i] = px;
}
}

void launch_jeveration_random_state(
    const float* mask_emb, const float* codebook_std, const JeverationParams* params, float rho,
    float sigma, float* state, float* t, void* stream)
{
  k_jev_random_state<<<1, kCodes, 0, (cudaStream_t)stream>>>(
      mask_emb, codebook_std, params, rho, sigma, state, t);
}

void launch_jeveration_gumbel(
    const float* logits, const float* uniform, const JeverationParams* params, int* codes,
    void* stream)
{
  k_jev_gumbel<256><<<kCodes, 256, 0, (cudaStream_t)stream>>>(logits, uniform, params, codes);
}

void launch_jeveration_to_rgba(const float* image, unsigned char* rgba, int H, int W, void* stream)
{
  const int HW = H * W;
  k_jev_to_rgba<<<(HW + 255) / 256, 256, 0, (cudaStream_t)stream>>>(image, rgba, HW);
}
