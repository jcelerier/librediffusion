/**
 * Jeveration image-to-image C++ harness against the goldens of i2i_ref_dump.py (PyTorch reference)
 * and dump_i2i_trt_goldens.py (Python TensorRT).
 *
 * Seams: instruction / caption tokens and the prefix layout, source preparation (fit + grey), vision
 * tokens, decide_i2i logits on the golden prefix, source decoder on golden codes, then end to end per
 * task (PNGs + side-by-side sheets), task switching with text-to-image, and a bundle without the
 * image-to-image engines.
 *
 * Usage: jeveration_i2i_harness <bundle_dir> <golden_i2i_dir> <out_dir> [t2i_only_bundle_dir]
 * JEV_FP8=1 runs the FP8 decide engines (their own, looser decide gate).
 */
// decide on the golden prefix: same KL gate as text-to-image
#ifndef JEV_DECIDE_MAX_KL
#define JEV_DECIDE_MAX_KL 0.05
#endif
// FP8 decide_i2i: measured 5e-3..1.6e-1 nats (style tasks highest), cos >= 0.9982
#ifndef JEV_FP8_DECIDE_MAX_KL
#define JEV_FP8_DECIDE_MAX_KL 0.3
#endif
#ifndef JEV_FP8_DECIDE_MIN_COS
#define JEV_FP8_DECIDE_MIN_COS 0.997
#endif
#include "librediffusion_c.h"
#include "npy.hpp"
#include "png_min.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<int32_t> load_ids(const std::string& path)
{
  std::ifstream f(path, std::ios::binary);
  if(!f)
    throw std::runtime_error("cannot open " + path);
  char pre[10];
  f.read(pre, 10);
  uint16_t hlen;
  std::memcpy(&hlen, pre + 8, 2);
  std::string hdr(hlen, '\0');
  f.read(hdr.data(), hlen);
  if(hdr.find("<i8") == std::string::npos)
    throw std::runtime_error("expected int64 in " + path);
  std::vector<int32_t> out;
  int64_t v;
  while(f.read((char*)&v, 8))
    out.push_back((int32_t)v);
  return out;
}

static std::string read_text(const std::string& path)
{
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

static std::vector<unsigned char> read_bin(const std::string& path)
{
  std::ifstream f(path, std::ios::binary);
  if(!f)
    throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(f), {}};
}

static double json_num(const std::string& js, const char* k)
{
  auto p = js.find(std::string("\"") + k + "\"");
  if(p == std::string::npos)
    throw std::runtime_error(std::string("json: no ") + k);
  return std::strtod(js.c_str() + js.find(':', p) + 1, nullptr);
}

static double cosine(const float* a, const float* b, size_t n)
{
  double dot = 0, na = 0, nb = 0;
  for(size_t i = 0; i < n; i++)
  {
    dot += (double)a[i] * b[i];
    na += (double)a[i] * a[i];
    nb += (double)b[i] * b[i];
  }
  return dot / (std::sqrt(na * nb) + 1e-30);
}

static double max_abs(const float* a, const float* b, size_t n)
{
  double m = 0;
  for(size_t i = 0; i < n; i++)
    m = std::max(m, std::abs((double)a[i] - b[i]));
  return m;
}

// mean per-position KL(softmax(ref) || softmax(x)), nats
static double mean_kl(const float* ref, const float* x, int rows, int cols)
{
  double kl = 0;
  for(int c = 0; c < rows; c++)
  {
    const float* a = ref + (size_t)c * cols;
    const float* b = x + (size_t)c * cols;
    const double ma = *std::max_element(a, a + cols), mb = *std::max_element(b, b + cols);
    double za = 0, zb = 0;
    for(int k = 0; k < cols; k++)
    {
      za += std::exp(a[k] - ma);
      zb += std::exp(b[k] - mb);
    }
    const double lza = std::log(za), lzb = std::log(zb);
    for(int k = 0; k < cols; k++)
    {
      const double la = a[k] - ma - lza, lb = b[k] - mb - lzb;
      kl += std::exp(la) * (la - lb);
    }
  }
  return kl / rows;
}

static double psnr01(const float* a, const float* b, size_t n)
{
  double mse = 0;
  for(size_t i = 0; i < n; i++)
  {
    const double d = std::clamp(a[i], 0.f, 1.f) - std::clamp(b[i], 0.f, 1.f);
    mse += d * d;
  }
  mse /= (double)n;
  return mse == 0 ? 99.0 : 10 * std::log10(1.0 / mse);
}

static double psnr_u8(const unsigned char* a, const unsigned char* b, size_t pixels, int stride_a, int stride_b)
{
  double mse = 0;
  for(size_t i = 0; i < pixels; i++)
    for(int c = 0; c < 3; c++)
    {
      const double d = (double)a[i * stride_a + c] - b[i * stride_b + c];
      mse += d * d;
    }
  mse /= (double)pixels * 3;
  return mse == 0 ? 99.0 : 10 * std::log10(255.0 * 255.0 / mse);
}

// RGBA rows side by side -> RGB PNG
static void write_sheet(const std::string& path, const std::vector<const unsigned char*>& tiles, int S)
{
  const int n = (int)tiles.size();
  std::vector<uint8_t> rgb((size_t)S * S * 3 * n);
  for(int t = 0; t < n; t++)
    for(int y = 0; y < S; y++)
      for(int x = 0; x < S; x++)
        for(int c = 0; c < 3; c++)
          rgb[((size_t)y * S * n + (size_t)t * S + x) * 3 + c] = tiles[t][((size_t)y * S + x) * 4 + c];
  pngmin::write_rgb(path, rgb.data(), S * n, S);
}

static void float_chw_to_rgba(const float* img, unsigned char* out, int S)
{
  for(int i = 0; i < S * S; i++)
  {
    for(int c = 0; c < 3; c++)
      out[(size_t)i * 4 + c]
          = (unsigned char)std::nearbyint(std::clamp(img[(size_t)c * S * S + i], 0.f, 1.f) * 255.f);
    out[(size_t)i * 4 + 3] = 255;
  }
}

int main(int argc, char** argv)
{
  if(argc < 4)
  {
    fprintf(stderr, "usage: jeveration_i2i_harness <bundle_dir> <golden_i2i_dir> <out_dir> [t2i_only_bundle]\n");
    return 1;
  }
  const std::string B = argv[1], G = argv[2], O = argv[3];
  fs::create_directories(O);
  auto h = librediffusion_jeveration_create(B.c_str(), 0);
  if(!h)
  {
    fprintf(stderr, "create failed (%d)\n", (int)librediffusion_last_create_error());
    return 2;
  }
  constexpr int P = 398, NP = 3 * (398 + 128), C = 128, D = 64, V = 8192, CL = 77, CD = 768, S = 512;
  constexpr int NV = 256 * 2560;
  constexpr size_t NI = (size_t)3 * S * S;

  bool all = true;
  auto gate = [&](bool ok) {
    all = all && ok;
    return ok ? "PASS" : "FAIL";
  };
  printf("has image-to-image engines: %d\n", librediffusion_jeveration_has_image_to_image(h));
  const bool fp8 = std::getenv("JEV_FP8") && std::atoi(std::getenv("JEV_FP8")) != 0;
  const double max_kl = fp8 ? JEV_FP8_DECIDE_MAX_KL : JEV_DECIDE_MAX_KL;
  const double min_cos = fp8 ? JEV_FP8_DECIDE_MIN_COS : 0.9995;
  auto precision = [&](librediffusion_jeveration_handle x) {
    return !fp8 || (x && librediffusion_jeveration_set_fp8(x, 1) == LIBREDIFFUSION_SUCCESS);
  };
  printf("precision: %s (bundle has fp8: %d)\n", fp8 ? "fp8" : "bf16", librediffusion_jeveration_has_fp8(h));
  if(!precision(h))
  {
    fprintf(stderr, "set_fp8: %s\n", librediffusion_jeveration_last_error(h));
    return 2;
  }

  // 1. tokens and prefix layout
  printf("== tokenize_i2i\n");
  {
    std::vector<fs::path> dirs;
    for(auto& e : fs::directory_iterator(G + "/tok"))
      dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    int ok = 0;
    for(auto& d : dirs)
    {
      const std::string js = read_text(d / "meta.json");
      const int task = (int)json_num(js, "task"), wording = (int)json_num(js, "wording");
      std::vector<int32_t> ids(P), mask(P), ip(P), pos(NP), clip(CL);
      int32_t dt = 0;
      const int n = librediffusion_jeveration_tokenize_i2i(
          h, task, wording, read_text(d / "caption.txt").c_str(), ids.data(), mask.data(), ip.data(),
          pos.data(), clip.data(), &dt);
      const bool q = ids == load_ids(d / "ids.npy") && mask == load_ids(d / "mask.npy")
                     && ip == load_ids(d / "image_pos.npy") && pos == load_ids(d / "positions.npy")
                     && n == (int)json_num(js, "instruction_tokens");
      const bool c = clip == load_ids(d / "clip_ids.npy");
      ok += q && c;
      printf("  [%s] task %d wording %d: %3d instruction tokens  prefix %s  clip %s\n", d.filename().c_str(),
             task, wording, n, q ? "ok" : "MISMATCH", c ? "ok" : "MISMATCH");
    }
    printf("[tokenize_i2i] %d/%zu exact %s\n", ok, dirs.size(), gate(ok == (int)dirs.size()));
  }

  // 2. source preparation
  printf("\n== source preparation\n");
  {
    const std::string R = G + "/prep";
    auto rgba = read_bin(R + "/frame_rgba.bin");
    auto want = npy::load(R + "/frame_unit.npy");
    std::vector<float> src(NI);
    librediffusion_jeveration_prepare_source(h, rgba.data(), S, S, 0, src.data());
    const bool ident = std::memcmp(src.data(), want.data.data(), NI * 4) == 0;
    auto gray = npy::load(R + "/frame_gray_unit.npy");
    librediffusion_jeveration_prepare_source(h, rgba.data(), S, S, 1, src.data());
    const bool g = std::memcmp(src.data(), gray.data.data(), NI * 4) == 0;
    printf("[prepare_source] 512x512 bitwise %s, luma (to_gray) bitwise %s %s\n", ident ? "yes" : "no",
           g ? "yes" : "no", gate(ident && g));
    const std::string js = read_text(R + "/resized.json");
    const int w = (int)json_num(js, "width"), hh = (int)json_num(js, "height");
    auto big = read_bin(R + "/resized_rgba.bin");
    auto sq = npy::load(R + "/resized_square_unit.npy");
    librediffusion_jeveration_prepare_source(h, big.data(), w, hh, 0, src.data());
    const double p = psnr01(src.data(), sq.data.data(), NI);
    printf("[prepare_source] %dx%d -> 512 vs PIL load_square (bicubic, centre crop) PSNR %.2f dB %s\n", w, hh, p,
           gate(p >= 40));
  }

  std::vector<fs::path> rows;
  for(auto& e : fs::directory_iterator(G))
    if(e.path().filename().string().rfind("row", 0) == 0)
      rows.push_back(e.path());
  std::sort(rows.begin(), rows.end());
  const char* names[] = {"t2i", "anime", "ghibli", "watercolor", "colorize", "hed", "depth"};

  for(auto& rp : rows)
  {
    const std::string R = rp.string();
    const std::string js = read_text(R + "/meta.json");
    const int task = (int)json_num(js, "task"), dtask = (int)json_num(js, "decoder_task");
    const std::string cap = read_text(R + "/caption.txt");
    printf("\n== %s: %s  caption \"%s\"\n", rp.filename().c_str(), names[task], cap.c_str());
    auto ids = load_ids(R + "/ids.npy"), mask = load_ids(R + "/mask.npy"), ip = load_ids(R + "/image_pos.npy");
    auto pos = load_ids(R + "/positions.npy"), clip_ids = load_ids(R + "/clip_ids.npy");
    auto codes = load_ids(R + "/codes.npy");
    auto source = npy::load(R + "/source.npy"), vis_ref = npy::load(R + "/vis_ref.npy");
    auto vis_trt = npy::load(R + "/vis_trt.npy"), vis_32 = npy::load(R + "/vis_fp32.npy");
    auto state = npy::load(R + "/state.npy"), t = npy::load(R + "/t.npy");
    auto l_ref = npy::load(R + "/logits_ref.npy"), l_trt = npy::load(R + "/logits_trt.npy");
    auto tg_ref = npy::load(R + "/tg_ref.npy"), img_ref = npy::load(R + "/image_ref.npy");
    auto img_trt = npy::load(R + "/image_trt.npy");
    auto src_rgba = read_bin(R + "/source_rgba.bin");

    // tokens of the golden row
    {
      std::vector<int32_t> ti(P), tm(P), tp(P), tpos(NP), tc(CL);
      int32_t dt = 0;
      librediffusion_jeveration_tokenize_i2i(h, task, 0, cap.c_str(), ti.data(), tm.data(), tp.data(), tpos.data(),
                                             tc.data(), &dt);
      printf("[tokens] golden prefix + clip ids + decoder task %s\n",
             gate(ti == ids && tm == mask && tp == ip && tpos == pos && tc == clip_ids && dt == dtask));
    }

    // source preparation of the golden source (grey for colorize: idempotent on a grey input)
    {
      std::vector<float> src(NI);
      librediffusion_jeveration_prepare_source(h, src_rgba.data(), S, S, task == 4, src.data());
      const bool same = std::memcmp(src.data(), source.data.data(), NI * 4) == 0;
      printf("[source] bitwise %s %s\n", same ? "yes" : "no", gate(same));
    }

    // vision tokens
    std::vector<float> vis(NV);
    {
      librediffusion_jeveration_vision(h, source.data.data(), vis.data());
      const bool bit = std::memcmp(vis.data(), vis_trt.data.data(), (size_t)NV * 4) == 0;
      const double cr = cosine(vis.data(), vis_ref.data.data(), NV);
      const double c32 = cosine(vis.data(), vis_32.data.data(), NV);
      const double ref32 = cosine(vis_ref.data.data(), vis_32.data.data(), NV);
      // the bf16 reference is itself 0.987..0.999 from fp32 (maps lowest): hold the engine to the
      // reference's own accuracy against fp32
      printf("[vision] vs py-trt bitwise %s | vs ref cos %.6f max %.3g | vs fp32 cos %.6f (ref-bf16 vs fp32 %.6f) %s\n",
             bit ? "yes" : "no", cr, max_abs(vis.data(), vis_ref.data.data(), NV), c32, ref32,
             gate(cr >= 0.98 && c32 >= ref32 - 0.003));
    }

    // decide on the golden prefix (the reference's visual tokens)
    {
      std::vector<float> lg((size_t)C * V);
      librediffusion_jeveration_decide_i2i(h, ids.data(), mask.data(), ip.data(), pos.data(), vis_ref.data.data(),
                                           state.data.data(), t.data.data(), lg.data());
      const bool bit = std::memcmp(lg.data(), l_trt.data.data(), lg.size() * 4) == 0;
      const double kl = mean_kl(l_ref.data.data(), lg.data(), C, V);
      const double cr = cosine(lg.data(), l_ref.data.data(), lg.size());
      printf("[decide_i2i] vs py-trt cos %.9f bitwise %s | vs ref cos %.7f KL %.2e %s\n",
             cosine(lg.data(), l_trt.data.data(), lg.size()), bit ? "yes" : "no", cr, kl,
             gate(kl <= max_kl && cr >= min_cos));
      // the whole chain from the source: C++ visual tokens into decide (informational: the reference's
      // own bf16-vs-fp32 vision noise moves these logits by a similar amount)
      std::vector<float> lc((size_t)C * V);
      librediffusion_jeveration_decide_i2i(h, ids.data(), mask.data(), ip.data(), pos.data(), vis.data(),
                                           state.data.data(), t.data.data(), lc.data());
      printf("[vision+decide_i2i] vs ref cos %.6f KL %.2e (info)\n", cosine(lc.data(), l_ref.data.data(), lc.size()),
             mean_kl(l_ref.data.data(), lc.data(), C, V));
    }

    // decoder text guidance + source decoder on golden codes
    {
      std::vector<float> tg((size_t)CL * CD);
      librediffusion_jeveration_encode_text(h, clip_ids.data(), tg.data());
      const double ct = cosine(tg.data(), tg_ref.data.data(), tg.size());
      printf("[clip_text] decoder text vs ref cos %.9f %s\n", ct, gate(ct >= 0.9999));
      std::vector<float> img(NI);
      std::vector<unsigned char> rgba((size_t)S * S * 4), ref_rgba((size_t)S * S * 4);
      librediffusion_jeveration_decode_source(h, codes.data(), tg_ref.data.data(), source.data.data(), dtask,
                                              img.data(), rgba.data());
      const double pt = psnr01(img.data(), img_trt.data.data(), NI);
      const double pr = psnr01(img.data(), img_ref.data.data(), NI);
      printf("[source_decoder] vs py-trt PSNR %.2f dB | vs ref PSNR %.2f dB %s\n", pt, pr, gate(pt >= 60 && pr >= 40));
      float_chw_to_rgba(img_ref.data.data(), ref_rgba.data(), S);
      write_sheet(O + "/decoder_" + rp.filename().string() + ".png", {src_rgba.data(), ref_rgba.data(), rgba.data()},
                  S);
    }
  }

  // 3. end to end per task: source | reference (golden codes, PyTorch) | C++ seed 0 | C++ seed 1
  printf("\n== end to end\n");
  {
    std::vector<unsigned char> a((size_t)S * S * 4), b(a.size()), c(a.size()), d(a.size()), ref(a.size());
    for(auto& rp : rows)
    {
      const std::string R = rp.string();
      const std::string js = read_text(R + "/meta.json");
      const int task = (int)json_num(js, "task");
      const std::string cap = read_text(R + "/caption.txt");
      auto src_rgba = read_bin(R + "/source_rgba.bin");
      auto img_ref = npy::load(R + "/image_ref.npy");
      float_chw_to_rgba(img_ref.data.data(), ref.data(), S);
      librediffusion_jeveration_set_seed_mode(h, 0);
      librediffusion_jeveration_set_cuda_graph(h, 1);
      bool ok = librediffusion_jeveration_set_task(h, task, 0) == LIBREDIFFUSION_SUCCESS;
      ok = ok && librediffusion_jeveration_set_prompt(h, cap.c_str()) >= 0;
      ok = ok && librediffusion_jeveration_set_source(h, src_rgba.data(), S, S) == LIBREDIFFUSION_SUCCESS;
      librediffusion_jeveration_set_seed(h, 0);
      if(!ok || librediffusion_jeveration_generate(h, a.data()) != LIBREDIFFUSION_SUCCESS)
      {
        printf("[e2e %s] error: %s %s\n", rp.filename().c_str(), librediffusion_jeveration_last_error(h), gate(false));
        continue;
      }
      librediffusion_jeveration_generate(h, b.data());
      librediffusion_jeveration_set_cuda_graph(h, 0);
      librediffusion_jeveration_generate(h, c.data());
      librediffusion_jeveration_set_cuda_graph(h, 1);
      librediffusion_jeveration_set_seed(h, 1);
      librediffusion_jeveration_generate(h, d.data());
      const bool fixed = a == b, graph_eq = a == c, seeds = a != d;
      const std::string tag = std::string(names[task]) + "_" + rp.filename().string();
      std::vector<uint8_t> rgb((size_t)S * S * 3);
      for(size_t i = 0; i < (size_t)S * S; i++)
        for(int k = 0; k < 3; k++)
          rgb[i * 3 + k] = a[i * 4 + k];
      pngmin::write_rgb(O + "/" + tag + ".png", rgb.data(), S, S);
      write_sheet(O + "/sheet_" + tag + ".png", {src_rgba.data(), ref.data(), a.data(), d.data()}, S);
      printf("[e2e %s] repeat identical %s, graph == no-graph %s, seed changes it %s; PSNR vs ref %.1f dB "
             "(info: different draws) %s\n",
             tag.c_str(), fixed ? "yes" : "no", graph_eq ? "yes" : "no", seeds ? "yes" : "no",
             psnr_u8(a.data(), ref.data(), (size_t)S * S, 4, 4), gate(fixed && graph_eq && seeds));
    }
  }

  // 4. switching tasks on one handle: text-to-image before / after image-to-image is unchanged,
  // a caption change re-encodes, a non-square source and a device source work
  printf("\n== task switching\n");
  {
    std::vector<unsigned char> t0((size_t)S * S * 4), t1(t0.size()), x(t0.size()), y(t0.size());
    auto h2 = librediffusion_jeveration_create(B.c_str(), 0);
    gate(precision(h2));
    librediffusion_jeveration_set_prompt(h2, "a red fox in a snowy forest, golden hour");
    librediffusion_jeveration_set_seed(h2, 3);
    const bool g0 = librediffusion_jeveration_generate(h2, t0.data()) == LIBREDIFFUSION_SUCCESS;
    auto src = read_bin(rows[0].string() + "/source_rgba.bin");
    librediffusion_jeveration_set_task(h2, 1, 0);
    librediffusion_jeveration_set_source(h2, src.data(), S, S);
    const bool g1 = librediffusion_jeveration_generate(h2, x.data()) == LIBREDIFFUSION_SUCCESS;
    librediffusion_jeveration_set_task(h2, 0, 0);
    const bool g2 = librediffusion_jeveration_generate(h2, t1.data()) == LIBREDIFFUSION_SUCCESS;
    printf("[switch] t2i -> anime -> t2i: t2i image unchanged %s %s\n", t0 == t1 ? "yes" : "no",
           gate(g0 && g1 && g2 && t0 == t1));
    librediffusion_jeveration_set_task(h2, 5, 0);
    librediffusion_jeveration_set_prompt(h2, "a red car");
    librediffusion_jeveration_generate(h2, x.data());
    librediffusion_jeveration_set_prompt(h2, "a blue boat on a lake");
    librediffusion_jeveration_generate(h2, y.data());
    printf("[switch] hed caption change changes the image %s %s\n", x != y ? "yes" : "no", gate(x != y));
    // a 768x432 host source and the same pixels from device memory give the same image
    const int W2 = 768, H2 = 432;
    std::vector<unsigned char> wide((size_t)W2 * H2 * 4);
    for(int yy = 0; yy < H2; yy++)
      for(int xx = 0; xx < W2; xx++)
        for(int k = 0; k < 4; k++)
          wide[((size_t)yy * W2 + xx) * 4 + k] = src[(((size_t)(yy * S / H2)) * S + (xx * S / W2)) * 4 + k];
    librediffusion_jeveration_set_task(h2, 1, 0);
    const bool s1 = librediffusion_jeveration_set_source(h2, wide.data(), W2, H2) == LIBREDIFFUSION_SUCCESS;
    librediffusion_jeveration_generate(h2, x.data());
    void* dev = nullptr;
    const size_t pitch = (size_t)W2 * 4 + 64;
    cudaMalloc(&dev, pitch * H2);
    cudaMemcpy2D(dev, pitch, wide.data(), (size_t)W2 * 4, (size_t)W2 * 4, H2, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize(); // the handle's stream does not wait for the legacy stream
    const bool s2 = librediffusion_jeveration_set_source_dev(h2, dev, W2, H2, pitch) == LIBREDIFFUSION_SUCCESS;
    librediffusion_jeveration_generate(h2, y.data());
    cudaFree(dev);
    write_sheet(O + "/wide_source_anime.png", {x.data()}, S);
    printf("[source] 768x432 host == device (pitched) %s %s\n", x == y ? "yes" : "no", gate(s1 && s2 && x == y));
    // STYLE with a style's trained sentence is that style: same prefix, same image
    const char* sentences[3]
        = {"Convert this image into a clean modern anime illustration, keep the same composition.",
           "Transform this photo into a Studio Ghibli style anime illustration, keep the same composition "
           "and subjects.",
           "Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, "
           "visible paper texture, light pencil lines. Keep the same composition, people and objects in the "
           "same places."};
    for(int i = 0; i < 3; i++)
    {
      const int task = LIBREDIFFUSION_JEVERATION_ANIME + i;
      std::vector<int32_t> a_ids(398), a_mask(398), a_pos(398), a_rot(3 * 526), a_clip(77), a_dt(1);
      auto b_ids = a_ids, b_mask = a_mask, b_pos = a_pos, b_rot = a_rot, b_clip = a_clip, b_dt = a_dt;
      librediffusion_jeveration_tokenize_i2i(h2, task, 0, "", a_ids.data(), a_mask.data(), a_pos.data(),
                                             a_rot.data(), a_clip.data(), a_dt.data());
      librediffusion_jeveration_tokenize_i2i(h2, LIBREDIFFUSION_JEVERATION_STYLE, 0, sentences[i], b_ids.data(),
                                             b_mask.data(), b_pos.data(), b_rot.data(), b_clip.data(), b_dt.data());
      const bool tok = a_ids == b_ids && a_mask == b_mask && a_pos == b_pos && a_rot == b_rot && a_clip == b_clip
                       && a_dt == b_dt;
      librediffusion_jeveration_set_seed(h2, 11);
      librediffusion_jeveration_set_task(h2, task, 0);
      librediffusion_jeveration_set_source(h2, src.data(), S, S);
      librediffusion_jeveration_generate(h2, x.data());
      librediffusion_jeveration_set_task(h2, LIBREDIFFUSION_JEVERATION_STYLE, 0);
      librediffusion_jeveration_set_prompt(h2, sentences[i]);
      librediffusion_jeveration_generate(h2, y.data());
      printf("[style] task %d == STYLE + its sentence: tokens %s, image %s %s\n", task, tok ? "yes" : "no",
             x == y ? "yes" : "no", gate(tok && x == y));
    }
    librediffusion_jeveration_set_prompt(h2, "turn this into a charcoal drawing");
    librediffusion_jeveration_generate(h2, x.data());
    write_sheet(O + "/style_free_charcoal.png", {src.data(), x.data()}, S);
    const bool bad_task = librediffusion_jeveration_set_task(h2, 8, 0) == LIBREDIFFUSION_ERROR_INVALID_ARGUMENT;
    printf("[api] unknown task rejected %s\n", gate(bad_task));
    librediffusion_jeveration_destroy(h2);
  }
  librediffusion_jeveration_destroy(h);

  // 5. out of device memory: with ~8 GB free next to the text-to-image engines, set_task(anime) must
  // release the text-to-image decide engine, and TEXT_TO_IMAGE afterwards the image-to-image ones
  printf("\n== out-of-memory fallback\n");
  {
    librediffusion_engine_cache_clear(); // the engines of the destroyed handles
    auto h4 = librediffusion_jeveration_create(B.c_str(), 0);
    gate(precision(h4));
    std::vector<unsigned char> t0((size_t)S * S * 4), t1(t0.size()), x(t0.size());
    librediffusion_jeveration_set_prompt(h4, "a red fox in a snowy forest, golden hour");
    librediffusion_jeveration_set_seed(h4, 3);
    const bool a0 = librediffusion_jeveration_generate(h4, t0.data()) == LIBREDIFFUSION_SUCCESS; // loads decide
    size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    const size_t keep = (size_t)8 << 30;
    void* ballast = nullptr;
    if(free0 > keep)
      cudaMalloc(&ballast, free0 - keep);
    auto src = read_bin(rows[0].string() + "/source_rgba.bin");
    const auto e1 = librediffusion_jeveration_set_task(h4, 1, 0);
    librediffusion_jeveration_set_source(h4, src.data(), S, S);
    const bool a1 = e1 == LIBREDIFFUSION_SUCCESS && librediffusion_jeveration_generate(h4, x.data()) == LIBREDIFFUSION_SUCCESS;
    const auto e2 = librediffusion_jeveration_set_task(h4, 0, 0);
    const bool a2 = e2 == LIBREDIFFUSION_SUCCESS && librediffusion_jeveration_generate(h4, t1.data()) == LIBREDIFFUSION_SUCCESS;
    const auto e3 = librediffusion_jeveration_set_task(h4, 1, 0);
    printf("[oom] %.1f GB free: t2i %s, -> anime %d %s, -> t2i %d %s (same image %s), -> anime %d %s\n",
           (double)std::min(free0, keep) / (1 << 30), a0 ? "ok" : "failed", (int)e1, a1 ? "ok" : "failed", (int)e2,
           a2 ? "ok" : "failed", t0 == t1 ? "yes" : "no", (int)e3, librediffusion_jeveration_last_error(h4));
    gate(a0 && a1 && a2 && t0 == t1 && e3 == LIBREDIFFUSION_SUCCESS);
    librediffusion_jeveration_destroy(h4);
    if(ballast)
      cudaFree(ballast);
  }

  // 6. a text-to-image-only bundle: t2i works, image-to-image reports a clear error
  if(argc > 4)
  {
    printf("\n== text-to-image-only bundle\n");
    auto h3 = librediffusion_jeveration_create(argv[4], 0);
    std::vector<unsigned char> x((size_t)S * S * 4);
    bool ok = h3 && librediffusion_jeveration_has_image_to_image(h3) == 0;
    ok = ok && librediffusion_jeveration_set_prompt(h3, "a bowl of ramen") > 0
         && librediffusion_jeveration_generate(h3, x.data()) == LIBREDIFFUSION_SUCCESS;
    const auto e = h3 ? librediffusion_jeveration_set_task(h3, 1, 0) : LIBREDIFFUSION_ERROR_INTERNAL;
    printf("[t2i-only] t2i ok %s; set_task(anime) -> %d \"%s\" %s\n", ok ? "yes" : "no", (int)e,
           h3 ? librediffusion_jeveration_last_error(h3) : "", gate(ok && e == LIBREDIFFUSION_ERROR_FILE_NOT_FOUND));
    const bool still = h3 && librediffusion_jeveration_generate(h3, x.data()) == LIBREDIFFUSION_SUCCESS;
    printf("[t2i-only] text-to-image still generates %s\n", gate(still));
    const auto ef = h3 ? librediffusion_jeveration_set_fp8(h3, 1) : LIBREDIFFUSION_ERROR_INTERNAL;
    printf("[t2i-only] set_fp8 without FP8 engines -> %d %s\n", (int)ef,
           gate(ef == LIBREDIFFUSION_ERROR_FILE_NOT_FOUND && librediffusion_jeveration_get_fp8(h3) == 0));
    librediffusion_jeveration_destroy(h3);
  }

  printf("\n=== JEVERATION I2I GATE: %s ===\n", all ? "PASS" : "FAIL");
  return all ? 0 : 3;
}
