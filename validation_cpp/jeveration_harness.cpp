/**
 * Jeveration C++ harness against the goldens of dump_cpp_goldens.py / dump_cpp_trt_goldens.py.
 *
 * Seams: tokenizers (Qwen3.5 + CLIP ids), clip text guidance, decide logits on the golden state,
 * Gumbel sampler on fixed noise, random-state statistics, decoder on golden codes, end-to-end PNGs.
 *
 * Usage: jeveration_harness <bundle_dir> <golden_dir> <out_dir>
 * JEV_FP8=1 runs the FP8 decide engine (its own, looser decide gate).
 */
// Rebuilt decide engines land at 1.3e-3..3e-2 nats (visually identical); a broken one is far above.
#ifndef JEV_DECIDE_MAX_KL
#define JEV_DECIDE_MAX_KL 0.05
#endif
// FP8 decide: measured 4e-3..2.2e-2 nats, cos >= 0.99984
#ifndef JEV_FP8_DECIDE_MAX_KL
#define JEV_FP8_DECIDE_MAX_KL 0.1
#endif
#ifndef JEV_FP8_DECIDE_MIN_COS
#define JEV_FP8_DECIDE_MIN_COS 0.9995
#endif
#include "librediffusion_c.h"
#include "npy.hpp"
#include "png_min.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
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

struct Stats
{
  double cos, max_abs;
};
static Stats compare(const float* a, const float* b, size_t n)
{
  double dot = 0, na = 0, nb = 0, mx = 0;
  for(size_t i = 0; i < n; i++)
  {
    dot += (double)a[i] * b[i];
    na += (double)a[i] * a[i];
    nb += (double)b[i] * b[i];
    mx = std::max(mx, std::abs((double)a[i] - b[i]));
  }
  return {dot / (std::sqrt(na * nb) + 1e-30), mx};
}

static double argmax_agree(const float* a, const float* b, int rows, int cols)
{
  int same = 0;
  for(int r = 0; r < rows; r++)
  {
    const float* x = a + (size_t)r * cols;
    const float* y = b + (size_t)r * cols;
    same += (std::max_element(x, x + cols) - x) == (std::max_element(y, y + cols) - y);
  }
  return 100.0 * same / rows;
}

// PSNR of clamp(a,0,1) vs clamp(b,0,1), peak 1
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

static void write_png(const std::string& path, const std::vector<unsigned char>& rgba, int H, int W)
{
  std::vector<uint8_t> rgb((size_t)H * W * 3);
  for(size_t i = 0; i < (size_t)H * W; i++)
    for(int c = 0; c < 3; c++)
      rgb[i * 3 + c] = rgba[i * 4 + c];
  pngmin::write_rgb(path, rgb.data(), W, H);
}

int main(int argc, char** argv)
{
  if(argc < 4)
  {
    fprintf(stderr, "usage: jeveration_harness <bundle_dir> <golden_dir> <out_dir>\n");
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
  constexpr int P = 145, C = 128, D = 64, V = 8192, CL = 77, CD = 768, S = 512;

  bool all = true;
  auto gate = [&](bool ok) {
    all = all && ok;
    return ok ? "PASS" : "FAIL";
  };
  const bool fp8 = std::getenv("JEV_FP8") && std::atoi(std::getenv("JEV_FP8")) != 0;
  const double max_kl = fp8 ? JEV_FP8_DECIDE_MAX_KL : JEV_DECIDE_MAX_KL;
  const double min_cos = fp8 ? JEV_FP8_DECIDE_MIN_COS : 0.9998;
  printf("precision: %s (bundle has fp8: %d)\n", fp8 ? "fp8" : "bf16", librediffusion_jeveration_has_fp8(h));
  if(fp8 && librediffusion_jeveration_set_fp8(h, 1) != LIBREDIFFUSION_SUCCESS)
  {
    fprintf(stderr, "set_fp8: %s\n", librediffusion_jeveration_last_error(h));
    return 2;
  }

  // 1. tokenizers
  printf("== tokenizers\n");
  {
    std::vector<fs::path> dirs;
    for(auto& e : fs::directory_iterator(G + "/tok"))
      dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    int qok = 0, cok = 0;
    for(auto& d : dirs)
    {
      const std::string prompt = read_text(d / "prompt.txt");
      std::vector<int32_t> ids(P), mask(P), clip(CL);
      const int n = librediffusion_jeveration_tokenize(h, prompt.c_str(), ids.data(), mask.data(), clip.data());
      const bool q = ids == load_ids(d / "qwen_ids.npy") && mask == load_ids(d / "qwen_mask.npy");
      const bool c = clip == load_ids(d / "clip_ids.npy");
      qok += q;
      cok += c;
      printf("  [%s] %3d prompt tokens  qwen %s  clip %s\n", d.filename().c_str(), n, q ? "ok" : "MISMATCH",
             c ? "ok" : "MISMATCH");
    }
    printf("[tokenizer] qwen %d/%zu clip %d/%zu %s\n", qok, dirs.size(), cok, dirs.size(),
           gate(qok == (int)dirs.size() && cok == (int)dirs.size()));
  }

  std::map<int, std::vector<float>> cpp_logits;
  for(int r = 0; r < 4; r++)
  {
    const std::string R = G + "/row" + std::to_string(r);
    printf("\n== row%d: %s\n", r, read_text(R + "/prompt.txt").c_str());
    auto ids = load_ids(R + "/ids.npy"), mask = load_ids(R + "/mask.npy");
    auto clip_ids = load_ids(R + "/clip_ids.npy"), codes_gold = load_ids(R + "/codes.npy");
    auto state = npy::load(R + "/state.npy"), t = npy::load(R + "/t.npy");
    auto l_trt = npy::load(R + "/logits_trt.npy"), l_ref = npy::load(R + "/logits_ref.npy");
    auto tg_ref = npy::load(R + "/tg_ref.npy"), tg_trt = npy::load(R + "/tg_trt.npy");
    auto img_ref = npy::load(R + "/image_ref.npy"), img_trt = npy::load(R + "/image_trt.npy");
    auto uni = npy::load(R + "/uniform.npy");
    auto codes_gum = load_ids(R + "/codes_gumbel.npy");

    // golden tokens round trip
    {
      std::vector<int32_t> ti(P), tm(P), tc(CL);
      librediffusion_jeveration_tokenize(h, read_text(R + "/prompt.txt").c_str(), ti.data(), tm.data(), tc.data());
      printf("[tokens] golden ids %s\n", gate(ti == ids && tm == mask && tc == clip_ids));
    }

    // 2. clip text guidance
    {
      std::vector<float> tg((size_t)CL * CD);
      librediffusion_jeveration_encode_text(h, clip_ids.data(), tg.data());
      auto st = compare(tg.data(), tg_trt.data.data(), tg.size());
      auto sr = compare(tg.data(), tg_ref.data.data(), tg.size());
      printf("[clip_text] vs py-trt cos %.9f max %.3g | vs ref cos %.9f max %.3g %s\n", st.cos, st.max_abs,
             sr.cos, sr.max_abs, gate(st.cos >= 0.99999 && sr.cos >= 0.9999));
    }

    // 3. decide on the golden state
    {
      auto& lg = cpp_logits[r];
      lg.resize((size_t)C * V);
      librediffusion_jeveration_decide(h, ids.data(), mask.data(), state.data.data(), t.data.data(), lg.data());
      auto st = compare(lg.data(), l_trt.data.data(), lg.size());
      auto sr = compare(lg.data(), l_ref.data.data(), lg.size());
      const double at = argmax_agree(lg.data(), l_trt.data.data(), C, V);
      const double ar = argmax_agree(lg.data(), l_ref.data.data(), C, V);
      const bool bit = std::memcmp(lg.data(), l_trt.data.data(), lg.size() * 4) == 0;
      // TRT builds of decide are not reproducible, so py-trt is informational; the gate is the
      // sampling distribution vs the reference: mean per-position KL(p_ref || p_cpp), in nats.
      double kl = 0;
      for(int c = 0; c < C; c++)
      {
        const float* a = l_ref.data.data() + (size_t)c * V;
        const float* b = lg.data() + (size_t)c * V;
        const double ma = *std::max_element(a, a + V), mb = *std::max_element(b, b + V);
        double za = 0, zb = 0;
        for(int k = 0; k < V; k++)
        {
          za += std::exp(a[k] - ma);
          zb += std::exp(b[k] - mb);
        }
        const double lza = std::log(za), lzb = std::log(zb);
        for(int k = 0; k < V; k++)
        {
          const double la = a[k] - ma - lza, lb = b[k] - mb - lzb;
          kl += std::exp(la) * (la - lb);
        }
      }
      kl /= C;
      printf("[decide] vs py-trt cos %.9f max %.3g argmax %.1f%% bitwise %s | vs ref cos %.7f max %.3g argmax %.1f%% "
             "KL %.2e %s\n",
             st.cos, st.max_abs, at, bit ? "yes" : "no", sr.cos, sr.max_abs, ar, kl,
             gate(kl <= max_kl && sr.cos >= min_cos));
    }

    // 4. sampler on fixed noise (python logits)
    {
      std::vector<int32_t> codes(C);
      librediffusion_jeveration_sample(h, l_trt.data.data(), uni.data.data(), 0, 1.f, codes.data());
      int same = 0;
      for(int i = 0; i < C; i++)
        same += codes[i] == codes_gum[i];
      printf("[gumbel fixed-noise] codes %d/%d %s\n", same, C, gate(same == C));
      librediffusion_jeveration_sample(h, l_trt.data.data(), nullptr, 0, 0.f, codes.data());
      same = 0;
      for(int i = 0; i < C; i++)
      {
        const float* x = l_trt.data.data() + (size_t)i * V;
        same += codes[i] == (int)(std::max_element(x, x + V) - x);
      }
      printf("[temperature 0] argmax %d/%d %s\n", same, C, gate(same == C));
    }

    // 5. decoder on golden codes + golden text guidance
    {
      std::vector<float> img((size_t)3 * S * S);
      std::vector<unsigned char> rgba((size_t)S * S * 4);
      librediffusion_jeveration_decode(h, codes_gold.data(), tg_ref.data.data(), img.data(), rgba.data());
      const double pt = psnr01(img.data(), img_trt.data.data(), img.size());
      const double pr = psnr01(img.data(), img_ref.data.data(), img.size());
      // rgba == to_uint8(image)
      int bad = 0;
      for(int c = 0; c < 3; c++)
        for(int i = 0; i < S * S; i++)
          bad += rgba[(size_t)i * 4 + c]
                 != (unsigned char)std::nearbyint(std::clamp(img[(size_t)c * S * S + i], 0.f, 1.f) * 255.f);
      printf("[decoder] vs py-trt PSNR %.2f dB | vs ref PSNR %.2f dB | rgba8 mismatches %d %s\n", pt, pr, bad,
             gate(pt >= 60 && pr >= 50 && bad == 0));
      write_png(O + "/decoder_row" + std::to_string(r) + ".png", rgba, S, S);
    }
  }

  // 4b. sampler statistics with seeded noise: mean log p(sampled) vs -entropy, per row of row0 logits
  {
    printf("\n== sampler statistics (row0 py-trt logits)\n");
    auto l = npy::load(G + "/row0/logits_trt.npy");
    std::vector<double> logp((size_t)C * V);
    double neg_entropy = 0;
    for(int i = 0; i < C; i++)
    {
      const float* x = l.data.data() + (size_t)i * V;
      const double m = *std::max_element(x, x + V);
      double z = 0;
      for(int k = 0; k < V; k++)
        z += std::exp(x[k] - m);
      for(int k = 0; k < V; k++)
      {
        logp[(size_t)i * V + k] = x[k] - m - std::log(z);
        neg_entropy += std::exp(logp[(size_t)i * V + k]) * logp[(size_t)i * V + k];
      }
    }
    neg_entropy /= C;
    const int draws = 1000;
    double mean_lp = 0, mean_sq = 0;
    std::vector<int32_t> codes(C), prev(C);
    int identical_consecutive = 0;
    for(int d = 0; d < draws; d++)
    {
      librediffusion_jeveration_sample(h, l.data.data(), nullptr, 1000 + d, 1.f, codes.data());
      identical_consecutive += d > 0 && codes == prev;
      prev = codes;
      double s = 0;
      for(int i = 0; i < C; i++)
        s += logp[(size_t)i * V + codes[i]];
      s /= C;
      mean_lp += s;
      mean_sq += s * s;
    }
    mean_lp /= draws;
    const double se = std::sqrt(std::max(0.0, mean_sq / draws - mean_lp * mean_lp) / draws);
    printf("[sampler] E[log p(code)] %.4f (+-%.4f) expected (-entropy) %.4f; identical consecutive draws %d %s\n",
           mean_lp, se, neg_entropy, identical_consecutive,
           gate(std::abs(mean_lp - neg_entropy) < 3 * se && identical_consecutive == 0));
  }

  // 6. random-state statistics
  {
    printf("\n== random state\n");
    const int draws = 4096;
    std::vector<float> st((size_t)C * D), st2((size_t)C * D);
    float t = 0, t2 = 0;
    double ts = 0, tss = 0, s = 0, ss = 0;
    std::vector<double> cm(D), cs(D);
    for(int d = 0; d < draws; d++)
    {
      librediffusion_jeveration_random_state(h, 77 + d, st.data(), &t);
      ts += t;
      tss += (double)t * t;
      for(int i = 0; i < C; i++)
        for(int c = 0; c < D; c++)
        {
          const double v = st[(size_t)i * D + c];
          s += v;
          ss += v * v;
          cm[c] += v;
          cs[c] += v * v;
        }
    }
    const double n = (double)draws * C * D, nc = (double)draws * C;
    const double t_mean = ts / draws, t_std = std::sqrt(tss / draws - t_mean * t_mean);
    const double s_mean = s / n, s_std = std::sqrt(ss / n - s_mean * s_mean);
    auto py_cm = npy::load(G + "/state_channel_mean.npy"), py_cs = npy::load(G + "/state_channel_std.npy");
    double dm = 0, ds = 0;
    for(int c = 0; c < D; c++)
    {
      const double m = cm[c] / nc;
      dm = std::max(dm, std::abs(m - py_cm.data[c]));
      ds = std::max(ds, std::abs(std::sqrt(cs[c] / nc - m * m) - py_cs.data[c]));
    }
    const std::string js = read_text(G + "/state_stats.json");
    auto num = [&](const char* k) {
      auto p = js.find(std::string("\"") + k + "\"");
      return std::strtod(js.c_str() + js.find(':', p) + 1, nullptr);
    };
    printf("[random_state] t mean %.4f std %.4f (py %.4f %.4f) | state mean %.4f std %.4f (py %.4f %.4f)\n",
           t_mean, t_std, num("t_mean"), num("t_std"), s_mean, s_std, num("state_mean"), num("state_std"));
    printf("[random_state] per-channel max |dmean| %.4f max |dstd| %.4f\n", dm, ds);
    librediffusion_jeveration_random_state(h, 5, st.data(), &t);
    librediffusion_jeveration_random_state(h, 5, st2.data(), &t2);
    const bool det = st == st2 && t == t2;
    printf("[random_state] deterministic per seed %s %s\n", det ? "yes" : "no",
           gate(det && std::abs(t_mean - num("t_mean")) < 0.005 && std::abs(t_std - num("t_std")) < 0.005
                && std::abs(s_mean - num("state_mean")) < 0.01 && std::abs(s_std - num("state_std")) < 0.01
                && dm < 0.02 && ds < 0.02));
  }

  // 7. end to end
  {
    printf("\n== end to end\n");
    const char* prompts[] = {"a red fox in a snowy forest, golden hour", "a futuristic city at night with neon lights",
                             "a bowl of ramen on a wooden table", "portrait of an old fisherman, oil painting"};
    std::vector<unsigned char> a((size_t)S * S * 4), b(a.size()), c(a.size());
    for(int i = 0; i < 4; i++)
    {
      librediffusion_jeveration_set_prompt(h, prompts[i]);
      librediffusion_jeveration_set_seed(h, (unsigned long long)i);
      librediffusion_jeveration_set_seed_mode(h, 0);
      librediffusion_jeveration_set_cuda_graph(h, 1);
      if(auto e = librediffusion_jeveration_generate(h, a.data()); e != LIBREDIFFUSION_SUCCESS)
      {
        printf("generate error %d: %s\n", e, librediffusion_jeveration_last_error(h));
        all = false;
        continue;
      }
      librediffusion_jeveration_generate(h, b.data());
      librediffusion_jeveration_set_cuda_graph(h, 0);
      librediffusion_jeveration_generate(h, c.data());
      librediffusion_jeveration_set_cuda_graph(h, 1);
      const bool fixed = a == b, graph_eq = a == c;
      librediffusion_jeveration_set_seed_mode(h, 1);
      librediffusion_jeveration_generate(h, b.data());
      librediffusion_jeveration_generate(h, c.data());
      const bool advances = b != c;
      write_png(O + "/e2e_" + std::to_string(i) + ".png", a, S, S);
      write_png(O + "/e2e_" + std::to_string(i) + "_next.png", c, S, S);
      printf("[e2e %d] fixed-seed repeat identical %s, graph == no-graph %s, advance mode differs %s %s\n", i,
             fixed ? "yes" : "no", graph_eq ? "yes" : "no", advances ? "yes" : "no",
             gate(fixed && graph_eq && advances));
    }
  }

  // precision switching on one handle: bf16 -> fp8 -> bf16 gives the bf16 image back
  if(librediffusion_jeveration_has_fp8(h))
  {
    printf("\n== precision switching\n");
    std::vector<unsigned char> a((size_t)S * S * 4), b(a.size()), c(a.size());
    librediffusion_jeveration_set_prompt(h, "a red fox in a snowy forest, golden hour");
    librediffusion_jeveration_set_seed(h, 0);
    librediffusion_jeveration_set_seed_mode(h, 0);
    librediffusion_jeveration_set_cuda_graph(h, 1);
    const bool s0 = librediffusion_jeveration_set_fp8(h, 0) == LIBREDIFFUSION_SUCCESS;
    const bool g0 = librediffusion_jeveration_generate(h, a.data()) == LIBREDIFFUSION_SUCCESS;
    const bool s1 = librediffusion_jeveration_set_fp8(h, 1) == LIBREDIFFUSION_SUCCESS
                    && librediffusion_jeveration_get_fp8(h) == 1;
    const bool g1 = librediffusion_jeveration_generate(h, b.data()) == LIBREDIFFUSION_SUCCESS;
    const bool s2 = librediffusion_jeveration_set_fp8(h, 0) == LIBREDIFFUSION_SUCCESS
                    && librediffusion_jeveration_get_fp8(h) == 0;
    const bool g2 = librediffusion_jeveration_generate(h, c.data()) == LIBREDIFFUSION_SUCCESS;
    printf("[precision] bf16 -> fp8 -> bf16: fp8 differs %s, bf16 image back %s %s\n", a != b ? "yes" : "no",
           a == c ? "yes" : "no", gate(s0 && g0 && s1 && g1 && s2 && g2 && a != b && a == c));
    librediffusion_jeveration_set_fp8(h, fp8);
  }

  librediffusion_jeveration_destroy(h);
  printf("\n=== JEVERATION GATE: %s ===\n", all ? "PASS" : "FAIL");
  return all ? 0 : 3;
}
