/**
 * Jeveration sustained-generation fps: back-to-back frames for a fixed wall-clock window per mode.
 *
 * Usage: jeveration_fps_harness <bundle_dir> [seconds=15] [frames_dir]
 * Modes: cached prompt with / without the CUDA graph, host vs device output, and the prompt re-encoded
 * every frame (two prompts alternating, i.e. no per-prompt cache).
 * frames_dir (prep_fps_frames.py: {src,hed,depth}/NNNN.rgba, 512x512 RGBA): image-to-image per task,
 * a new source frame every generated frame (host source + host output, and device source + output).
 * JEV_FP8=1 runs the FP8 decide engines.
 */
#include "librediffusion_c.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

struct Mode
{
  const char* name;
  bool graph, device_out, recode;
};

struct Timing
{
  size_t frames;
  double fps, p50, p99, max;
};

template <typename F>
static Timing measure(double seconds, F&& step)
{
  std::vector<double> ms;
  const auto start = clk::now();
  auto last = start;
  while(std::chrono::duration<double>(last - start).count() < seconds)
  {
    if(!step(ms.size()))
      return {};
    const auto now = clk::now();
    ms.push_back(std::chrono::duration<double, std::milli>(now - last).count());
    last = now;
  }
  std::vector<double> s = ms;
  std::sort(s.begin(), s.end());
  auto pct = [&](double p) { return s[std::min(s.size() - 1, (size_t)(p * (s.size() - 1) + 0.5))]; };
  const double total = std::chrono::duration<double>(last - start).count();
  return {ms.size(), ms.size() / total, pct(0.5), pct(0.99), s.back()};
}

static std::vector<std::vector<unsigned char>> load_frames(const std::string& dir)
{
  std::vector<std::string> files;
  for(auto& e : std::filesystem::directory_iterator(dir))
    files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  std::vector<std::vector<unsigned char>> out;
  for(auto& f : files)
  {
    std::ifstream in(f, std::ios::binary);
    out.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>{});
    if(out.back().size() != (size_t)512 * 512 * 4)
      out.pop_back();
  }
  return out;
}

int main(int argc, char** argv)
{
  if(argc < 2)
  {
    fprintf(stderr, "usage: jeveration_fps_harness <bundle_dir> [seconds=15]\n");
    return 1;
  }
  const double seconds = argc > 2 ? std::atof(argv[2]) : 15.0;
  size_t free0 = 0, free1 = 0, total = 0;
  cudaMemGetInfo(&free0, &total);
  auto h = librediffusion_jeveration_create(argv[1], 0);
  if(!h)
    return 2;
  const bool fp8 = std::getenv("JEV_FP8") && std::atoi(std::getenv("JEV_FP8")) != 0;
  if(fp8)
  {
    if(librediffusion_jeveration_set_fp8(h, 1) != LIBREDIFFUSION_SUCCESS)
    {
      fprintf(stderr, "set_fp8: %s\n", librediffusion_jeveration_last_error(h));
      return 2;
    }
  }
  printf("precision: %s\n", fp8 ? "fp8" : "bf16");
  const char* prompts[2] = {"a red fox in a snowy forest, golden hour", "a futuristic city at night with neon lights"};
  std::vector<unsigned char> host((size_t)512 * 512 * 4);
  librediffusion_jeveration_set_prompt(h, prompts[0]);
  librediffusion_jeveration_generate(h, host.data()); // loads the decide engine
  cudaMemGetInfo(&free1, &total);
  printf("device memory used by the pipeline: %.0f MiB\n", (double)(free0 - free1) / (1 << 20));
  void* dev = nullptr;
  cudaMalloc(&dev, host.size());
  librediffusion_jeveration_set_seed_mode(h, 1);

  const Mode modes[] = {
      {"cached prompt, CUDA graph, host RGBA", true, false, false},
      {"cached prompt, CUDA graph, device RGBA", true, true, false},
      {"cached prompt, no graph, host RGBA", false, false, false},
      {"prompt re-encoded every frame, CUDA graph, host RGBA", true, false, true},
  };
  int rc = 0;
  for(const auto& m : modes)
  {
    librediffusion_jeveration_set_cuda_graph(h, m.graph);
    librediffusion_jeveration_set_prompt(h, prompts[0]);
    for(int i = 0; i < 10; i++) // warm-up, graph capture
      librediffusion_jeveration_generate(h, host.data());
    std::vector<double> ms;
    const auto start = clk::now();
    auto last = start;
    long n = 0;
    while(std::chrono::duration<double>(last - start).count() < seconds)
    {
      if(m.recode)
        librediffusion_jeveration_set_prompt(h, prompts[++n & 1]);
      const auto e = m.device_out ? librediffusion_jeveration_generate_dev(h, dev)
                                  : librediffusion_jeveration_generate(h, host.data());
      if(e != LIBREDIFFUSION_SUCCESS)
      {
        fprintf(stderr, "generate failed: %s\n", librediffusion_jeveration_last_error(h));
        rc = 3;
        break;
      }
      const auto now = clk::now();
      ms.push_back(std::chrono::duration<double, std::milli>(now - last).count());
      last = now;
    }
    std::vector<double> s = ms;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) { return s[std::min(s.size() - 1, (size_t)(p * (s.size() - 1) + 0.5))]; };
    const double total = std::chrono::duration<double>(last - start).count();
    printf("%-55s frames %5zu  avg %.2f fps  p50 %.2f ms  p99 %.2f ms (p99 fps %.1f)  max %.2f ms\n", m.name,
           ms.size(), ms.size() / total, pct(0.5), pct(0.99), 1000.0 / pct(0.99), s.back());
    fflush(stdout);
  }
  if(argc > 3 && rc == 0)
  {
    struct Task
    {
      const char* name;
      int id;
      const char* frames;
      const char* caption;
    };
    const Task tasks[] = {{"anime", 1, "src", ""}, {"ghibli", 2, "src", ""}, {"watercolor", 3, "src", ""},
                          {"colorize", 4, "src", ""},
                          {"hed", 5, "hed", "a man walking down a city street, cinematic photo"},
                          {"depth", 6, "depth", "a man walking down a city street, cinematic photo"}};
    size_t f0 = 0, f1 = 0;
    cudaMemGetInfo(&f0, &total);
    if(librediffusion_jeveration_set_task(h, 1, 0) != LIBREDIFFUSION_SUCCESS)
    {
      fprintf(stderr, "set_task: %s\n", librediffusion_jeveration_last_error(h));
      rc = 4;
    }
    cudaMemGetInfo(&f1, &total);
    printf("\nimage-to-image engines: +%.0f MiB (device used now %.0f MiB of %.0f)\n", ((double)f0 - (double)f1) / (1 << 20),
           (double)(total - f1) / (1 << 20), (double)total / (1 << 20));
    for(const auto& t : tasks)
    {
      if(rc)
        break;
      const auto frames = load_frames(std::string(argv[3]) + "/" + t.frames);
      if(frames.empty())
      {
        fprintf(stderr, "no frames in %s/%s\n", argv[3], t.frames);
        rc = 5;
        break;
      }
      std::vector<void*> dframes(frames.size());
      for(size_t i = 0; i < frames.size(); i++)
      {
        cudaMalloc(&dframes[i], frames[i].size());
        cudaMemcpy(dframes[i], frames[i].data(), frames[i].size(), cudaMemcpyHostToDevice);
      }
      librediffusion_jeveration_set_task(h, t.id, 0);
      librediffusion_jeveration_set_prompt(h, t.caption);
      librediffusion_jeveration_set_cuda_graph(h, 1);
      for(int dev_io = 0; dev_io < 2; dev_io++)
      {
        auto step = [&](size_t n) {
          const size_t k = n % frames.size();
          const auto e1 = dev_io ? librediffusion_jeveration_set_source_dev(h, dframes[k], 512, 512, 0)
                                 : librediffusion_jeveration_set_source(h, frames[k].data(), 512, 512);
          const auto e2 = dev_io ? librediffusion_jeveration_generate_dev(h, dev)
                                 : librediffusion_jeveration_generate(h, host.data());
          if(e1 != LIBREDIFFUSION_SUCCESS || e2 != LIBREDIFFUSION_SUCCESS)
          {
            fprintf(stderr, "i2i failed: %s\n", librediffusion_jeveration_last_error(h));
            return false;
          }
          return true;
        };
        for(size_t i = 0; i < 10; i++)
          step(i);
        const Timing m = measure(seconds, step);
        if(!m.frames)
        {
          rc = 6;
          break;
        }
        char name[96];
        snprintf(name, sizeof name, "i2i %s, %zu changing frames, %s", t.name, frames.size(),
                 dev_io ? "device source + RGBA" : "host source + RGBA");
        printf("%-55s frames %5zu  avg %.2f fps  p50 %.2f ms  p99 %.2f ms (p99 fps %.1f)  max %.2f ms\n", name,
               m.frames, m.fps, m.p50, m.p99, 1000.0 / m.p99, m.max);
        fflush(stdout);
      }
      for(void* p : dframes)
        cudaFree(p);
    }
    size_t f2 = 0;
    cudaMemGetInfo(&f2, &total);
    printf("device memory used by the process after the image-to-image runs: %.0f MiB\n",
           (double)(total - f2) / (1 << 20));
  }
  cudaFree(dev);
  librediffusion_jeveration_destroy(h);
  return rc;
}
