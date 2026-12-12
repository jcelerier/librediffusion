/**
 * Jeveration sustained-generation fps: back-to-back frames for a fixed wall-clock window per mode.
 *
 * Usage: jeveration_fps_harness <bundle_dir> [seconds=15]
 * Modes: cached prompt with / without the CUDA graph, host vs device output, and the prompt re-encoded
 * every frame (two prompts alternating, i.e. no per-prompt cache).
 */
#include "librediffusion_c.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

struct Mode
{
  const char* name;
  bool graph, device_out, recode;
};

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
  cudaMemGetInfo(&free1, &total);
  printf("device memory used by the pipeline: %.0f MiB\n", (double)(free0 - free1) / (1 << 20));
  const char* prompts[2] = {"a red fox in a snowy forest, golden hour", "a futuristic city at night with neon lights"};
  std::vector<unsigned char> host((size_t)512 * 512 * 4);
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
  cudaFree(dev);
  librediffusion_jeveration_destroy(h);
  return rc;
}
