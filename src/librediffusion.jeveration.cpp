/**
 * Jeveration text-to-image. Per frame: random state (masked / random-code positions + noise) ->
 * decide engine (Qwen3.5 backbone + heads: logits over 8192 codes for 128 positions) -> Gumbel-max
 * sample -> decoder engine (TA-TiTok, reads the CLIP text guidance) -> RGBA8. The prompt only feeds the
 * token ids and the text guidance, both cached on the device.
 */
#include "librediffusion.jeveration.hpp"

#include "kernels.hpp"
#include "model_cache.hpp"
#include "clip_tokenizer_c.h"
#include "qwen_tokenizer_c.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace librediffusion
{

namespace
{
const char* kHead = "<|im_start|>user\nGenerate an image: ";
const char* kTail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const std::vector<int32_t> kHeadIds{248045, 846, 198, 30097, 449, 2099, 25, 220};
const std::vector<int32_t> kTailIds{248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271};
constexpr int32_t kClipEot = 49407;

void check(cudaError_t e, const char* what)
{
  if(e != cudaSuccess)
    throw std::runtime_error(std::string("jeveration: ") + what + ": " + cudaGetErrorString(e));
}

template <typename T>
T* dev_alloc(size_t n)
{
  void* p = nullptr;
  check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
  return static_cast<T*>(p);
}

nvinfer1::DataType tensor_type(const nvinfer1::ICudaEngine* e, const char* name)
{
  for(int i = 0; i < e->getNbIOTensors(); ++i)
    if(std::strcmp(e->getIOTensorName(i), name) == 0)
      return e->getTensorDataType(name);
  throw std::runtime_error(std::string("jeveration: engine has no tensor '") + name + "'");
}

// F32 tensor `name` of a .safetensors file
std::vector<float> read_safetensor(const std::string& path, const std::string& name, size_t count)
{
  std::ifstream f(path, std::ios::binary);
  if(!f)
    throw std::runtime_error("jeveration: cannot open " + path);
  uint64_t hlen = 0;
  f.read((char*)&hlen, 8);
  if(!f || hlen > (64u << 20))
    throw std::runtime_error("jeveration: bad safetensors header in " + path);
  std::string hdr(hlen, '\0');
  f.read(hdr.data(), (std::streamsize)hlen);
  const auto k = hdr.find("\"" + name + "\"");
  if(k == std::string::npos)
    throw std::runtime_error("jeveration: " + path + " has no '" + name + "'");
  const auto end = hdr.find('}', k);
  const std::string obj = hdr.substr(k, end - k);
  if(obj.find("\"F32\"") == std::string::npos)
    throw std::runtime_error("jeveration: '" + name + "' is not F32 in " + path);
  const auto o = obj.find("data_offsets");
  const auto lb = obj.find('[', o);
  if(o == std::string::npos || lb == std::string::npos)
    throw std::runtime_error("jeveration: '" + name + "' has no data_offsets in " + path);
  char* next = nullptr;
  const unsigned long long a = std::strtoull(obj.c_str() + lb + 1, &next, 10);
  const unsigned long long b = std::strtoull(next + 1, nullptr, 10);
  if(b - a != count * sizeof(float))
    throw std::runtime_error("jeveration: '" + name + "' has an unexpected size in " + path);
  std::vector<float> out(count);
  f.seekg((std::streamoff)(8 + hlen + a));
  f.read((char*)out.data(), (std::streamsize)(count * sizeof(float)));
  if(!f)
    throw std::runtime_error("jeveration: truncated " + path);
  return out;
}

std::vector<int32_t> encode_plain(const QwenTokenizerHandle* tok, const char* text, int max_len)
{
  std::vector<int32_t> ids(std::max(max_len, 0));
  const int n = qwen_tokenizer_encode_plain(tok, text, max_len, ids.data());
  if(n < 0)
    throw std::runtime_error("jeveration: tokenizer failed");
  ids.resize(std::min(n, max_len));
  return ids;
}
}

// Static-shape engine; tensors are bound once to the pipeline's fixed buffers.
class JeverationEngine
{
public:
  JeverationEngine(
      const std::string& path,
      std::initializer_list<std::pair<const char*, nvinfer1::DataType>> io)
  {
    engine_ = getCachedEngine(path);
    if(!engine_ || !engine_->isValid())
      throw std::runtime_error("jeveration: failed to load engine: " + path);
    const auto* e = engine_->getEngine();
    for(const auto& [name, type] : io)
      if(tensor_type(e, name) != type)
        throw std::runtime_error(std::string("jeveration: ") + path + ": unexpected type for '" + name + "'");
    context_.reset(engine_->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    if(!context_)
      throw std::runtime_error("jeveration: failed to create context: " + path);
  }

  int64_t activation_bytes() const { return engine_->getEngine()->getDeviceMemorySizeV2(); }
  void set_activations(void* p, int64_t bytes) { context_->setDeviceMemoryV2(p, bytes); }

  void bind(const char* name, const void* p, std::initializer_list<int64_t> shape)
  {
    const auto want = engine_->getEngine()->getTensorShape(name);
    if(want.nbDims != (int)shape.size())
      throw std::runtime_error(std::string("jeveration: rank mismatch for '") + name + "'");
    int i = 0;
    for(int64_t d : shape)
      if(want.d[i++] != d)
        throw std::runtime_error(std::string("jeveration: shape mismatch for '") + name + "'");
    if(!context_->setTensorAddress(name, const_cast<void*>(p)))
      throw std::runtime_error(std::string("jeveration: setTensorAddress failed: ") + name);
  }

  void run(cudaStream_t stream)
  {
    if(!context_->enqueueV3(stream))
      throw std::runtime_error("jeveration: enqueueV3 failed");
  }

private:
  std::shared_ptr<CachedTensorRTEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
};

JeverationPaths JeverationPaths::from_bundle(const std::string& dir)
{
  return {dir + "/decide.engine", dir + "/clip_text.engine", dir + "/decoder.engine",
          dir + "/random_state.safetensors", dir + "/tokenizer.json"};
}

JeverationPipeline::JeverationPipeline(const JeverationPaths& p)
{
  using DT = nvinfer1::DataType;
  try
  {
    tok_ = qwen_tokenizer_open(p.tokenizer.c_str());
    if(!tok_)
      throw std::runtime_error("jeveration: cannot load tokenizer " + p.tokenizer);
    head_ids_ = encode_plain(tok_, kHead, 64);
    tail_ids_ = encode_plain(tok_, kTail, 64);
    pad_id_ = qwen_tokenizer_token_id(tok_, "<|endoftext|>");
    if(head_ids_ != kHeadIds || tail_ids_ != kTailIds || pad_id_ != 248044)
      throw std::runtime_error("jeveration: " + p.tokenizer + " is not the Qwen3.5 tokenizer");

    const auto mask_emb = read_safetensor(p.random_state, "mask_emb", kJevCodeDim);
    const auto codebook = read_safetensor(p.random_state, "codebook_std", (size_t)kJevVocab * kJevCodeDim);

    decide_ = std::make_unique<JeverationEngine>(
        p.decide, std::initializer_list<std::pair<const char*, DT>>{
                      {"input_ids", DT::kINT32}, {"attention_mask", DT::kINT32},
                      {"state", DT::kFLOAT}, {"t", DT::kFLOAT}, {"logits", DT::kFLOAT}});
    clip_ = std::make_unique<JeverationEngine>(
        p.clip_text, std::initializer_list<std::pair<const char*, DT>>{
                         {"ids", DT::kINT32}, {"text_guidance", DT::kFLOAT}});
    decoder_ = std::make_unique<JeverationEngine>(
        p.decoder, std::initializer_list<std::pair<const char*, DT>>{
                       {"codes", DT::kINT32}, {"text_guidance", DT::kFLOAT}, {"image", DT::kFLOAT}});

    // the three never run concurrently: one activation buffer
    const int64_t act = std::max({decide_->activation_bytes(), clip_->activation_bytes(),
                                  decoder_->activation_bytes()});
    check(cudaMalloc(&activations_, std::max<int64_t>(act, 256)), "cudaMalloc activations");
    for(auto* e : {decide_.get(), clip_.get(), decoder_.get()})
      e->set_activations(activations_, act);

    mask_emb_ = dev_alloc<float>(mask_emb.size());
    codebook_std_ = dev_alloc<float>(codebook.size());
    check(cudaMemcpy(mask_emb_, mask_emb.data(), mask_emb.size() * 4, cudaMemcpyHostToDevice), "upload");
    check(cudaMemcpy(codebook_std_, codebook.data(), codebook.size() * 4, cudaMemcpyHostToDevice), "upload");

    ids_ = dev_alloc<int32_t>(kJevPromptLen);
    mask_ = dev_alloc<int32_t>(kJevPromptLen);
    clip_ids_ = dev_alloc<int32_t>(kJevClipLen);
    codes_ = dev_alloc<int32_t>(kJevCodes);
    tg_ = dev_alloc<float>((size_t)kJevClipLen * kJevClipDim);
    state_ = dev_alloc<float>((size_t)kJevCodes * kJevCodeDim);
    t_ = dev_alloc<float>(1);
    logits_ = dev_alloc<float>((size_t)kJevCodes * kJevVocab);
    image_ = dev_alloc<float>((size_t)3 * kJevImageSize * kJevImageSize);
    rgba_ = dev_alloc<unsigned char>((size_t)4 * kJevImageSize * kJevImageSize);
    params_ = dev_alloc<JeverationParams>(1);
    check(cudaMallocHost(&params_host_, sizeof(JeverationParams)), "cudaMallocHost");
    *params_host_ = {1, 1.f};
    check(cudaMemcpy(params_, params_host_, sizeof(JeverationParams), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(tg_, 0, (size_t)kJevClipLen * kJevClipDim * 4), "memset");

    decide_->bind("input_ids", ids_, {1, kJevPromptLen});
    decide_->bind("attention_mask", mask_, {1, kJevPromptLen});
    decide_->bind("state", state_, {1, kJevCodes, kJevCodeDim});
    decide_->bind("t", t_, {1});
    decide_->bind("logits", logits_, {1, kJevCodes, kJevVocab});
    clip_->bind("ids", clip_ids_, {1, kJevClipLen});
    clip_->bind("text_guidance", tg_, {1, kJevClipLen, kJevClipDim});
    decoder_->bind("codes", codes_, {1, kJevCodes});
    decoder_->bind("text_guidance", tg_, {1, kJevClipLen, kJevClipDim});
    decoder_->bind("image", image_, {1, 3, kJevImageSize, kJevImageSize});
  }
  catch(...)
  {
    free_all();
    throw;
  }
}

JeverationPipeline::~JeverationPipeline() { free_all(); }

void JeverationPipeline::free_all()
{
  if(graph_exec_)
    cudaGraphExecDestroy(graph_exec_);
  if(graph_)
    cudaGraphDestroy(graph_);
  graph_exec_ = nullptr;
  graph_ = nullptr;
  // contexts before their activation memory
  decide_.reset();
  clip_.reset();
  decoder_.reset();
  for(void* p : {(void*)activations_, (void*)mask_emb_, (void*)codebook_std_, (void*)ids_,
                 (void*)mask_, (void*)clip_ids_, (void*)codes_, (void*)tg_, (void*)state_,
                 (void*)t_, (void*)logits_, (void*)image_, (void*)rgba_, (void*)params_})
    if(p)
      cudaFree(p);
  activations_ = nullptr;
  if(params_host_)
    cudaFreeHost(params_host_);
  params_host_ = nullptr;
  if(tok_)
    qwen_tokenizer_close(tok_);
  tok_ = nullptr;
}

JeverationTokens JeverationPipeline::tokenize(const std::string& prompt) const
{
  JeverationTokens t{};
  const auto body = encode_plain(tok_, prompt.c_str(), kJevMaxPromptTokens);
  std::vector<int32_t> row = head_ids_;
  row.insert(row.end(), body.begin(), body.end());
  row.insert(row.end(), tail_ids_.begin(), tail_ids_.end());
  const int pad = kJevPromptLen - (int)row.size();
  for(int i = 0; i < kJevPromptLen; ++i)
  {
    t.ids[i] = i < pad ? pad_id_ : row[i - pad];
    t.mask[i] = i < pad ? 0 : 1;
  }
  t.prompt_tokens = (int)body.size();

  // open_clip: SOT + text + EOT cut to 77 with EOT last, zero padded
  if(clip_tokenizer_encode_with_padding(prompt.c_str(), t.clip, 0) != kJevClipLen)
    throw std::runtime_error("jeveration: CLIP tokenizer failed");
  if(std::find(t.clip, t.clip + kJevClipLen, kClipEot) == t.clip + kJevClipLen)
    t.clip[kJevClipLen - 1] = kClipEot;
  return t;
}

void JeverationPipeline::upload_tokens(const JeverationTokens& t, cudaStream_t stream)
{
  // synchronous: `t` may be a temporary
  check(cudaMemcpyAsync(ids_, t.ids, sizeof(t.ids), cudaMemcpyHostToDevice, stream), "upload ids");
  check(cudaMemcpyAsync(mask_, t.mask, sizeof(t.mask), cudaMemcpyHostToDevice, stream), "upload mask");
  check(cudaMemcpyAsync(clip_ids_, t.clip, sizeof(t.clip), cudaMemcpyHostToDevice, stream), "upload clip ids");
  check(cudaStreamSynchronize(stream), "upload tokens");
}

void JeverationPipeline::encode_text(cudaStream_t stream) { clip_->run(stream); }

void JeverationPipeline::set_params(uint64_t seed, float temperature, cudaStream_t stream)
{
  // the previous copy completed: every caller syncs the stream before returning
  *params_host_ = {seed, temperature};
  check(cudaMemcpyAsync(params_, params_host_, sizeof(JeverationParams), cudaMemcpyHostToDevice, stream),
        "upload params");
}

void JeverationPipeline::random_state(cudaStream_t stream)
{
  launch_jeveration_random_state(
      mask_emb_, codebook_std_, params_, kJevMaskProb, kJevStateNoise, state_, t_, stream);
}

void JeverationPipeline::decide(cudaStream_t stream) { decide_->run(stream); }

void JeverationPipeline::sample(const float* uniform, cudaStream_t stream)
{
  launch_jeveration_gumbel(logits_, uniform, params_, codes_, stream);
}

void JeverationPipeline::decode(cudaStream_t stream) { decoder_->run(stream); }

void JeverationPipeline::to_rgba(cudaStream_t stream)
{
  launch_jeveration_to_rgba(image_, rgba_, kJevImageSize, kJevImageSize, stream);
}

void JeverationPipeline::run_frame(cudaStream_t stream)
{
  random_state(stream);
  decide(stream);
  sample(nullptr, stream);
  decode(stream);
  to_rgba(stream);
}

void JeverationPipeline::frame(bool use_graph, cudaStream_t stream)
{
  if(!use_graph || graph_failed_)
    return run_frame(stream);
  if(graph_exec_)
  {
    check(cudaGraphLaunch(graph_exec_, stream), "cudaGraphLaunch");
    return;
  }

  // TRT needs a real enqueue before capture; it also produces this frame
  run_frame(stream);
  check(cudaStreamSynchronize(stream), "warm frame");
  if(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
  {
    cudaGetLastError();
    graph_failed_ = true;
    return;
  }
  bool ok = true;
  try
  {
    run_frame(stream);
  }
  catch(const std::exception& e)
  {
    ok = false;
    fprintf(stderr, "jeveration: CUDA graph capture failed (%s); using per-call enqueue\n", e.what());
  }
  const cudaError_t end = cudaStreamEndCapture(stream, &graph_);
  if(!ok || end != cudaSuccess || !graph_
     || cudaGraphInstantiate(&graph_exec_, graph_, 0) != cudaSuccess)
  {
    cudaGetLastError();
    if(graph_exec_)
      cudaGraphExecDestroy(graph_exec_);
    if(graph_)
      cudaGraphDestroy(graph_);
    graph_exec_ = nullptr;
    graph_ = nullptr;
    graph_failed_ = true;
  }
}

} // namespace librediffusion
