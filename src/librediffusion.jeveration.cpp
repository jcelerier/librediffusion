/**
 * Jeveration. Text-to-image, per frame: random state (masked / random-code positions + noise) ->
 * decide engine (Qwen3.5 backbone + heads: logits over 8192 codes for 128 positions) -> Gumbel-max
 * sample -> decoder engine (TA-TiTok, reads the CLIP text guidance) -> RGBA8. The prompt only feeds the
 * token ids and the text guidance, both cached on the device.
 * Image-to-image: the source frame goes through the vision engine (Qwen3.5 vision tower), its tokens
 * fill the image slots of a static left-padded prefix in decide_i2i, and the source decoder reads the
 * codes, the decoder text and the source. The i2i engines load on first use.
 */
#include "librediffusion.jeveration.hpp"

#include "kernels.hpp"
#include "model_cache.hpp"
#include "out_of_memory.hpp"
#include "clip_tokenizer_c.h"
#include "qwen_tokenizer_c.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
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
const char* kI2IHead = "<|im_start|>user\n<|vision_start|>";
const char* kI2IMid = "<|vision_end|>";
const std::vector<int32_t> kI2IHeadIds{248045, 846, 198, 248053};
const std::vector<int32_t> kI2IMidIds{248054};
constexpr int kVisGrid = 16;

// config.py: I2I_INSTRUCTIONS (three wordings), STYLE_PREFIX, STYLE_INSTRUCTIONS, DECODER_TASK_ID
const char* const kHedWordings[3]
    = {"Generate an image that follows this soft edge map. {cap}",
       "Render a picture with the structure of these soft edges. {cap}",
       "Create an image whose contours match this HED edge map. {cap}"};
const char* const kDepthWordings[3]
    = {"Generate an image with this depth map. {cap}",
       "Render a picture whose depth layout matches this depth map. {cap}",
       "Create an image that follows this depth map (bright is near). {cap}"};
const char* const kColorizeWordings[3]
    = {"Colorize this black-and-white photo.", "Add natural colors to this grayscale image.",
       "Turn this grayscale picture into a color image."};
const char* kStylePrefix = "Edit the image: ";
const char* const kStyles[3]
    = {"Convert this image into a clean modern anime illustration, keep the same composition.",
       "Transform this photo into a Studio Ghibli style anime illustration, keep the same composition and "
       "subjects.",
       "Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, "
       "visible paper texture, light pencil lines. Keep the same composition, people and objects in the "
       "same places."};
int32_t decoder_task_id(int task)
{
  switch(task)
  {
    case kJevHed:
      return 1;
    case kJevDepth:
      return 2;
    case kJevColorize:
      return 3;
    default:
      return 4;
  }
}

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
  return {dir + "/decide.engine",       dir + "/clip_text.engine",   dir + "/decoder.engine",
          dir + "/random_state.safetensors", dir + "/tokenizer.json", dir + "/vision.engine",
          dir + "/decide_i2i.engine",   dir + "/source_decoder.engine",
          dir + "/decide_fp8.engine",   dir + "/decide_i2i_fp8.engine"};
}

std::pair<std::string, std::string>
jeveration_i2i_texts(int task, const std::string& caption, int wording)
{
  if(task <= kJevTextToImage || task >= kJevTaskCount)
    throw std::invalid_argument("not an image-to-image task: " + std::to_string(task));
  if(wording < 0 || wording > 2)
    throw std::invalid_argument("wording must be 0, 1 or 2");
  if(task <= kJevWatercolor)
  {
    const std::string text = kStyles[task - kJevAnime];
    return {kStylePrefix + text, text};
  }
  if(task == kJevColorize)
    return {kColorizeWordings[wording], kColorizeWordings[wording]};
  if(task == kJevStyle)
    return {kStylePrefix + caption, caption};
  std::string ins = (task == kJevHed ? kHedWordings : kDepthWordings)[wording];
  ins.replace(ins.find("{cap}"), 5, caption);
  return {ins, caption};
}

void JeverationPipeline::Graph::reset()
{
  if(exec)
    cudaGraphExecDestroy(exec);
  if(graph)
    cudaGraphDestroy(graph);
  exec = nullptr;
  graph = nullptr;
  failed = false;
}

JeverationPipeline::JeverationPipeline(const JeverationPaths& p)
    : paths_{p}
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
    i2i_head_ids_ = encode_plain(tok_, kI2IHead, 64);
    i2i_mid_ids_ = encode_plain(tok_, kI2IMid, 64);
    if(head_ids_ != kHeadIds || tail_ids_ != kTailIds || pad_id_ != 248044
       || i2i_head_ids_ != kI2IHeadIds || i2i_mid_ids_ != kI2IMidIds)
      throw std::runtime_error("jeveration: " + p.tokenizer + " is not the Qwen3.5 tokenizer");

    const auto mask_emb = read_safetensor(p.random_state, "mask_emb", kJevCodeDim);
    const auto codebook = read_safetensor(p.random_state, "codebook_std", (size_t)kJevVocab * kJevCodeDim);

    clip_ = std::make_unique<JeverationEngine>(
        p.clip_text, std::initializer_list<std::pair<const char*, DT>>{
                         {"ids", DT::kINT32}, {"text_guidance", DT::kFLOAT}});
    decoder_ = std::make_unique<JeverationEngine>(
        p.decoder, std::initializer_list<std::pair<const char*, DT>>{
                       {"codes", DT::kINT32}, {"text_guidance", DT::kFLOAT}, {"image", DT::kFLOAT}});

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
    i2i_ids_ = dev_alloc<int32_t>(kJevI2IPrefixLen);
    i2i_mask_ = dev_alloc<int32_t>(kJevI2IPrefixLen);
    image_pos_ = dev_alloc<int32_t>(kJevI2IPrefixLen);
    positions_ = dev_alloc<int32_t>(3 * kJevI2IPositions);
    task_id_ = dev_alloc<int32_t>(1);
    src_rgba_ = dev_alloc<unsigned char>((size_t)4 * kJevImageSize * kJevImageSize);
    source_ = dev_alloc<float>((size_t)3 * kJevImageSize * kJevImageSize);
    vis_ = dev_alloc<uint16_t>((size_t)kJevVisTokens * kJevVisDim);
    check(cudaMemset(task_id_, 0, 4), "memset");
    check(cudaMemset(src_rgba_, 0, (size_t)4 * kJevImageSize * kJevImageSize), "memset");
    params_ = dev_alloc<JeverationParams>(1);
    check(cudaMallocHost(&params_host_, sizeof(JeverationParams)), "cudaMallocHost");
    *params_host_ = {1, 1.f};
    check(cudaMemcpy(params_, params_host_, sizeof(JeverationParams), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(tg_, 0, (size_t)kJevClipLen * kJevClipDim * 4), "memset");

    clip_->bind("ids", clip_ids_, {1, kJevClipLen});
    clip_->bind("text_guidance", tg_, {1, kJevClipLen, kJevClipDim});
    decoder_->bind("codes", codes_, {1, kJevCodes});
    decoder_->bind("text_guidance", tg_, {1, kJevClipLen, kJevClipDim});
    decoder_->bind("image", image_, {1, 3, kJevImageSize, kJevImageSize});
    // decide loads on first use, at the precision selected by then
    if(std::error_code ec; !std::filesystem::is_regular_file(p.decide, ec))
      throw std::runtime_error("jeveration: cannot find " + p.decide);
    bind_activations();
  }
  catch(...)
  {
    free_all();
    throw;
  }
}

JeverationPipeline::~JeverationPipeline() { free_all(); }

void JeverationPipeline::load_decide_t2i()
{
  using DT = nvinfer1::DataType;
  graph_t2i_.reset();
  decide_ = std::make_unique<JeverationEngine>(
      fp8_ ? paths_.decide_fp8 : paths_.decide, std::initializer_list<std::pair<const char*, DT>>{
                         {"input_ids", DT::kINT32}, {"attention_mask", DT::kINT32},
                         {"state", DT::kFLOAT}, {"t", DT::kFLOAT}, {"logits", DT::kFLOAT}});
  decide_->bind("input_ids", ids_, {1, kJevPromptLen});
  decide_->bind("attention_mask", mask_, {1, kJevPromptLen});
  decide_->bind("state", state_, {1, kJevCodes, kJevCodeDim});
  decide_->bind("t", t_, {1});
  decide_->bind("logits", logits_, {1, kJevCodes, kJevVocab});
}

void JeverationPipeline::load_i2i_engines()
{
  using DT = nvinfer1::DataType;
  constexpr int S = kJevImageSize;
  graph_i2i_.reset();
  vision_ = std::make_unique<JeverationEngine>(
      paths_.vision, std::initializer_list<std::pair<const char*, DT>>{
                         {"source", DT::kFLOAT}, {"vis", DT::kBF16}});
  vision_->bind("source", source_, {1, 3, S, S});
  vision_->bind("vis", vis_, {1, kJevVisTokens, kJevVisDim});
  src_decoder_ = std::make_unique<JeverationEngine>(
      paths_.source_decoder, std::initializer_list<std::pair<const char*, DT>>{
                                 {"codes", DT::kINT32}, {"text_guidance", DT::kFLOAT},
                                 {"source", DT::kFLOAT}, {"task", DT::kINT32}, {"image", DT::kFLOAT}});
  src_decoder_->bind("codes", codes_, {1, kJevCodes});
  src_decoder_->bind("text_guidance", tg_, {1, kJevClipLen, kJevClipDim});
  src_decoder_->bind("source", source_, {1, 3, S, S});
  src_decoder_->bind("task", task_id_, {1});
  src_decoder_->bind("image", image_, {1, 3, S, S});
  decide_i2i_ = std::make_unique<JeverationEngine>(
      fp8_ ? paths_.decide_i2i_fp8 : paths_.decide_i2i, std::initializer_list<std::pair<const char*, DT>>{
                             {"input_ids", DT::kINT32}, {"attention_mask", DT::kINT32},
                             {"image_pos", DT::kINT32}, {"vis", DT::kBF16},
                             {"position_ids", DT::kINT32}, {"state", DT::kFLOAT},
                             {"t", DT::kFLOAT}, {"logits", DT::kFLOAT}});
  decide_i2i_->bind("input_ids", i2i_ids_, {1, kJevI2IPrefixLen});
  decide_i2i_->bind("attention_mask", i2i_mask_, {1, kJevI2IPrefixLen});
  decide_i2i_->bind("image_pos", image_pos_, {1, kJevI2IPrefixLen});
  decide_i2i_->bind("vis", vis_, {1, kJevVisTokens, kJevVisDim});
  decide_i2i_->bind("position_ids", positions_, {3, kJevI2IPositions});
  decide_i2i_->bind("state", state_, {1, kJevCodes, kJevCodeDim});
  decide_i2i_->bind("t", t_, {1});
  decide_i2i_->bind("logits", logits_, {1, kJevCodes, kJevVocab});
}

void JeverationPipeline::bind_activations()
{
  int64_t need = 256;
  for(auto* e : {decide_.get(), clip_.get(), decoder_.get(), vision_.get(), decide_i2i_.get(),
                 src_decoder_.get()})
    if(e)
      need = std::max(need, e->activation_bytes());
  if(need > activation_bytes_)
  {
    graph_t2i_.reset();
    graph_i2i_.reset();
    if(activations_)
      cudaFree(activations_); // waits for the device
    activations_ = nullptr;
    activation_bytes_ = 0;
    if(const cudaError_t e = cudaMalloc(&activations_, need); e != cudaSuccess)
    {
      cudaGetLastError();
      activations_ = nullptr;
      if(e == cudaErrorMemoryAllocation)
        throw device_out_of_memory("jeveration: " + std::to_string(need) + " bytes of activations");
      check(e, "cudaMalloc activations");
    }
    activation_bytes_ = need;
  }
  // the engines never run concurrently: one buffer
  for(auto* e : {decide_.get(), clip_.get(), decoder_.get(), vision_.get(), decide_i2i_.get(),
                 src_decoder_.get()})
    if(e)
      e->set_activations(activations_, activation_bytes_);
}

bool JeverationPipeline::has_i2i_files() const
{
  namespace fs = std::filesystem;
  std::error_code ec;
  return fs::is_regular_file(paths_.vision, ec) && fs::is_regular_file(paths_.decide_i2i, ec)
         && fs::is_regular_file(paths_.source_decoder, ec);
}

bool JeverationPipeline::has_fp8_files() const
{
  namespace fs = std::filesystem;
  std::error_code ec;
  return fs::is_regular_file(paths_.decide_fp8, ec)
         && (!has_i2i_files() || fs::is_regular_file(paths_.decide_i2i_fp8, ec));
}

void JeverationPipeline::set_fp8(bool on)
{
  if(on == fp8_)
    return;
  if(on && !has_fp8_files())
    throw std::runtime_error("jeveration: this bundle has no FP8 decide engines");
  graph_t2i_.reset();
  graph_i2i_.reset();
  decide_.reset();
  decide_i2i_.reset();
  vision_.reset();
  src_decoder_.reset();
  fp8_ = on;
}

void JeverationPipeline::load_i2i()
{
  if(decide_i2i_)
    return;
  if(!has_i2i_files())
    throw std::runtime_error(
        "jeveration: this bundle has no image-to-image engines (vision.engine, decide_i2i.engine, "
        "source_decoder.engine); rebuild it with train-lora.py --type jeveration");
  try
  {
    load_i2i_engines();
    bind_activations();
  }
  catch(const std::bad_alloc&)
  {
    vision_.reset();
    decide_i2i_.reset();
    src_decoder_.reset();
    if(!decide_)
      throw;
    fprintf(stderr, "jeveration: out of device memory, unloading the text-to-image decide engine\n");
    graph_t2i_.reset();
    decide_.reset(); // the engine cache can evict it now
    load_i2i_engines();
    bind_activations();
  }
}

void JeverationPipeline::load_t2i()
{
  if(decide_)
    return;
  try
  {
    load_decide_t2i();
    bind_activations();
  }
  catch(const std::bad_alloc&)
  {
    decide_.reset();
    if(!decide_i2i_)
      throw;
    fprintf(stderr, "jeveration: out of device memory, unloading the image-to-image engines\n");
    graph_i2i_.reset();
    vision_.reset();
    decide_i2i_.reset();
    src_decoder_.reset();
    load_decide_t2i();
    bind_activations();
  }
}

void JeverationPipeline::free_all()
{
  graph_t2i_.reset();
  graph_i2i_.reset();
  // contexts before their activation memory
  decide_.reset();
  clip_.reset();
  decoder_.reset();
  vision_.reset();
  decide_i2i_.reset();
  src_decoder_.reset();
  for(void* p : {(void*)activations_, (void*)mask_emb_, (void*)codebook_std_, (void*)ids_,
                 (void*)mask_, (void*)clip_ids_, (void*)codes_, (void*)tg_, (void*)state_,
                 (void*)t_, (void*)logits_, (void*)image_, (void*)rgba_, (void*)params_,
                 (void*)i2i_ids_, (void*)i2i_mask_, (void*)image_pos_, (void*)positions_,
                 (void*)task_id_, (void*)src_rgba_, (void*)src_stage_, (void*)source_, vis_})
    if(p)
      cudaFree(p);
  activations_ = nullptr;
  src_stage_ = nullptr;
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
  clip_ids(prompt, t.clip);
  return t;
}

JeverationI2ITokens
JeverationPipeline::tokenize_i2i(int task, const std::string& caption, int wording) const
{
  const auto [instruction, decoder_text] = jeveration_i2i_texts(task, caption, wording);
  JeverationI2ITokens t{};
  const auto body = encode_plain(tok_, instruction.c_str(), kJevMaxPromptTokens);
  constexpr int P = kJevI2IPrefixLen;
  const int n_head = (int)i2i_head_ids_.size();
  const int n = n_head + kJevVisTokens + (int)i2i_mid_ids_.size() + (int)body.size()
                + (int)tail_ids_.size();
  const int pad = P - n;
  std::vector<int32_t> row = i2i_head_ids_;
  row.insert(row.end(), kJevVisTokens, 0);
  row.insert(row.end(), i2i_mid_ids_.begin(), i2i_mid_ids_.end());
  row.insert(row.end(), body.begin(), body.end());
  row.insert(row.end(), tail_ids_.begin(), tail_ids_.end());
  // prompts.build_prefix: text positions 0..s-1, the image at (s, s+row, s+col), text resumes at
  // s + max(grid); model.decide: the decision tokens continue after the last prefix position
  int32_t* pt = t.positions;
  int32_t* ph = t.positions + kJevI2IPositions;
  int32_t* pw = t.positions + 2 * kJevI2IPositions;
  for(int i = 0; i < P; ++i)
  {
    const int k = i - pad;
    t.ids[i] = k < 0 ? pad_id_ : row[k];
    t.mask[i] = k < 0 ? 0 : 1;
    t.image_pos[i] = (k >= n_head && k < n_head + kJevVisTokens) ? k - n_head : -1;
    if(k < 0)
      pt[i] = ph[i] = pw[i] = 0;
    else if(k < n_head)
      pt[i] = ph[i] = pw[i] = k;
    else if(k < n_head + kJevVisTokens)
    {
      const int v = k - n_head;
      pt[i] = n_head;
      ph[i] = n_head + v / kVisGrid;
      pw[i] = n_head + v % kVisGrid;
    }
    else
      pt[i] = ph[i] = pw[i] = n_head + kVisGrid + (k - n_head - kJevVisTokens);
  }
  const int last = pt[P - 1];
  for(int i = 0; i < kJevCodes; ++i)
    pt[P + i] = ph[P + i] = pw[P + i] = last + 1 + i;
  t.instruction_tokens = (int)body.size();
  t.decoder_task = decoder_task_id(task);
  clip_ids(decoder_text, t.clip);
  return t;
}

void JeverationPipeline::clip_ids(const std::string& text, int32_t* out)
{
  // open_clip: SOT + text + EOT cut to 77 with EOT last, zero padded
  if(clip_tokenizer_encode_with_padding(text.c_str(), out, 0) != kJevClipLen)
    throw std::runtime_error("jeveration: CLIP tokenizer failed");
  if(std::find(out, out + kJevClipLen, kClipEot) == out + kJevClipLen)
    out[kJevClipLen - 1] = kClipEot;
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

void JeverationPipeline::upload_i2i_tokens(const JeverationI2ITokens& t, cudaStream_t stream)
{
  check(cudaMemcpyAsync(i2i_ids_, t.ids, sizeof(t.ids), cudaMemcpyHostToDevice, stream), "upload ids");
  check(cudaMemcpyAsync(i2i_mask_, t.mask, sizeof(t.mask), cudaMemcpyHostToDevice, stream), "upload mask");
  check(cudaMemcpyAsync(image_pos_, t.image_pos, sizeof(t.image_pos), cudaMemcpyHostToDevice, stream),
        "upload image_pos");
  check(cudaMemcpyAsync(positions_, t.positions, sizeof(t.positions), cudaMemcpyHostToDevice, stream),
        "upload positions");
  check(cudaMemcpyAsync(clip_ids_, t.clip, sizeof(t.clip), cudaMemcpyHostToDevice, stream), "upload clip ids");
  check(cudaMemcpyAsync(task_id_, &t.decoder_task, 4, cudaMemcpyHostToDevice, stream), "upload task");
  check(cudaStreamSynchronize(stream), "upload tokens");
}

void JeverationPipeline::set_source(
    const void* rgba, int W, int H, size_t pitch, bool on_device, cudaStream_t stream)
{
  if(!rgba || W <= 0 || H <= 0 || pitch < (size_t)W * 4 || pitch % 4)
    throw std::invalid_argument("source: bad size or pitch");
  const unsigned char* src = static_cast<const unsigned char*>(rgba);
  if(on_device)
  {
    if((uintptr_t)src % 4)
      throw std::invalid_argument("source: device pointer not 4-byte aligned");
  }
  else
  {
    const size_t bytes = pitch * (size_t)H;
    if(bytes > src_stage_bytes_)
    {
      check(cudaStreamSynchronize(stream), "stage");
      if(src_stage_)
        cudaFree(src_stage_);
      src_stage_ = nullptr;
      src_stage_bytes_ = 0;
      src_stage_ = dev_alloc<unsigned char>(bytes);
      src_stage_bytes_ = bytes;
    }
    check(cudaMemcpyAsync(src_stage_, src, bytes, cudaMemcpyHostToDevice, stream), "upload source");
    src = src_stage_;
  }
  launch_jeveration_fit_source(src, W, H, pitch, src_rgba_, kJevImageSize, stream);
  check(cudaGetLastError(), "fit source");
}

void JeverationPipeline::source_to_unit(cudaStream_t stream)
{
  launch_jeveration_source_to_unit(src_rgba_, task_id_, source_, kJevImageSize * kJevImageSize, stream);
}

void JeverationPipeline::vision(cudaStream_t stream) { vision_->run(stream); }

void JeverationPipeline::decide_i2i(cudaStream_t stream) { decide_i2i_->run(stream); }

void JeverationPipeline::decode_source(cudaStream_t stream) { src_decoder_->run(stream); }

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

void JeverationPipeline::run_frame_i2i(cudaStream_t stream)
{
  random_state(stream);
  source_to_unit(stream);
  vision(stream);
  decide_i2i(stream);
  sample(nullptr, stream);
  decode_source(stream);
  to_rgba(stream);
}

void JeverationPipeline::frame(bool use_graph, cudaStream_t stream)
{
  load_t2i();
  graphed(graph_t2i_, use_graph, stream, &JeverationPipeline::run_frame);
}

void JeverationPipeline::frame_i2i(bool use_graph, cudaStream_t stream)
{
  load_i2i();
  graphed(graph_i2i_, use_graph, stream, &JeverationPipeline::run_frame_i2i);
}

void JeverationPipeline::graphed(
    Graph& g, bool use_graph, cudaStream_t stream, void (JeverationPipeline::*run)(cudaStream_t))
{
  if(!use_graph || g.failed)
    return (this->*run)(stream);
  if(g.exec)
  {
    check(cudaGraphLaunch(g.exec, stream), "cudaGraphLaunch");
    return;
  }

  // TRT needs a real enqueue before capture; it also produces this frame
  (this->*run)(stream);
  check(cudaStreamSynchronize(stream), "warm frame");
  if(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
  {
    cudaGetLastError();
    g.failed = true;
    return;
  }
  bool ok = true;
  try
  {
    (this->*run)(stream);
  }
  catch(const std::exception& e)
  {
    ok = false;
    fprintf(stderr, "jeveration: CUDA graph capture failed (%s); using per-call enqueue\n", e.what());
  }
  const cudaError_t end = cudaStreamEndCapture(stream, &g.graph);
  if(!ok || end != cudaSuccess || !g.graph || cudaGraphInstantiate(&g.exec, g.graph, 0) != cudaSuccess)
  {
    cudaGetLastError();
    g.reset();
    g.failed = true;
  }
}

} // namespace librediffusion
