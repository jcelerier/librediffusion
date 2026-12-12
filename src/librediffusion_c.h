/**
 * StreamDiffusion C API
 *
 * C-compatible wrapper for the StreamDiffusion C++/CUDA library.
 * Provides ABI-stable interface for cross-compiler compatibility on Windows
 * (supports both MSVC cl.exe and MinGW).
 *
 * Usage:
 *   1. Create a config with librediffusion_config_create()
 *   2. Set config options with librediffusion_config_set_*()
 *   3. Create pipeline with librediffusion_pipeline_create()
 *   4. Prepare embeddings and scheduler
 *   5. Run inference with librediffusion_img2img() or librediffusion_txt2img()
 *   6. Cleanup with librediffusion_pipeline_destroy() and librediffusion_config_destroy()
 */

#ifndef STREAM_DIFFUSION_C_H
#define STREAM_DIFFUSION_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*===========================================================================*/
/* Platform Detection & Export Macros                                        */
/*===========================================================================*/

#if defined(_WIN32) || defined(_WIN64)
#ifdef LIBREDIFFUSION_BUILD_DLL
/* Building the DLL */
#define LIBREDIFFUSION_API __declspec(dllexport)
#elif defined(LIBREDIFFUSION_USE_DLL)
/* Using the DLL */
#define LIBREDIFFUSION_API __declspec(dllimport)
#else
/* Static library */
#define LIBREDIFFUSION_API
#endif
#define LIBREDIFFUSION_CALL __cdecl
#else
    /* Non-Windows (Linux, macOS) */
    #if __GNUC__ >= 4
#define LIBREDIFFUSION_API __attribute__((visibility("default")))
#else
#define LIBREDIFFUSION_API
#endif
#define LIBREDIFFUSION_CALL
#endif

/*===========================================================================*/
/* Opaque Handle Types                                                       */
/*===========================================================================*/

/** Opaque handle to StreamDiffusion pipeline */
typedef struct librediffusion_pipeline_t* librediffusion_pipeline_handle;

/** Opaque handle to configuration */
typedef struct librediffusion_config_t* librediffusion_config_handle;

/** Opaque handle to CUDA tensor (for advanced usage) */
typedef struct librediffusion_tensor_t* librediffusion_tensor_handle;

/*===========================================================================*/
/* Error Codes                                                               */
/*===========================================================================*/

typedef enum librediffusion_error_t
{
  LIBREDIFFUSION_SUCCESS = 0,
  LIBREDIFFUSION_ERROR_INVALID_ARGUMENT = -1,
  LIBREDIFFUSION_ERROR_NULL_POINTER = -2,
  LIBREDIFFUSION_ERROR_OUT_OF_MEMORY = -3,
  LIBREDIFFUSION_ERROR_CUDA_ERROR = -4,
  LIBREDIFFUSION_ERROR_ENGINE_LOAD_FAILED = -5,
  LIBREDIFFUSION_ERROR_NOT_INITIALIZED = -6,
  LIBREDIFFUSION_ERROR_INVALID_DIMENSIONS = -7,
  LIBREDIFFUSION_ERROR_FILE_NOT_FOUND = -8,
  /* The CUDA context is dead (illegal address, launch failure, ECC, ...). Unlike
   * LIBREDIFFUSION_ERROR_CUDA_ERROR this cannot be cleared: every later call in this process will
   * return it too, and only a restart recovers. */
  LIBREDIFFUSION_ERROR_CUDA_CONTEXT_LOST = -9,
  LIBREDIFFUSION_ERROR_INTERNAL = -99
} librediffusion_error_t;

/*===========================================================================*/
/* Enumerations                                                              */
/*===========================================================================*/

typedef enum librediffusion_model_type_t
{
  MODEL_SD_15 = 0,
  MODEL_SD_TURBO = 1,
  MODEL_SDXL_TURBO = 2,
  MODEL_FLUX2_KLEIN_4B = 3
} librediffusion_model_type_t;

typedef enum librediffusion_pipeline_mode_t
{
  MODE_SINGLE_FRAME = 0,
  MODE_TEMPORAL_V2V = 1
} librediffusion_pipeline_mode_t;

typedef enum librediffusion_cfg_type_t
{
  SD_CFG_NONE = 0,
  SD_CFG_FULL = 1,
  SD_CFG_SELF = 2,
  SD_CFG_INITIALIZE = 3
} librediffusion_cfg_type_t;

/*===========================================================================*/
/* Data Types                                                                */
/*===========================================================================*/

/**
 * Half-precision float represented as uint16_t for ABI compatibility.
 * Use librediffusion_float_to_half() and librediffusion_half_to_float() for conversion.
 */
typedef uint16_t librediffusion_half_t;

/**
 * CUDA stream handle (void* for ABI stability)
 */
typedef void* librediffusion_stream_t;

/*===========================================================================*/
/* Configuration API                                                         */
/*===========================================================================*/

/**
 * Create a new configuration with default values.
 *
 * @param[out] config  Pointer to receive the config handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_create(librediffusion_config_handle* config);

/**
 * Destroy a configuration and free resources.
 *
 * @param config  Config handle to destroy (safe to pass NULL)
 */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_config_destroy(librediffusion_config_handle config);

/**
 * Create a deep copy of a configuration.
 *
 * @param src      Source config
 * @param[out] dst Pointer to receive the cloned config handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_clone(
    librediffusion_config_handle src, librediffusion_config_handle* dst);

/* Device and model settings */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_device(librediffusion_config_handle config, int device);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_model_type(
    librediffusion_config_handle config, librediffusion_model_type_t type);
/* Image and latent geometry. width/height must be positive, <= 16384 and multiples of 8;
 * latent_width/latent_height must be exactly width/8 and height/8 (the VAE's downsampling factor).
 * Anything else returns LIBREDIFFUSION_ERROR_INVALID_DIMENSIONS. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_dimensions(
    librediffusion_config_handle config, int width, int height, int latent_width,
    int latent_height);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_batch_size(
    librediffusion_config_handle config, int batch_size);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_denoising_steps(
    librediffusion_config_handle config, int steps);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_frame_buffer_size(
    librediffusion_config_handle config, int size);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_guidance_scale(
    librediffusion_config_handle config, float scale);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_delta(librediffusion_config_handle config, float delta);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_add_noise(librediffusion_config_handle config, int enabled);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_denoising_batch(
    librediffusion_config_handle config, int enabled);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_seed(librediffusion_config_handle config, uint64_t seed);
/* CUDA graph: capture the 1-step single_step path as one graph + replay per frame (~+18% on SD-Turbo/
 * ControlNet/IP-Adapter 1-step; no-op on multi-step/SDXL@1024/klein/V2V). Default OFF. Enable per 1-step
 * bundle after validation. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_cuda_graph(librediffusion_config_handle config, int enabled);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_cfg_type(
    librediffusion_config_handle config, librediffusion_cfg_type_t type);

/* Text encoder configuration */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_text_config(
    librediffusion_config_handle config, int seq_len, int hidden_dim, int pad_token);

/* SDXL-specific configuration */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_sdxl_config(
    librediffusion_config_handle config, int pooled_embedding_dim, int time_ids_dim);

/* Engine paths */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_unet_engine(
    librediffusion_config_handle config, const char* path);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_vae_encoder(
    librediffusion_config_handle config, const char* path);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_vae_decoder(
    librediffusion_config_handle config, const char* path);

/* ControlNet (multi). Add one ControlNet engine + its conditioning scale; returns the net's index
 * (>=0) or -1 on error. Requires a control-aware unet.engine. Preprocessing is EXTERNAL: feed each
 * net's control image per-frame via librediffusion_set_controlnet_cond[_rgba](pipe, index, ...). */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_add_controlnet(
    librediffusion_config_handle config, const char* engine_path, float conditioning_scale);

/* Timestep indices (array copy) */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_timestep_indices(
    librediffusion_config_handle config, const int* indices, size_t count);

/* Pipeline mode and temporal coherence */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_pipeline_mode(
    librediffusion_config_handle config, librediffusion_pipeline_mode_t mode);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_temporal_params(
    librediffusion_config_handle config, int use_cached_attn, int use_feature_injection,
    float injection_strength, float similarity_threshold, int cache_interval,
    int cache_maxframes);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_tome(
    librediffusion_config_handle config, int enabled, float ratio);

/* Getters for validation */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_get_width(librediffusion_config_handle config);
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_get_height(librediffusion_config_handle config);
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_get_latent_width(librediffusion_config_handle config);
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_get_latent_height(librediffusion_config_handle config);
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_get_batch_size(librediffusion_config_handle config);
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_config_get_denoising_steps(librediffusion_config_handle config);

/*===========================================================================*/
/* Pipeline API                                                              */
/*===========================================================================*/

/**
 * Create a new StreamDiffusion pipeline, ready to use: its CUDA stream, engines and buffers are
 * initialized from the config.
 *
 * @param config       Configuration handle
 * @param[out] pipeline Pointer to receive the pipeline handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_create(
    librediffusion_config_handle config, librediffusion_pipeline_handle* pipeline);

/**
 * Destroy a pipeline and free all resources.
 *
 * @param pipeline  Pipeline handle to destroy (safe to pass NULL)
 */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_pipeline_destroy(librediffusion_pipeline_handle pipeline);

/*===========================================================================*/
/* Engine cache management                                                   */
/*===========================================================================*/
/* The library keeps a shared LRU cache of deserialized TensorRT engines (default 16) so reused models
 * load instantly and VRAM is shared across pipelines. It only evicts reactively (when loading another
 * librediffusion engine that doesn't fit). These give the HOST explicit control so it can hand VRAM
 * back — e.g. before loading a model through a DIFFERENT framework. Engines still held by a LIVE
 * pipeline are never freed by these (their VRAM is released only when that pipeline is destroyed);
 * only engines the cache alone holds (unused/previously-loaded models) are released. */

/* Drop all cache entries; frees the VRAM of every engine not currently in use by a live pipeline.
 * Returns the number of entries that were in the cache, or -1 on error. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_engine_cache_clear(void);

/* Number of engines currently in the cache. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_engine_cache_count(void);

/* Result of the most recent *_create call on the calling thread (pipeline, clip, rife, flux2,
 * flux2_stream, img2img_turbo). LIBREDIFFUSION_ERROR_OUT_OF_MEMORY means the device lacked the
 * memory: freeing other pipelines on that device and retrying can succeed. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_last_create_error(void);

/* Cap the cache's LRU size (default 16); immediately evicts the least-recently-used UNUSED engines
 * down to the cap. Set to 0 to keep VRAM as tight as possible (engines load on demand, evicted as soon
 * as unused). */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_engine_cache_set_max_entries(unsigned long long max_entries);

/**
 * Initialize CUDA context for the pipeline.
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_init_cuda(librediffusion_pipeline_handle pipeline);

/**
 * Initialize NPP (NVIDIA Performance Primitives).
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_init_npp(librediffusion_pipeline_handle pipeline);

/**
 * Load TensorRT engines.
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_init_engines(librediffusion_pipeline_handle pipeline);

/**
 * Initialize internal buffers.
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_init_buffers(librediffusion_pipeline_handle pipeline);

/**
 * Kept for compatibility: librediffusion_pipeline_create returns a fully initialized pipeline
 * (CUDA stream, NPP, engines, buffers), so this only validates the handle. The individual
 * init_* calls above re-run one stage.
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_init_all(librediffusion_pipeline_handle pipeline);

/**
 * Reinitialize buffers with a new configuration.
 * This allows changing dimensions, denoising_steps, batch_size, etc.
 * without reloading the expensive TensorRT engines.
 *
 * Parameters that can be changed:
 * - width, height, latent_width, latent_height
 * - batch_size, denoising_steps, frame_buffer_size
 * - use_denoising_batch, do_add_noise
 * - guidance_scale, delta, cfg_type
 * - text_seq_len, text_hidden_dim
 * - timestep_indices
 *
 * Parameters that CANNOT be changed (require full pipeline recreation):
 * - unet_engine_path, vae_encoder_path, vae_decoder_path
 * - model_type, mode (SINGLE_FRAME vs TEMPORAL_V2V)
 *
 * @param pipeline Pipeline handle
 * @param config   New configuration to apply
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_reinit_buffers(
    librediffusion_pipeline_handle pipeline, librediffusion_config_handle config);

/*===========================================================================*/
/* Embedding & Scheduler Preparation                                         */
/*===========================================================================*/

/**
 * Prepare prompt embeddings.
 *
 * @param pipeline      Pipeline handle
 * @param prompt_embeds Prompt embeddings [batch_size, seq_len, hidden_dim] as half
 * @param seq_len       Sequence length; MUST equal the pipeline's configured text_seq_len
 * @param hidden_dim    Hidden dimension; MUST equal the pipeline's configured text_hidden_dim
 * @return LIBREDIFFUSION_SUCCESS, or LIBREDIFFUSION_ERROR_INVALID_DIMENSIONS when the declared
 *         shape disagrees with the pipeline's.
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_prepare_embeds(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* prompt_embeds,
    int seq_len, int hidden_dim);

/**
 * Prepare null (unconditional) embeddings for StreamV2V.
 *
 * @param pipeline    Pipeline handle
 * @param null_embeds Null embeddings [1, seq_len, hidden_dim] as half
 * @param seq_len     Sequence length
 * @param hidden_dim  Hidden dimension
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_prepare_null_embeds(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* null_embeds,
    int seq_len, int hidden_dim);

/**
 * Prepare negative (unconditional) embeddings for CFG guidance.
 *
 * @param pipeline         Pipeline handle
 * @param negative_embeds  Negative embeddings [1, seq_len, hidden_dim] as half
 * @param seq_len          Sequence length; MUST equal the pipeline's configured text_seq_len
 * @param hidden_dim       Hidden dimension; MUST equal the pipeline's configured text_hidden_dim
 * @return LIBREDIFFUSION_SUCCESS or LIBREDIFFUSION_ERROR_INVALID_DIMENSIONS (see prepare_embeds)
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_prepare_negative_embeds(
    librediffusion_pipeline_handle pipeline,
    const librediffusion_half_t* negative_embeds, int seq_len, int hidden_dim);

/**
 * Blend multiple embeddings with weights for prompt interpolation.
 * Creates a weighted sum: result = sum(weights[i] * embeddings[i])
 * Weights are normalized internally if they don't sum to 1.0.
 *
 * @param pipeline        Pipeline handle
 * @param embeddings      Array of embedding device pointers [num_embeddings]
 *                        Each embedding is [1, seq_len, hidden_dim] as half
 * @param weights         Blend weights (host array) [num_embeddings]
 * @param num_embeddings  Number of embeddings to blend
 * @param seq_len         Sequence length
 * @param hidden_dim      Hidden dimension
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_blend_embeds(
    librediffusion_pipeline_handle pipeline,
    const librediffusion_half_t* const* embeddings, const float* weights,
    int num_embeddings, int seq_len, int hidden_dim);

/**
 * Prepare SDXL-specific conditioning.
 *
 * @param pipeline     Pipeline handle
 * The shapes are NOT passed: both buffers are read using the pipeline's own configured dimensions,
 * so the caller must supply exactly [batch_size, pooled_embedding_dim] and [batch_size,
 * time_ids_dim] as set via librediffusion_config_set_sdxl_config. Anything smaller is an
 * out-of-bounds device read. Rejected outright on a pipeline that is not configured for SDXL
 * conditioning.
 *
 * @param text_embeds  Pooled text embeddings [batch_size, pooled_embedding_dim] as half
 * @param time_ids     Time IDs [batch_size, time_ids_dim] as half
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_prepare_sdxl_conditioning(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* text_embeds,
    const librediffusion_half_t* time_ids);

/**
 * Prepare scheduler parameters.
 *
 * @param pipeline          Pipeline handle
 * @param timesteps         Timestep values [num_timesteps]
 * @param alpha_prod_t_sqrt sqrt(alpha_cumprod) [num_timesteps]
 * @param beta_prod_t_sqrt  sqrt(1 - alpha_cumprod) [num_timesteps]
 * @param c_skip            Skip connection scaling [num_timesteps]
 * @param c_out             Output scaling [num_timesteps]
 * @param num_timesteps     Number of timesteps
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_prepare_scheduler(
    librediffusion_pipeline_handle pipeline, const float* timesteps,
    const float* alpha_prod_t_sqrt, const float* beta_prod_t_sqrt, const float* c_skip,
    const float* c_out, size_t num_timesteps);

/**
 * Set initial noise for testing/validation.
 *
 * @param pipeline Pipeline handle
 * @param noise    Initial noise [denoising_steps, 4, latent_h, latent_w] as half
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_init_noise(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* noise);

/**
 * Set ControlNet `index`'s control image (device ptr [1,3,H,W] fp16, [0,1]; already preprocessed).
 * `index` is the value returned by librediffusion_config_add_controlnet. Tiled to the UNet batch.
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_controlnet_cond(
    librediffusion_pipeline_handle pipeline, int index, const librediffusion_half_t* cond,
    int img_height, int img_width);

/**
 * Convenience: set ControlNet `index`'s control image from host RGBA uint8 [H,W,4]. Converted
 * on-device to RGB fp16 NCHW in [0,1]. Use this when the host has a plain RGBA image (the preprocessed
 * control map — canny/depth/pose/etc., produced externally).
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_controlnet_cond_rgba(
    librediffusion_pipeline_handle pipeline, int index, const uint8_t* cpu_rgba,
    int img_height, int img_width);

/** Live-adjust ControlNet `index`'s conditioning scale (applied next step). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_controlnet_scale(
    librediffusion_pipeline_handle pipeline, int index, float scale);

/* IP-Adapter. The IP attention is BAKED into the UNet engine (an IP-variant unet.engine with a longer
 * encoder_hidden_states seq + an ipadapter_scale input), auto-detected at init — no separate engine.
 * Image tokens are computed HOST-SIDE (CLIP image encode + projection) and fed in (external). */

/** Configure IP-Adapter defaults: num image tokens (4 base / 16 plus) + uniform per-layer scale. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_ipadapter(
    librediffusion_config_handle config, int num_image_tokens, float scale);

/** Configure the OPTIONAL on-device IP-Adapter image encoder engines. When both are set the pipeline
 * loads a CLIP ViT-H/14 image encoder + ImageProjModel so the host can feed a RAW style image via
 * librediffusion_set_ipadapter_image (instead of precomputing tokens). Paths:
 *  - image_encoder_engine: clip_image_encoder.engine (pixel_values[1,3,224,224]->image_embeds[1,1024])
 *  - image_proj_engine:    ip_image_proj.engine      (image_embeds[1,1024]->ip_tokens[1,N,768]) */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_config_set_ipadapter_image_encoder(
    librediffusion_config_handle config, const char* image_encoder_engine,
    const char* image_proj_engine);

/** Set the host-computed image tokens: pos (required) + neg (optional, for the cfg uncond row; base
 * IP-Adapter neg = projection of zeros). Each is a device fp16 tensor [num_tokens, dim]; dim must equal
 * the UNet hidden dim. Concatenated onto the text tokens to form encoder_hidden_states each step. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_ipadapter_tokens(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* pos_tokens,
    const librediffusion_half_t* neg_tokens, int num_tokens, int dim);

/** Set the IP-Adapter style from a RAW host image (RGBA uint8 [h*w*4], row-major). Runs the on-device
 * CLIP image encoder + projection to compute the pos tokens (+ neg tokens = projection of zeros) and
 * installs them. Requires librediffusion_config_set_ipadapter_image_encoder to have been configured.
 * Call once / on change (style is static); re-call only when the style image changes. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_ipadapter_image(
    librediffusion_pipeline_handle pipeline, const uint8_t* cpu_rgba, int img_height,
    int img_width);

/** Uniform IP-Adapter scale across all layers. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_ipadapter_scale(librediffusion_pipeline_handle pipeline, float scale);

/** Per-layer IP-Adapter scale vector (length = num_ip_layers; for style/composition presets). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_ipadapter_scale_vector(
    librediffusion_pipeline_handle pipeline, const float* per_layer, int num_ip_layers);

/** Runtime LoRA: number of lora_scale slots the loaded UNet engine declares (0 if none). Slot order =
 *  the order of the PATH:runtime LoRAs at export time (also in bundle.json lora_runtime_slots). */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_num_runtime_loras(librediffusion_pipeline_handle pipeline);

/** Set the runtime scale of LoRA slot `idx` (0..N-1). 1.0 = fully on (== a baked engine), 0.0 = off. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_lora_scale(librediffusion_pipeline_handle pipeline, int idx, float scale);

/** Set all runtime LoRA scales at once (length n = num_runtime_loras). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_lora_scale_vector(librediffusion_pipeline_handle pipeline, const float* scales, int n);

/**
 * Reseed the random number generator.
 *
 * @param pipeline Pipeline handle
 * @param seed     New seed value
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_reseed(librediffusion_pipeline_handle pipeline, int64_t seed);

/**
 * Update the current guidance scale.
 *
 * @param pipeline Pipeline handle
 * @param guidance New guidance value
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_guidance_scale(
    librediffusion_pipeline_handle pipeline, float guidance);

/**
 * Update the current delta parameter
 *
 * @param pipeline Pipeline handle
 * @param delta New delta value
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_set_delta(librediffusion_pipeline_handle pipeline, float delta);

/*===========================================================================*/
/* High-Level Inference API (CPU buffers)                                    */
/*===========================================================================*/

/**
 * Set the coefficients noise is injected with, when they differ from the denoising ones.
 *
 * Models distilled with a shifted UNet timestep (NitroFusion) predict x0 with the coefficients of
 * the shifted t -- pass those to librediffusion_prepare_scheduler, along with the shifted t as the
 * timesteps -- while their input is noised, by the img2img encode and between steps, at the
 * original t: pass that t's sqrt(alpha_cumprod) / sqrt(1 - alpha_cumprod) here.
 *
 * Optional. Call it AFTER librediffusion_prepare_scheduler, which clears it: until then noise is
 * injected with prepare_scheduler's own alpha/beta, as it always was.
 *
 * @param pipeline          Pipeline handle
 * @param alpha_prod_t_sqrt sqrt(alpha_cumprod) at each step's noise level [num_timesteps]
 * @param beta_prod_t_sqrt  sqrt(1 - alpha_cumprod) at each step's noise level [num_timesteps]
 * @param num_timesteps     Same count as the prepare_scheduler schedule; 0 clears the override
 * @return LIBREDIFFUSION_SUCCESS, or LIBREDIFFUSION_ERROR_INVALID_ARGUMENT on a length mismatch or a
 *         call before prepare_scheduler
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_prepare_noise_schedule(
    librediffusion_pipeline_handle pipeline, const float* alpha_prod_t_sqrt,
    const float* beta_prod_t_sqrt, size_t num_timesteps);

/**
 * Run image-to-image inference with CPU RGBA buffers.
 *
 * @param pipeline         Pipeline handle
 * @param cpu_rgba_input   Input image [height, width, 4] RGBA
 * @param cpu_rgba_output  Output image [height, width, 4] RGBA
 * @param width            Image width
 * @param height           Image height
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL librediffusion_img2img(
    librediffusion_pipeline_handle pipeline, const uint8_t* cpu_rgba_input,
    uint8_t* cpu_rgba_output, int width, int height);

/**
 * Run text-to-image inference with CPU RGBA buffer.
 *
 * @param pipeline         Pipeline handle
 * @param cpu_rgba_output  Output image [height, width, 4] RGBA
 * @param width            Image width
 * @param height           Image height
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL librediffusion_txt2img(
    librediffusion_pipeline_handle pipeline, uint8_t* cpu_rgba_output, int width,
    int height);

/*===========================================================================*/
/* Low-Level GPU Inference API                                               */
/*===========================================================================*/

/**
 * Run image-to-image on GPU memory (half precision).
 *
 * @param pipeline   Pipeline handle
 * @param image_in   Input [batch, 3, height, width] as half (device memory)
 * @param image_out  Output [batch, 3, height, width] as half (device memory)
 * @param stream     CUDA stream (NULL for default)
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_gpu_half(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* image_in,
    librediffusion_half_t* image_out, librediffusion_stream_t stream);

/**
 * Run image-to-image on GPU memory (float precision).
 *
 * @param pipeline   Pipeline handle
 * @param image_in   Input [batch, 3, height, width] as float (device memory)
 * @param image_out  Output [batch, 3, height, width] as half (device memory)
 * @param stream     CUDA stream (NULL for default)
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_gpu_float(
    librediffusion_pipeline_handle pipeline, const float* image_in,
    librediffusion_half_t* image_out, librediffusion_stream_t stream);

/**
 * Run text-to-image on GPU memory.
 *
 * @param pipeline   Pipeline handle
 * @param image_out  Output [batch, 3, height, width] as half (device memory)
 * @param stream     CUDA stream (NULL for default)
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL librediffusion_txt2img_gpu(
    librediffusion_pipeline_handle pipeline, librediffusion_half_t* image_out,
    librediffusion_stream_t stream);

/**
 * Run SD-Turbo text-to-image (single-step).
 *
 * @param pipeline   Pipeline handle
 * @param image_out  Output [batch, 3, height, width] as half (device memory)
 * @param stream     CUDA stream (NULL for default)
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_txt2img_sd_turbo_gpu(
    librediffusion_pipeline_handle pipeline, librediffusion_half_t* image_out,
    librediffusion_stream_t stream);

/*===========================================================================*/
/* VAE Operations                                                            */
/*===========================================================================*/

/**
 * Encode image to latent space (half precision input).
 *
 * @param pipeline   Pipeline handle
 * @param image      Input [batch, 3, height, width] as half
 * @param latent_out Output [batch, 4, latent_h, latent_w] as half
 * @param stream     CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_encode_image_half(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* image,
    librediffusion_half_t* latent_out, librediffusion_stream_t stream);

/**
 * Encode image to latent space (float precision input).
 *
 * @param pipeline   Pipeline handle
 * @param image      Input [batch, 3, height, width] as float
 * @param latent_out Output [batch, 4, latent_h, latent_w] as half
 * @param stream     CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_encode_image_float(
    librediffusion_pipeline_handle pipeline, const float* image,
    librediffusion_half_t* latent_out, librediffusion_stream_t stream);

/**
 * Decode latent to image.
 *
 * @param pipeline   Pipeline handle
 * @param latent     Input [batch, 4, latent_h, latent_w] as half
 * @param image_out  Output [batch, 3, height, width] as half
 * @param stream     CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_decode_latent(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* latent,
    librediffusion_half_t* image_out, librediffusion_stream_t stream);

/*===========================================================================*/
/* UNet Operations                                                           */
/*===========================================================================*/

/**
 * Run batched x0 prediction.
 *
 * @param pipeline      Pipeline handle
 * @param x_t_latent_in Input latents [batch, 4, latent_h, latent_w] as half
 * @param x_0_pred_out  Output predictions [batch, 4, latent_h, latent_w] as half
 * @param stream        CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_predict_x0_batch(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* x_t_latent_in,
    librediffusion_half_t* x_0_pred_out, librediffusion_stream_t stream);

/*===========================================================================*/
/* Image Format Conversion                                                   */
/*===========================================================================*/

/**
 * Convert RGBA NHWC uint8 to RGB NCHW float on GPU.
 *
 * @param pipeline      Pipeline handle
 * @param rgba_nhwc_in  Input [batch, height, width, 4] as uint8
 * @param rgb_nchw_out  Output [batch, 3, height, width] as float, normalized [-1, 1]
 * @param width         Image width
 * @param height        Image height
 * @param stream        CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_rgba_nhwc_to_nchw_float(
    librediffusion_pipeline_handle pipeline, const uint8_t* rgba_nhwc_in,
    float* rgb_nchw_out, int width, int height, librediffusion_stream_t stream);

/**
 * Convert RGBA NHWC uint8 to RGB NCHW half on GPU.
 *
 * @param pipeline      Pipeline handle
 * @param rgba_nhwc_in  Input [batch, height, width, 4] as uint8
 * @param rgb_nchw_out  Output [batch, 3, height, width] as half, normalized [-1, 1]
 * @param width         Image width
 * @param height        Image height
 * @param stream        CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_rgba_nhwc_to_nchw_half(
    librediffusion_pipeline_handle pipeline, const uint8_t* rgba_nhwc_in,
    librediffusion_half_t* rgb_nchw_out, int width, int height,
    librediffusion_stream_t stream);

/**
 * Convert RGB NCHW half to RGBA NHWC uint8 on GPU.
 *
 * @param pipeline       Pipeline handle
 * @param rgb_nchw_in    Input [batch, 3, height, width] as half, normalized [-1, 1]
 * @param rgba_nhwc_out  Output [batch, height, width, 4] as uint8
 * @param width          Image width
 * @param height         Image height
 * @param stream         CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_nchw_half_to_rgba_nhwc(
    librediffusion_pipeline_handle pipeline, const librediffusion_half_t* rgb_nchw_in,
    uint8_t* rgba_nhwc_out, int width, int height, librediffusion_stream_t stream);

/**
 * Convert RGB NCHW float to RGBA NHWC uint8 on GPU.
 *
 * @param pipeline       Pipeline handle
 * @param rgb_nchw_in    Input [batch, 3, height, width] as float, normalized [-1, 1]
 * @param rgba_nhwc_out  Output [batch, height, width, 4] as uint8
 * @param width          Image width
 * @param height         Image height
 * @param stream         CUDA stream
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_nchw_float_to_rgba_nhwc(
    librediffusion_pipeline_handle pipeline, const float* rgb_nchw_in,
    uint8_t* rgba_nhwc_out, int width, int height, librediffusion_stream_t stream);

/**
 * Resize RGBA image on GPU.
 *
 * BOTH BUFFERS MUST BE DEVICE POINTERS. This runs NPP directly on the pointers it is given, with
 * no host staging and no cudaPointerGetAttributes probe. Passing a host buffer is an illegal
 * device access, which is a STICKY CUDA error: it does not fail this call, it destroys the CUDA
 * context and every later entry point in the process returns
 * LIBREDIFFUSION_ERROR_CUDA_CONTEXT_LOST. cudaMemcpy host pixels to a device buffer first.
 *
 * @param pipeline      Pipeline handle
 * @param rgba_input    DEVICE pointer, input [in_height, in_width, 4] as uint8
 * @param in_width      Input width
 * @param in_height     Input height
 * @param rgba_output   DEVICE pointer, output [out_height, out_width, 4] as uint8
 * @param out_width     Output width
 * @param out_height    Output height
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL librediffusion_rgba_resize(
    librediffusion_pipeline_handle pipeline, uint8_t* rgba_input, int in_width,
    int in_height, uint8_t* rgba_output, int out_width, int out_height);

/*===========================================================================*/
/* Temporal Coherence (StreamV2V)                                            */
/*===========================================================================*/

/**
 * Enable temporal coherence for video processing.
 *
 * @param pipeline              Pipeline handle
 * @param use_feature_injection Enable feature injection
 * @param injection_strength    Blend ratio (0-1)
 * @param similarity_threshold  NN matching threshold
 * @param cache_interval        Update cache every N frames
 * @param max_cached_frames     Maximum frames to cache
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_enable_temporal_coherence(
    librediffusion_pipeline_handle pipeline, int use_feature_injection,
    float injection_strength, float similarity_threshold, int cache_interval,
    int max_cached_frames);

/**
 * Disable temporal coherence.
 *
 * @param pipeline Pipeline handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_disable_temporal_coherence(librediffusion_pipeline_handle pipeline);

/**
 * Reset temporal state (clear caches).
 *
 * @param pipeline Pipeline handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_reset_temporal_state(librediffusion_pipeline_handle pipeline);

/**
 * Get current frame ID.
 *
 * @param pipeline Pipeline handle
 * @return Current frame ID, or -1 on error
 */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_get_current_frame_id(librediffusion_pipeline_handle pipeline);

/*===========================================================================*/
/* CLIP Text Encoder API                                                     */
/*===========================================================================*/

/** Opaque handle to CLIP text encoder */
typedef struct librediffusion_clip_t* librediffusion_clip_handle;

/**
 * Create a CLIP text encoder from a TensorRT engine.
 *
 * @param engine_path  Path to the CLIP TensorRT engine file
 * @param[out] clip    Pointer to receive the CLIP handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_clip_create(
    const char* engine_path, int device, librediffusion_clip_handle* clip);

/**
 * Destroy a CLIP encoder and free resources.
 *
 * @param clip  CLIP handle to destroy (safe to pass NULL)
 */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_clip_destroy(librediffusion_clip_handle clip);

/**
 * Compute text embeddings from a prompt.
 *
 * @param clip         CLIP handle
 * @param prompt       Text prompt to encode
 * @param pad_token    Padding token ID (0 for SD-Turbo, 49407 for SD1.5)
 * @param stream       CUDA stream (NULL for default)
 * @param[out] embeddings  Device pointer to receive embeddings [1, seq_len, hidden_dim]
 * @return LIBREDIFFUSION_SUCCESS or error code
 *
 * @note The caller is responsible for freeing the embeddings with cudaFree
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_clip_compute_embeddings(
    librediffusion_clip_handle clip, const char* prompt, int pad_token,
    librediffusion_stream_t stream, librediffusion_half_t** embeddings);

/**
 * Compute SDXL text embeddings from a prompt (requires two CLIP encoders).
 *
 * @param clip1        First CLIP encoder handle
 * @param clip2        Second CLIP encoder handle
 * @param prompt       Text prompt to encode
 * @param batch_size   Batch size
 * @param height       Target image height
 * @param width        Target image width
 * @param stream       CUDA stream
 * @param[out] embeddings     Device pointer for embeddings [batch, seq_len, hidden_dim]
 * @param[out] pooled_embeds  Device pointer for pooled embeddings [batch, pooled_dim]
 * @param[out] time_ids       Device pointer for time IDs [batch, 6]
 * @return LIBREDIFFUSION_SUCCESS or error code
 *
 * @note The caller is responsible for freeing the output pointers with cudaFree
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_clip_compute_embeddings_sdxl(
    librediffusion_clip_handle clip1, librediffusion_clip_handle clip2,
    const char* prompt, int batch_size, int height, int width,
    librediffusion_stream_t stream, librediffusion_half_t** embeddings,
    librediffusion_half_t** pooled_embeds, librediffusion_half_t** time_ids);

/*===========================================================================*/
/* Utility Functions                                                         */
/*===========================================================================*/

/**
 * Get human-readable error message.
 *
 * @param error Error code
 * @return Static string describing the error
 */
LIBREDIFFUSION_API const char* LIBREDIFFUSION_CALL
librediffusion_error_string(librediffusion_error_t error);

/**
 * Get library version string.
 *
 * @return Static version string (e.g., "1.0.0")
 */
LIBREDIFFUSION_API const char* LIBREDIFFUSION_CALL librediffusion_version(void);

/**
 * Convert float to half-precision.
 *
 * @param value Float value
 * @return Half-precision representation as uint16_t
 */
LIBREDIFFUSION_API librediffusion_half_t LIBREDIFFUSION_CALL
librediffusion_float_to_half(float value);

/**
 * Convert half-precision to float.
 *
 * @param value Half-precision value
 * @return Float value
 */
LIBREDIFFUSION_API float LIBREDIFFUSION_CALL
librediffusion_half_to_float(librediffusion_half_t value);

/**
 * Get the CUDA stream associated with a pipeline.
 *
 * @param pipeline Pipeline handle
 * @return CUDA stream handle, or NULL on error
 */
LIBREDIFFUSION_API librediffusion_stream_t LIBREDIFFUSION_CALL
librediffusion_pipeline_get_stream(librediffusion_pipeline_handle pipeline);

/**
 * Synchronize the pipeline's CUDA stream.
 *
 * @param pipeline Pipeline handle
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_pipeline_synchronize(librediffusion_pipeline_handle pipeline);

/**
 * Get the last CUDA error code.
 *
 * @return CUDA error code (cudaError_t cast to int)
 */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL librediffusion_get_last_cuda_error(void);

/**
 * Get the last CUDA error string.
 *
 * @return Static string describing the last CUDA error
 */
LIBREDIFFUSION_API const char* LIBREDIFFUSION_CALL
librediffusion_get_last_cuda_error_string(void);

/*===========================================================================*/
/* CUDA Memory Management                                                    */
/*===========================================================================*/

/**
 * Allocate device (GPU) memory.
 *
 * @param size  Number of bytes to allocate
 * @return Device pointer, or NULL on failure
 */
LIBREDIFFUSION_API void* LIBREDIFFUSION_CALL librediffusion_cuda_malloc(size_t size);

/**
 * Free device (GPU) memory.
 *
 * @param ptr  Device pointer to free (safe to pass NULL)
 */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL librediffusion_cuda_free(void* ptr);

/**
 * Allocate pinned (page-locked) host memory.
 *
 * @param size  Number of bytes to allocate
 * @return Host pointer, or NULL on failure
 */
LIBREDIFFUSION_API void* LIBREDIFFUSION_CALL
librediffusion_cuda_malloc_host(size_t size);

/**
 * Free pinned host memory.
 *
 * @param ptr  Host pointer to free (safe to pass NULL)
 */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL librediffusion_cuda_free_host(void* ptr);

/**
 * Copy memory from host to device.
 *
 * @param dst   Device destination pointer
 * @param src   Host source pointer
 * @param size  Number of bytes to copy
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_cuda_memcpy_h2d(void* dst, const void* src, size_t size);

/**
 * Copy memory from device to host.
 *
 * @param dst   Host destination pointer
 * @param src   Device source pointer
 * @param size  Number of bytes to copy
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_cuda_memcpy_d2h(void* dst, const void* src, size_t size);

/**
 * Synchronize the default CUDA stream.
 *
 * @return LIBREDIFFUSION_SUCCESS or error code
 */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_cuda_device_synchronize(void);

/* ===================== FLUX.2-klein ===================== */
/* Opaque klein pipeline handle. */
typedef struct librediffusion_flux2* librediffusion_flux2_handle;

/* Create a klein pipeline from the 4 engine paths (vae_encoder may be NULL when no reference image is used). */
LIBREDIFFUSION_API librediffusion_flux2_handle LIBREDIFFUSION_CALL
librediffusion_flux2_create(
    const char* transformer_engine, const char* qwen_engine, const char* vae_decoder_engine,
    const char* vae_encoder_engine, int device);

LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux2_destroy(librediffusion_flux2_handle h);

/* Model-specific text embedding width D (7680 for 4B, 12288 for 9B); 0 for a null handle.
 * Use this width to size device buffers passed to the encode and denoise seams below. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_flux2_text_width(librediffusion_flux2_handle h);

/* Qwen3 encode seam: input_ids/attention_mask DEVICE int64 [1,Lt] -> ehs_out DEVICE bf16 [1,Lt,D]. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_encode_text(
    librediffusion_flux2_handle h, const void* input_ids, const void* attention_mask, void* ehs_out,
    int Lt);

/* Full txt2img-from-noise: produces an RGBA uint8 image [H*W*4] on the host (rgba_host).
 * init_noise DEVICE bf16 packed [1,Lp,128]; ehs DEVICE bf16 [1,Lt,D]; bn_mean/bn_std DEVICE fp32 [128].
 * If out_final_latent_host != NULL it receives the post-Euler packed latent [Lp*128] fp32 (seam).
 * img_ids/txt_ids are built internally on-device from Th/Tw/Lt. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_txt2img(
    librediffusion_flux2_handle h, const void* init_noise, const void* ehs, const void* bn_mean,
    const void* bn_std, int Th, int Tw, int Lt, int num_steps,
    unsigned char* rgba_host, float* out_final_latent_host);

/* Reference-image denoise+decode (numeric validation seam): like flux2_txt2img but with
 * reference tokens concatenated to the noisy-latent sequence.
 *   init_noise   DEVICE bf16 [1,Lp,128] (pure noise, packed)
 *   ref_tokens   DEVICE bf16 [1,Lp,128] (packed reference tokens, from encode)
 *   ehs          DEVICE bf16 [1,Lt,D]
 *   ref_ids      DEVICE fp32 [Lp,4] (reference RoPE ids, T offset). img_ids/txt_ids built internally.
 *   bn_mean/bn_std DEVICE fp32 [128].
 * out_final_latent_host (optional) receives the post-Euler packed latent [Lp*128] fp32. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_txt2img_ref(
    librediffusion_flux2_handle h, const void* init_noise, const void* ref_tokens, const void* ehs,
    const void* ref_ids, const void* bn_mean, const void* bn_std, int Th, int Tw, int Lt,
    int num_steps, unsigned char* rgba_host, float* out_final_latent_host);

/* ===================== FLUX.2-klein streaming =====================
 * Each input frame conditions the denoiser via cached reference-image tokens. Default:
 * fixed seed, 2 steps and guidance 1 (one transformer pass per step, for distilled models).
 * For a base checkpoint, set the model's step count and guidance. Qwen reruns only when
 * the corresponding positive or negative prompt changes.
 *
 * Output frames are RGBA uint8 [H*W*4] (H=Th*16, W=Tw*16), the exact format RIFE consumes:
 *   librediffusion_rife_interpolate(rife, prev_out, cur_out, H, W, frames, &n);
 *
 * Usage:
 *   s = librediffusion_flux2_stream_create(transformer, qwen, vae_decoder, vae_encoder,
 *                                          tokenizer_json, Th, Tw, seed, device);
 *   librediffusion_flux2_stream_set_prompt(s, "an oil painting of ...");  // triggers re-encode
 *   for each webcam frame:
 *     librediffusion_flux2_stream_frame(s, frame_rgba, out_rgba);         // 2-step, cached encoder
 */
typedef struct librediffusion_flux2_stream* librediffusion_flux2_stream_handle;

/* Create a streaming klein pipeline. tokenizer_json = path to the klein tokenizer.json.
 * Th/Tw = packed token grid (320x576 -> Th=36, Tw=20 -> H=576, W=320). seed = fixed noise seed
 * (FluxRT uses 52; never reseeded per frame). num_steps defaults to 2. Returns NULL on failure. */
LIBREDIFFUSION_API librediffusion_flux2_stream_handle LIBREDIFFUSION_CALL
librediffusion_flux2_stream_create(
    const char* transformer_engine, const char* qwen_engine, const char* vae_decoder_engine,
    const char* vae_encoder_engine, const char* tokenizer_json, int Th, int Tw,
    unsigned long long seed, int device);

LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux2_stream_destroy(librediffusion_flux2_stream_handle s);

/* Number of inference steps (default 2). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_steps(librediffusion_flux2_stream_handle s, int num_steps);

/* img2img strength [0..1] (default 1.0). 1.0 = edit from pure noise (reference as conditioning only);
 * <1.0 = flow-match img2img — start the latent from a noised reference x_s=(1-s)*ref+s*noise with the
 * sigma schedule truncated to [s,0], so smaller values preserve more of the reference frame. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_strength(librediffusion_flux2_stream_handle s, float strength);

/* Explicit FlowMatch sigma SCHEDULE in klein's native scale: `sigmas` is a list of n values in [0,1],
 * HIGH->LOW (terminal 0 appended internally). This is the unit klein/FLUX uses (e.g. {1.0, 0.64} = the
 * 2-step default; {0.95, 0.6} = img2img at strength 0.95; {1.0} = 1 step). It SUBSUMES set_steps +
 * set_strength: n = number of steps, sigmas[0] = start noise level (=strength). The node's Timesteps
 * control feeds this directly for klein bundles. Pass n<=0 to clear -> fall back to set_steps/strength. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_schedule(
    librediffusion_flux2_stream_handle s, const float* sigmas, int n);

/* Inpaint mask: host RGBA [H,W,4]; WHITE (high luminance) = regenerate, BLACK = keep. Area-averaged to
 * the Th x Tw token grid and applied each denoise step (latents = mask*generated + (1-mask)*noised_ref).
 * Combine with set_reference (the source frame = the kept latent) + set_prompt + set_schedule. Pass
 * mask_rgba=NULL (or H/W<=0) to disable inpainting. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_mask(
    librediffusion_flux2_stream_handle s, const unsigned char* mask_rgba, int H, int W);

/* Set the VAE batch-norm buffers (model constants) once after create. host fp32 [128] each.
 * Required before stream_frame (the reference VAE encode + the decode both need them).
 * Obtain from vae.bn.running_mean and sqrt(vae.bn.running_var + 1e-4). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_bn(
    librediffusion_flux2_stream_handle s, const float* bn_mean_host, const float* bn_std_host);

/* Set the prompt. Re-tokenizes + re-runs the Qwen encoder and caches the embeds. Cheap to call
 * with the same prompt (no-op if unchanged). Returns the number of real text tokens, or -1. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_prompt(librediffusion_flux2_stream_handle s, const char* prompt);

/* True classifier-free guidance for base models. scale >1 uses two predictions per step
 * with identical image/reference inputs; NULL negative_prompt encodes the empty string.
 * 1 (default) disables CFG with no negative encode or additional transformer pass.
 * Call only between frames, as with set_prompt. Rejects non-finite scales and scales <1. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_guidance(
    librediffusion_flux2_stream_handle s, float guidance_scale, const char* negative_prompt);

/* Process one frame: input_rgba (HOST uint8 [H*W*4], H=Th*16, W=Tw*16) -> output_rgba (HOST uint8
 * [H*W*4]). Uses the cached encoder embeds + fixed-seed pure noise + the reference-token path.
 * Must call set_prompt at least once first. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_frame(
    librediffusion_flux2_stream_handle s, const unsigned char* input_rgba,
    unsigned char* output_rgba);

/* Cached-reference fast path. VAE-encode the reference frame ONCE (set_reference), then run
 * frames via frame_cached (denoise+decode only, NO per-frame VAE-encode). The caller (node)
 * hashes the input texture and calls set_reference only when it changes; for txt2img the black
 * reference hashes constant -> encoded once. set_prompt + set_reference required before frame_cached. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_set_reference(
    librediffusion_flux2_stream_handle s, const unsigned char* input_rgba);
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux2_stream_frame_cached(
    librediffusion_flux2_stream_handle s, unsigned char* output_rgba);

/* Output dimensions for the configured Th/Tw (H = Th*16, W = Tw*16). */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux2_stream_dims(librediffusion_flux2_stream_handle s, int* H, int* W);

/* ===================== FLUX.3-image-klein =====================
 * Distilled flow-map DiT: text-to-image, or reference-image editing when a reference is set.
 * Images are H x W with H, W multiples of 16. Calls on one handle must not overlap. */
typedef struct librediffusion_flux3* librediffusion_flux3_handle;

/* vae_encoder_engine may be NULL (no reference images). Returns NULL on failure. */
LIBREDIFFUSION_API librediffusion_flux3_handle LIBREDIFFUSION_CALL
librediffusion_flux3_create(
    const char* transformer_engine, const char* qwen_engine, const char* vae_decoder_engine,
    const char* vae_encoder_engine, const char* tokenizer_json, int device);

LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux3_destroy(librediffusion_flux3_handle h);

/* VAE batch-norm statistics, host fp32 [128] each (std = sqrt(running_var + eps)). Required. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_set_bn(librediffusion_flux3_handle h, const float* bn_mean, const float* bn_std);

/* Tokenizes and encodes the prompt, caching the embeddings; no-op if unchanged.
 * Returns the padded text length (a multiple of 80), or -1. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_flux3_set_prompt(librediffusion_flux3_handle h, const char* prompt);

/* Host RGBA uint8 [H*W*4] reference image, encoded and cached, replacing all references.
 * rgba = NULL clears them (text-to-image). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_set_reference(
    librediffusion_flux3_handle h, const unsigned char* rgba, int H, int W);

/* Appends a reference (multi-reference editing; the output follows the first). Each has its own
 * size. INVALID_DIMENSIONS when the total (H/16)*(W/16) over all references would exceed
 * max_reference_tokens; the existing references are kept on any failure. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_add_reference(
    librediffusion_flux3_handle h, const unsigned char* rgba, int H, int W);

LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_flux3_reference_count(librediffusion_flux3_handle h);

/* Token budget of all references together, from the transformer engine's profile. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_flux3_max_reference_tokens(librediffusion_flux3_handle h);

/* Default schedule: steps (default 16) with time shift alpha (default 6.93). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_set_steps(librediffusion_flux3_handle h, int steps, float alpha);

/* Explicit times, high->low in [0,1], terminal 0 appended. times[0] < 1 starts from the reference
 * noised to times[0] (needs a reference of the output size). n <= 0 clears it. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_set_times(librediffusion_flux3_handle h, const float* times, int n);

/* Fixed noise seed; the noise is regenerated only when the seed or the geometry changes. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_flux3_set_seed(librediffusion_flux3_handle h, unsigned long long seed);

/* Generates one image into host RGBA uint8 [H*W*4]. Needs set_bn and set_prompt first. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_generate(librediffusion_flux3_handle h, int H, int W, unsigned char* rgba_out);

/* Seams for validation. Device pointers unless noted.
 * encode_text: int64 [Lt] ids/mask -> bf16 [Lt,20480].
 * denoise_decode: noise bf16 [th*tw,128]; cond NULL or the references' bf16 tokens concatenated,
 *   with ref_hw = {th_0, tw_0, th_1, tw_1, ...} for n_refs of them; ehs bf16 [Lt,20480];
 *   times host [n] high->low with the terminal included; rgba_out host [16th*16tw*4];
 *   final_tokens host fp32 [th*tw*128] and velocity0 host fp32 [th*tw*128] are optional. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_encode_text(
    librediffusion_flux3_handle h, const void* input_ids, const void* attention_mask, void* ehs_out,
    int Lt);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_denoise_decode(
    librediffusion_flux3_handle h, const void* noise, const void* cond, const int* ref_hw, int n_refs,
    const void* ehs, int Lt, int th, int tw, const float* times, int n, unsigned char* rgba_out,
    float* final_tokens, float* velocity0);

/* Encodes a host RGBA [16th*16tw*4] reference to bf16 tokens [th*tw,128] (device). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_flux3_encode_reference(
    librediffusion_flux3_handle h, const unsigned char* rgba, int th, int tw, void* cond_out);

/* ===================== Jeveration text-to-image / image-to-image =====================
 * One decision pass (Qwen3.5-4B backbone) samples 128 image codes from a per-frame random state;
 * a code decoder renders them at 512x512 with the prompt's CLIP text guidance. Prompt tokens and
 * text guidance are cached per prompt. Calls on one handle must not overlap.
 * Image-to-image (set_task): the source frame's visual tokens (Qwen3.5 vision tower) prefix the
 * decision pass, and a source-conditioned decoder renders the codes; per frame: vision + decide +
 * decoder. Its engines load on the first image-to-image call. */
typedef struct librediffusion_jeveration* librediffusion_jeveration_handle;

/* bundle_dir holds decide.engine clip_text.engine decoder.engine random_state.safetensors
 * tokenizer.json (+ bundle.json, model_type "jeveration"), and for image-to-image vision.engine
 * decide_i2i.engine source_decoder.engine (+ decide_fp8.engine decide_i2i_fp8.engine, see set_fp8).
 * The decide engine loads on first use. Returns NULL on failure (librediffusion_last_create_error). */
LIBREDIFFUSION_API librediffusion_jeveration_handle LIBREDIFFUSION_CALL
librediffusion_jeveration_create(const char* bundle_dir, int device);

LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_jeveration_destroy(librediffusion_jeveration_handle h);

/* Message of the last failed call on h, "" after a successful one. Valid until the next call. */
LIBREDIFFUSION_API const char* LIBREDIFFUSION_CALL
librediffusion_jeveration_last_error(librediffusion_jeveration_handle h);

/* Tokenizes and encodes the prompt (cached; no-op if unchanged). Returns the number of prompt
 * tokens used (at most 128; 0 when unchanged), or -1. With an image-to-image task it is the caption
 * of hed / depth and the instruction of STYLE (returns the instruction's token count); kept but
 * unused by anime / ghibli / watercolor and colorize, which read fixed instructions. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_set_prompt(librediffusion_jeveration_handle h, const char* prompt);

/* Seed of the random state and the code sampling (default 1); restarts the frame sequence. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_jeveration_set_seed(librediffusion_jeveration_handle h, unsigned long long seed);

/* advance = 0 (default): every frame uses the seed, the same prompt gives the same image.
 * advance = 1: each generated frame moves to the next draw of the seed's sequence. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_jeveration_set_seed_mode(librediffusion_jeveration_handle h, int advance);

/* Code sampling temperature (default 1, the reference); 0 takes the most likely code. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_set_temperature(librediffusion_jeveration_handle h, float temperature);

/* Runs a frame as one CUDA graph (default 1). */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_jeveration_set_cuda_graph(librediffusion_jeveration_handle h, int enabled);

/* Output size (512 x 512). */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_jeveration_dims(librediffusion_jeveration_handle h, int* H, int* W);

/* Tasks of librediffusion_jeveration_set_task. */
typedef enum
{
  LIBREDIFFUSION_JEVERATION_TEXT_TO_IMAGE = 0,
  LIBREDIFFUSION_JEVERATION_ANIME = 1,      /* style transfer of a photo */
  LIBREDIFFUSION_JEVERATION_GHIBLI = 2,
  LIBREDIFFUSION_JEVERATION_WATERCOLOR = 3,
  LIBREDIFFUSION_JEVERATION_COLORIZE = 4,   /* the source is converted to grey first */
  LIBREDIFFUSION_JEVERATION_HED = 5,        /* source: a soft edge map, white on black; + caption */
  LIBREDIFFUSION_JEVERATION_DEPTH = 6,      /* source: a depth map, bright = near; + caption */
  LIBREDIFFUSION_JEVERATION_STYLE = 7       /* style transfer, the prompt as instruction: anime /
                                               ghibli / watercolor with their trained sentence */
} librediffusion_jeveration_task;

/* Selects the task (default TEXT_TO_IMAGE). wording 0..2: which of the trained instruction wordings
 * hed / depth / colorize use (0 = the reference default; ignored by the others). Loads the
 * image-to-image engines on first use: LIBREDIFFUSION_ERROR_FILE_NOT_FOUND when the bundle has none,
 * OUT_OF_MEMORY when they don't fit even after releasing the text-to-image decide engine (it is
 * reloaded, releasing the image-to-image ones if needed, when TEXT_TO_IMAGE is selected again). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_set_task(librediffusion_jeveration_handle h, int task, int wording);

LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_get_task(librediffusion_jeveration_handle h);

/* 1 when the bundle has the image-to-image engines. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_has_image_to_image(librediffusion_jeveration_handle h);

/* Precision of the decision engines (default 0: bf16). 1 runs decide_fp8.engine /
 * decide_i2i_fp8.engine (FP8 weights and activations, faster, slightly different samples); switching
 * reloads the current task's decide engine. LIBREDIFFUSION_ERROR_FILE_NOT_FOUND when the bundle has no
 * FP8 engines (librediffusion_jeveration_has_fp8). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_set_fp8(librediffusion_jeveration_handle h, int enabled);

LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_get_fp8(librediffusion_jeveration_handle h);

/* 1 when the bundle has the FP8 decide engines (both, when it has image-to-image). */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_has_fp8(librediffusion_jeveration_handle h);

/* The image-to-image source: RGBA uint8 of any size, tightly packed [height*width*4] (alpha
 * ignored). The library fits it to 512x512 (shorter side to 512 with an antialiased bicubic filter,
 * centre crop; a 512x512 source is used as is) and keeps it until the next call; colorize takes its
 * luma. Copied before returning. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_set_source(
    librediffusion_jeveration_handle h, const unsigned char* rgba, int width, int height);

/* As set_source from device memory (4-byte aligned, written before the call: it is read on the
 * handle's own stream) with a row pitch in bytes (0: width*4); complete when the call returns. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_set_source_dev(
    librediffusion_jeveration_handle h, const void* rgba_dev, int width, int height, size_t pitch);

/* One image into host RGBA uint8 [512*512*4]. Needs set_prompt (text-to-image) or set_source
 * (image-to-image). */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_generate(librediffusion_jeveration_handle h, unsigned char* rgba_out);

/* As generate, into device memory [512*512*4]; complete when the call returns. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_generate_dev(librediffusion_jeveration_handle h, void* rgba_dev);

/* Seams for validation, host pointers. The decide/encode_text/decode seams overwrite the cached
 * tokens; the next generate re-encodes them.
 * tokenize: ids/mask [145] (left padded), clip_ids [77]; returns the prompt token count or -1.
 * encode_text: clip_ids [77] -> text_guidance [77*768].
 * random_state: state [128*64], t [1] for a frame seed.
 * decide: ids/mask [145], state [128*64], t [1] -> logits [128*8192].
 * sample: logits [128*8192] -> codes [128]; uniform [128*8192] in (0,1) or NULL (seeded noise).
 * decode: codes [128], text_guidance [77*768] -> image [3*512*512] (unclamped) and/or rgba [512*512*4]. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_tokenize(
    librediffusion_jeveration_handle h, const char* prompt, int32_t* ids, int32_t* mask,
    int32_t* clip_ids);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_encode_text(
    librediffusion_jeveration_handle h, const int32_t* clip_ids, float* text_guidance);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_random_state(
    librediffusion_jeveration_handle h, unsigned long long seed, float* state, float* t);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_decide(
    librediffusion_jeveration_handle h, const int32_t* ids, const int32_t* mask, const float* state,
    const float* t, float* logits);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_sample(
    librediffusion_jeveration_handle h, const float* logits, const float* uniform,
    unsigned long long seed, float temperature, int32_t* codes);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_decode(
    librediffusion_jeveration_handle h, const int32_t* codes, const float* text_guidance,
    float* image, unsigned char* rgba_out);

/* Image-to-image seams, host pointers; they overwrite the cached tokens / source like the above.
 * tokenize_i2i: ids/mask/image_pos [398] (left padded prefix: chat head, 256 visual-token slots,
 *   <|vision_end|>, instruction, chat tail; image_pos = visual token index or -1), positions
 *   [3*526] rotary (t,h,w) of the prefix then the 128 decision tokens, clip_ids [77] of the decoder
 *   text, decoder_task [1]; returns the instruction token count or -1.
 * prepare_source: RGBA [height*width*4] -> the source [3*512*512] in [0,1] (gray: luma).
 * vision: source [3*512*512] -> visual tokens [256*2560] (bf16 values).
 * decide_i2i: the tokenize_i2i outputs, vis [256*2560] (rounded to bf16), state [128*64], t [1]
 *   -> logits [128*8192].
 * decode_source: codes [128], text_guidance [77*768], source [3*512*512], decoder_task (1 hed,
 *   2 depth, 3 colorize, 4 style) -> image [3*512*512] (unclamped) and/or rgba [512*512*4]. */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_jeveration_tokenize_i2i(
    librediffusion_jeveration_handle h, int task, int wording, const char* caption, int32_t* ids,
    int32_t* mask, int32_t* image_pos, int32_t* positions, int32_t* clip_ids, int32_t* decoder_task);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_prepare_source(
    librediffusion_jeveration_handle h, const unsigned char* rgba, int width, int height, int gray,
    float* source);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_vision(librediffusion_jeveration_handle h, const float* source, float* vis);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_decide_i2i(
    librediffusion_jeveration_handle h, const int32_t* ids, const int32_t* mask,
    const int32_t* image_pos, const int32_t* positions, const float* vis, const float* state,
    const float* t, float* logits);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_jeveration_decode_source(
    librediffusion_jeveration_handle h, const int32_t* codes, const float* text_guidance,
    const float* source, int decoder_task, float* image, unsigned char* rgba_out);

/* ===================== RIFE frame interpolation (SHARED/model-agnostic) =====================
 * RIFE operates on decoded RGB frames AFTER any pipeline's decode step, so it multiplies the
 * DISPLAYED fps for ALL methods (FLUX/klein, SDXL, SD1.5, v2v) equally. It is fully OPTIONAL:
 * if the caller never creates a handle / leaves it disabled, behavior is unchanged.
 *
 * Usage (any pipeline):
 *   h = librediffusion_rife_create("/.../rife_ifnet_fp16.plan");
 *   librediffusion_rife_set_enabled(h, 1);
 *   librediffusion_rife_set_interpolation_exp(h, 2);   // -> 4x displayed frames
 *   // each frame after decode:
 *   int n = 0;
 *   librediffusion_rife_interpolate(h, prev_rgba, cur_rgba, H, W, out_frames, &n);
 *   // out_frames holds n = 2^exp frames [(2^exp)*H*W*4], display order, last = cur (real).
 */
typedef struct librediffusion_rife* librediffusion_rife_handle;

/* Create a RIFE interpolator from the IFNet fp16 engine path. Returns NULL on failure. */
LIBREDIFFUSION_API librediffusion_rife_handle LIBREDIFFUSION_CALL
librediffusion_rife_create(const char* engine_path, int device);

LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_rife_destroy(librediffusion_rife_handle h);

/* Opt-in toggle. Disabled by default; when disabled, interpolate is a passthrough (returns cur). */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_rife_set_enabled(librediffusion_rife_handle h, int enabled);

LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_rife_is_enabled(librediffusion_rife_handle h);

/* Largest interpolation exponent the library accepts (2^4 = 16 frames per real frame). */
#define LIBREDIFFUSION_RIFE_MAX_EXP 4

/* interpolation_exp: 0 = off (1 frame out), 1 = 2x, 2 = 4x, 3 = 8x displayed frames.
 * Clamped to [0, LIBREDIFFUSION_RIFE_MAX_EXP]. */
LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_rife_set_interpolation_exp(librediffusion_rife_handle h, int exp);

LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_rife_get_interpolation_exp(librediffusion_rife_handle h);

/* Exact byte capacity out_frames must have for the CURRENT exp / enabled state at this geometry:
 * (2^exp)*H*W*4, or H*W*4 when disabled. 0 on a null handle or non-positive geometry. size_t,
 * because the product exceeds INT_MAX well inside the supported range (4096x4096 at exp 4). */
LIBREDIFFUSION_API size_t LIBREDIFFUSION_CALL
librediffusion_rife_required_out_bytes(librediffusion_rife_handle h, int H, int W);

/* Interpolate between two consecutive real RGBA frames (HOST uint8 [H*W*4] each).
 * Writes up to (2^exp) frames into out_frames; display order, last frame == cur. *out_count
 * receives the number of frames written. When disabled (or exp==0), writes 1 frame (cur) and
 * *out_count = 1.
 *
 * PREFERRED FORM. out_capacity_bytes is what the caller actually allocated; the number of frames
 * written is derived from state set in a DIFFERENT call (set_interpolation_exp), so the two drift
 * apart trivially. A capacity smaller than librediffusion_rife_required_out_bytes() returns
 * LIBREDIFFUSION_ERROR_INVALID_DIMENSIONS. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_rife_interpolate_sized(
    librediffusion_rife_handle h, const unsigned char* prev_rgba, const unsigned char* cur_rgba,
    int H, int W, unsigned char* out_frames, size_t out_capacity_bytes, int* out_count);

/* Device-pointer variant of _sized: prev/cur RGBA uint8 on DEVICE; out_frames RGBA uint8 on DEVICE. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_rife_interpolate_gpu_sized(
    librediffusion_rife_handle h, const unsigned char* prev_rgba_dev,
    const unsigned char* cur_rgba_dev, int H, int W, unsigned char* out_frames_dev,
    size_t out_capacity_bytes, int* out_count);

/* DEPRECATED: out_frames carries no length, so the (2^exp)*H*W*4 bytes it is about to write cannot
 * be checked. Size it from librediffusion_rife_required_out_bytes(). Prefer the _sized forms. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_rife_interpolate(
    librediffusion_rife_handle h, const unsigned char* prev_rgba, const unsigned char* cur_rgba,
    int H, int W, unsigned char* out_frames, int* out_count);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_rife_interpolate_gpu(
    librediffusion_rife_handle h, const unsigned char* prev_rgba_dev,
    const unsigned char* cur_rgba_dev, int H, int W, unsigned char* out_frames_dev, int* out_count);

/* ===================== img2img-turbo (pix2pix-turbo skip-VAE) =====================
 * NOTE: "img2img-turbo" = the project github.com/GaParmar/img2img-turbo, NOT a generic SD-turbo
 * img2img workflow (that is the ordinary librediffusion_img2img path). Distinct architecture below.
 * SD-turbo one-step img2img with 4 VAE encoder->decoder skip connections (baked in the engines).
 * forward() pointers are DEVICE fp32. Feed the CLIP text embedding as ehs[1,77,1024] (1024 = SD2.1
 * cross-attn width); for the CycleGAN models this is a baked per-direction constant. */
typedef struct librediffusion_img2img_turbo* librediffusion_img2img_turbo_handle;

LIBREDIFFUSION_API librediffusion_img2img_turbo_handle LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_create(
    const char* unet_engine, const char* vae_encoder_engine, const char* vae_decoder_engine,
    int device);

LIBREDIFFUSION_API void LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_destroy(librediffusion_img2img_turbo_handle h);

/* image_dev[1,3,512,512], ehs_dev[1,77,1024] -> out_dev[1,3,512,512] in [-1,1]. All DEVICE fp32. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_forward(
    librediffusion_img2img_turbo_handle h, const void* image_dev, const void* ehs_dev, void* out_dev,
    librediffusion_stream_t stream);

/* Exact buffer requirements of the _frame entry points below, read out of the LOADED engines:
 * frame_bytes = H*W*4 (each of in_rgba and out_rgba) from the VAE encoder's "image" input;
 * ehs_elements = seq*dim from the UNet's "ehs" input (77*1024 on the SD2.1-derived exports).
 * Both return 0 on a null handle, and are absent from older .so builds (assume 512x512 / 77x1024). */
LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_frame_bytes(librediffusion_img2img_turbo_handle h);

LIBREDIFFUSION_API int LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_ehs_elements(librediffusion_img2img_turbo_handle h);

/* The same geometry as width and height, for callers that must rescale their input to it or
 * allocate an output texture (frame_bytes alone cannot tell a 512x512 engine from a 256x1024 one).
 * Writes nothing and returns LIBREDIFFUSION_ERROR_NOT_INITIALIZED on a null handle. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_frame_size(
    librediffusion_img2img_turbo_handle h, int* out_width, int* out_height);

/* HOST-bytes convenience (mirrors flux2_stream_frame): RGBA8 [H,W,4] in + host ehs[1,77,1024]
 * -> RGBA8 [H,W,4] out. Does all host<->device copies + RGBA<->CHW conversion internally, so callers
 * with no CUDA (e.g. the score node) only pass plain byte/float buffers. The geometry is the
 * engines' own -- ask librediffusion_img2img_turbo_frame_bytes(), do not assume 512x512.
 *
 * PREFERRED FORM. The caller declares the CAPACITY of every buffer the call touches, so a short
 * buffer is LIBREDIFFUSION_ERROR_INVALID_DIMENSIONS instead of a silent overflow: the
 * implementation copies H*W*4 bytes out of in_rgba, H*W*4 bytes into out_rgba and 77*1024 floats
 * out of ehs, all sized from the ENGINE, not from anything the caller said. Over-allocating is
 * accepted; the extra bytes are untouched.
 *   in_bytes / out_bytes  >= librediffusion_img2img_turbo_frame_bytes(h)
 *   ehs_elements          >= librediffusion_img2img_turbo_ehs_elements(h) */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_frame_sized(
    librediffusion_img2img_turbo_handle h, const unsigned char* in_rgba, size_t in_bytes,
    const float* ehs, size_t ehs_elements, unsigned char* out_rgba, size_t out_bytes);

/* Like _frame_sized but ehs is a DEVICE fp16 [1,77,1024] (e.g. straight from
 * clip_compute_embeddings), whose length is the engine's rather than the caller's. Image is still
 * HOST RGBA8 [H,W,4] in/out and IS declared. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_frame_dev_sized(
    librediffusion_img2img_turbo_handle h, const unsigned char* in_rgba, size_t in_bytes,
    const librediffusion_half_t* ehs_dev, unsigned char* out_rgba, size_t out_bytes);

/* DEPRECATED. Identical to _frame_sized called with the model's own sizes — which means it CANNOT
 * detect a caller whose buffers are smaller. Migrate to _frame_sized / _frame_dev_sized. */
LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_frame(
    librediffusion_img2img_turbo_handle h, const unsigned char* in_rgba, const float* ehs,
    unsigned char* out_rgba);

LIBREDIFFUSION_API librediffusion_error_t LIBREDIFFUSION_CALL
librediffusion_img2img_turbo_frame_dev(
    librediffusion_img2img_turbo_handle h, const unsigned char* in_rgba,
    const librediffusion_half_t* ehs_dev, unsigned char* out_rgba);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* STREAM_DIFFUSION_C_H */
