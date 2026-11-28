#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef GSV_GPT_BUILD
#    define GSV_GPT_API __declspec(dllexport)
#  else
#    define GSV_GPT_API __declspec(dllimport)
#  endif
#else
#  define GSV_GPT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gsv_gpt_engine gsv_gpt_engine;

typedef struct gsv_gpt_create_params {
    const char * weights_path;   // UTF-8 path to weights.ggsv
    const char * ggml_bin_dir;   // UTF-8 directory containing ggml-vulkan.dll / ggml-cpu-*.dll (optional)
    const char * device_pref;    // "igpu" (strict GGML_BACKEND_DEVICE_TYPE_IGPU Vulkan) or "cpu"
    int32_t      max_len;        // Optional max sequence length override (0 = header max_len)
    int32_t      n_threads;      // CPU thread count when device_pref == "cpu" (0 = default 4)
    int32_t      use_flash_attn; // -1 = auto, 0 = force standard softmax attention, 1 = force flash attention
} gsv_gpt_create_params;

typedef struct gsv_gpt_info {
    char     device_name[256];
    char     backend_name[64];
    int32_t  n_layer;
    int32_t  hidden_dim;
    int32_t  n_head;
    int32_t  head_dim;
    int32_t  ffn_dim;
    int32_t  max_len;
    int32_t  cur_len;
    int32_t  using_flash_attn;
    uint64_t weights_bytes;
    uint64_t kv_bytes;
    uint64_t compute_bytes;
    uint64_t total_memory_bytes;
} gsv_gpt_info;

// Auxiliary AR head & embedding data for fused iGPU predict + native C++ chunk decode.
typedef struct gsv_gpt_ar_aux_params {
    const float * ar_predict_w_f32;        // [vocab_size, hidden_dim] contiguous f32 (uploaded as F16 to iGPU)
    const float * ar_audio_emb_f32;        // [vocab_size, hidden_dim] contiguous f32
    const float * mute_emb_sim_matrix_f32; // [vocab_size] contiguous f32 (optional, may be NULL)
    float         ar_audio_pos_alpha;      // SinePositionalEmbedding alpha scalar
    int32_t       vocab_size;              // e.g. 1025
    int32_t       eos_id;                  // e.g. 1024
} gsv_gpt_ar_aux_params;

typedef int32_t (*gsv_gpt_cancel_cb)(void * user_data);

typedef struct gsv_gpt_ar_session_params {
    int64_t seed;                   // < 0 for non-deterministic, >= 0 for deterministic PRNG
    int32_t top_k;                  // <= 0 disables top-k
    float   top_p;                  // >= 1.0 disables top-p
    float   temperature;
    float   repetition_penalty;
    int32_t chunk_length;           // min chunk length (e.g. 16)
    float   chunk_split_threshold;  // mute_emb_sim_matrix split threshold (e.g. 0.0)
    int32_t use_mute_split;         // 1 = silence-aware split via mute_emb_sim_matrix, 0 = fixed length
    int32_t streaming;              // 1 = emit streaming chunks, 0 = emit full sequence at EOS
    int32_t early_stop_num;         // -1 = disabled, > 0 = max generated tokens before forced stop
} gsv_gpt_ar_session_params;

typedef struct gsv_gpt_decode_chunk_result {
    int32_t n_tokens;   // number of tokens written to out_tokens (may be 0 when is_final == 1)
    int32_t is_final;   // 1 if sequence reached EOS / early_stop / max_len, else 0
    int32_t steps_run;  // number of iGPU decode steps executed in this chunk call
    int32_t cancelled;  // 1 if aborted by cancel_flag / cancel_cb
} gsv_gpt_decode_chunk_result;

enum gsv_gpt_status {
    GSV_GPT_OK = 0,
    GSV_GPT_ERR_INVALID_ARG = -1,
    GSV_GPT_ERR_IO = -2,
    GSV_GPT_ERR_FORMAT = -3,
    GSV_GPT_ERR_NO_DEVICE = -4,
    GSV_GPT_ERR_BACKEND = -5,
    GSV_GPT_ERR_OOB = -6,
    GSV_GPT_ERR_COMPUTE = -7,
    GSV_GPT_ERR_CANCELLED = -8,
};

GSV_GPT_API int32_t gsv_gpt_create(
    const gsv_gpt_create_params * params,
    gsv_gpt_engine ** out_engine,
    char * err_buf,
    size_t err_buf_size);

// Prefill: runs seq_len tokens through all layers, writes KV cache [0..seq_len-1], sets cur_len = seq_len.
// x_f32: [seq_len, hidden_dim] contiguous float32.
// attn_mask_bool: [seq_len, seq_len] contiguous uint8 (nonzero = masked/-inf, 0 = allowed), or NULL for causal.
// out_hidden_f32: [seq_len, hidden_dim] contiguous float32.
GSV_GPT_API int32_t gsv_gpt_prefill(
    gsv_gpt_engine * engine,
    const float * x_f32,
    int32_t seq_len,
    const uint8_t * attn_mask_bool,
    float * out_hidden_f32);

// Prefill returning ONLY the last token hidden state [hidden_dim] (2 KiB transfer instead of full seq_len).
GSV_GPT_API int32_t gsv_gpt_prefill_last(
    gsv_gpt_engine * engine,
    const float * x_f32,
    int32_t seq_len,
    const uint8_t * attn_mask_bool,
    float * out_last_hidden_f32);

// Step: runs 1 token at position cur_len, appends K/V at cur_len, attends to [0..cur_len], increments cur_len.
// x_f32: [hidden_dim] contiguous float32.
// out_hidden_f32: [hidden_dim] contiguous float32.
GSV_GPT_API int32_t gsv_gpt_step(
    gsv_gpt_engine * engine,
    const float * x_f32,
    float * out_hidden_f32);

// Load AR predict head (resident F16 on iGPU), audio embeddings, and optional mute_emb_sim_matrix.
GSV_GPT_API int32_t gsv_gpt_load_ar_aux(
    gsv_gpt_engine * engine,
    const gsv_gpt_ar_aux_params * aux);

// Fused step + iGPU ar_predict_layer: runs 1 token and writes [vocab_size] float32 logits.
GSV_GPT_API int32_t gsv_gpt_step_logits(
    gsv_gpt_engine * engine,
    const float * x_f32,
    float * out_logits_f32);

// Initialize a native C++ AR decoding session immediately after prefill (either gsv_gpt_prefill_last or gsv_gpt_set_kv_f16).
// prefill_last_hidden_f32: [hidden_dim] float32 last-token hidden state from prefill.
// prompt_tokens: [prompt_len] int64 prompt semantic tokens (may be NULL if prompt_len == 0).
// mute_override_f32: optional [vocab_size] override for mute_emb_sim_matrix (NULL = use loaded aux matrix).
GSV_GPT_API int32_t gsv_gpt_ar_begin(
    gsv_gpt_engine * engine,
    const float * prefill_last_hidden_f32,
    const int64_t * prompt_tokens,
    int32_t prompt_len,
    const gsv_gpt_ar_session_params * params,
    const float * mute_override_f32);

// Decode one streaming chunk (or entire remaining sequence if streaming == 0) completely inside C++.
// Releases Python GIL when invoked via ctypes.CDLL and checks cancel_flag / cancel_cb before every step.
GSV_GPT_API int32_t gsv_gpt_decode_chunk(
    gsv_gpt_engine * engine,
    int64_t * out_tokens,
    int32_t max_out_tokens,
    const volatile int32_t * cancel_flag,
    gsv_gpt_cancel_cb cancel_cb,
    void * cancel_user_data,
    gsv_gpt_decode_chunk_result * out_result);

// Directly load FP16 KV cache [n_layer, n_kv, hidden_dim] and set cur_len = n_kv (fast async batch, no full buffer wipe).
GSV_GPT_API int32_t gsv_gpt_set_kv_f16(
    gsv_gpt_engine * engine,
    const uint16_t * k_f16,
    const uint16_t * v_f16,
    int32_t n_kv);

// Read back current FP16 KV cache [n_layer, cur_len, hidden_dim] (requires max_kv >= cur_len).
GSV_GPT_API int32_t gsv_gpt_get_kv_f16(
    gsv_gpt_engine * engine,
    uint16_t * out_k_f16,
    uint16_t * out_v_f16,
    int32_t max_kv);

// Reset cur_len to 0 (clears active sequence state without reallocating GPU buffers).
GSV_GPT_API int32_t gsv_gpt_reset(gsv_gpt_engine * engine);

GSV_GPT_API int32_t gsv_gpt_get_info(
    const gsv_gpt_engine * engine,
    gsv_gpt_info * out_info);

GSV_GPT_API void gsv_gpt_destroy(gsv_gpt_engine * engine);

#ifdef __cplusplus
}
#endif
