#include "sovitskit_ggml_gpt.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

namespace {

constexpr char GGSV_MAGIC[8] = {'G', 'G', 'S', 'V', '0', '0', '0', '1'};
constexpr uint32_t GGSV_F16 = 1;
constexpr uint32_t GGSV_Q8_0 = 2;
constexpr size_t kGraphCapacity = 2048;
constexpr int32_t kStepBucketGranularity = 64;
constexpr size_t kPrefillLruCapacity = 8;

#pragma pack(push, 1)
struct GgsvHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_layer;
    uint32_t hidden_dim;
    uint32_t n_head;
    uint32_t ffn_dim;
    uint32_t max_len;
    float    norm_eps;
    uint32_t flags;
    uint32_t reserved[6];
};
#pragma pack(pop)
static_assert(sizeof(GgsvHeader) == 64, "GgsvHeader must be 64 bytes");

void set_error(char * err_buf, size_t err_buf_size, const std::string & msg) {
    if (err_buf && err_buf_size > 0) {
        std::snprintf(err_buf, err_buf_size, "%s", msg.c_str());
    }
}

std::string to_lower_ascii(const char * s) {
    if (!s) return "";
    std::string out(s);
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool contains_ci(const char * haystack, const char * needle) {
    return to_lower_ascii(haystack).find(to_lower_ascii(needle)) != std::string::npos;
}

FILE * open_file_utf8(const char * path, const char * mode) {
#ifdef _WIN32
    if (!path || !mode) return nullptr;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    int mlen = MultiByteToWideChar(CP_UTF8, 0, mode, -1, nullptr, 0);
    if (wlen <= 0 || mlen <= 0) return nullptr;
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    std::wstring wmode(static_cast<size_t>(mlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path, -1, &wpath[0], wlen);
    MultiByteToWideChar(CP_UTF8, 0, mode, -1, &wmode[0], mlen);
    return _wfopen(wpath.c_str(), wmode.c_str());
#else
    return std::fopen(path, mode);
#endif
}

bool file_exists_utf8(const std::string & path) {
    FILE * f = open_file_utf8(path.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

std::string join_path(const std::string & dir, const std::string & name) {
    if (dir.empty()) return name;
    char back = dir.back();
    if (back == '\\' || back == '/') return dir + name;
#ifdef _WIN32
    return dir + "\\" + name;
#else
    return dir + "/" + name;
#endif
}

void ensure_vk_layers_disabled() {
    const char * cur = std::getenv("VK_LOADER_LAYERS_DISABLE");
    if (!cur || cur[0] == '\0') {
#ifdef _WIN32
        _putenv_s("VK_LOADER_LAYERS_DISABLE", "~implicit~");
#else
        setenv("VK_LOADER_LAYERS_DISABLE", "~implicit~", 0);
#endif
    }
}

struct LayerWeights {
    ggml_tensor * qkv_w = nullptr;   // F16 or Q8_0 [hidden_dim, 3*hidden_dim]
    ggml_tensor * qkv_b = nullptr;   // F32 [3*hidden_dim]
    ggml_tensor * out_w = nullptr;   // F16 or Q8_0 [hidden_dim, hidden_dim]
    ggml_tensor * out_b = nullptr;   // F32 [hidden_dim]
    ggml_tensor * norm1_w = nullptr; // F32 [hidden_dim]
    ggml_tensor * norm1_b = nullptr; // F32 [hidden_dim]
    ggml_tensor * w1 = nullptr;      // F16 or Q8_0 [hidden_dim, ffn_dim]
    ggml_tensor * b1 = nullptr;      // F32 [ffn_dim]
    ggml_tensor * w2 = nullptr;      // F16 or Q8_0 [ffn_dim, hidden_dim]
    ggml_tensor * b2 = nullptr;      // F32 [hidden_dim]
    ggml_tensor * norm2_w = nullptr; // F32 [hidden_dim]
    ggml_tensor * norm2_b = nullptr; // F32 [hidden_dim]
};

struct StepGraphCache {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf = nullptr;
    ggml_tensor  * inp_x = nullptr;
    ggml_tensor  * inp_mask = nullptr;
    ggml_tensor  * inp_pos = nullptr;
    ggml_tensor  * out_tensor = nullptr;
    int32_t        bucket_n_kv = 0;
    int32_t        fixed_write_pos = -1; // >=0 only when !use_set_rows
    bool           with_predict = false;
};

struct PrefillGraphEntry {
    std::vector<uint8_t> meta_buf;
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf = nullptr;
    ggml_tensor  * inp_x = nullptr;
    ggml_tensor  * inp_mask = nullptr;
    ggml_tensor  * out_hidden = nullptr;
    int32_t        seq_len = 0;
    int32_t        n_kv_eff = 0;
    uint64_t       last_used = 0;

    void reset() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        gf = nullptr;
        inp_x = nullptr;
        inp_mask = nullptr;
        out_hidden = nullptr;
        seq_len = 0;
        n_kv_eff = 0;
        last_used = 0;
    }
};

struct ArSessionState {
    bool                       active = false;
    bool                       finished = false;
    gsv_gpt_ar_session_params  params{};
    std::mt19937_64            rng;
    std::vector<int64_t>       y_buf;
    std::vector<float>         prefill_last_hidden;
    std::vector<float>         mute_sim; // active mute_emb_sim_matrix if use_mute_split
    int32_t                    prefix_len = 0;
    int32_t                    y_cur = 0;
    int32_t                    curr_ptr = 0;
    int32_t                    token_counter = 0;
    int32_t                    step_idx = 0;
    int32_t                    max_gen_steps = 0;
};

std::mutex g_backend_reg_mutex;

ggml_backend_dev_t find_vulkan_igpu_device() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        const char * name = ggml_backend_dev_name(dev);
        const char * desc = ggml_backend_dev_description(dev);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : "";
        bool is_vulkan = contains_ci(name, "vulkan") || contains_ci(reg_name, "vulkan");
        if (!is_vulkan) continue;
        // Strict guard: never touch discrete NVIDIA/RTX GPUs
        if (contains_ci(desc, "nvidia") || contains_ci(desc, "geforce") || contains_ci(desc, "rtx")) {
            continue;
        }
        return dev;
    }
    return nullptr;
}

ggml_backend_dev_t find_cpu_device() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return dev;
        }
    }
    return nullptr;
}

std::string describe_registered_devices() {
    std::string s;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        if (!s.empty()) s += "; ";
        s += std::string(ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "?")
           + " (" + (ggml_backend_dev_description(dev) ? ggml_backend_dev_description(dev) : "?")
           + ", type=" + std::to_string(static_cast<int>(ggml_backend_dev_type(dev))) + ")";
    }
    return s.empty() ? "<none>" : s;
}

ggml_backend_dev_t select_device(const char * device_pref, const char * ggml_bin_dir, std::string & err) {
    std::lock_guard<std::mutex> lock(g_backend_reg_mutex);
    std::string pref = device_pref ? to_lower_ascii(device_pref) : "igpu";
    std::string bin_dir = ggml_bin_dir ? std::string(ggml_bin_dir) : "";

    if (pref == "igpu") {
        ensure_vk_layers_disabled();
        ggml_backend_dev_t dev = find_vulkan_igpu_device();
        if (!dev) {
            if (!bin_dir.empty()) {
                std::string vk_dll = join_path(bin_dir, "ggml-vulkan.dll");
                if (file_exists_utf8(vk_dll)) {
                    ggml_backend_load(vk_dll.c_str());
                } else {
                    ggml_backend_load_all_from_path(bin_dir.c_str());
                }
            } else {
                ggml_backend_load_all();
            }
            dev = find_vulkan_igpu_device();
        }
        if (!dev) {
            err = "No Vulkan iGPU (GGML_BACKEND_DEVICE_TYPE_IGPU) device found; refusing silent dGPU/CPU fallback. Registered devices: "
                + describe_registered_devices();
            return nullptr;
        }
        return dev;
    }

    if (pref == "cpu") {
        ggml_backend_dev_t dev = find_cpu_device();
        if (!dev) {
            if (!bin_dir.empty()) {
                static const char * kCpuDlls[] = {
                    "ggml-cpu-zen4.dll",
                    "ggml-cpu-sapphirerapids.dll",
                    "ggml-cpu-icelake.dll",
                    "ggml-cpu-skylakex.dll",
                    "ggml-cpu-haswell.dll",
                    "ggml-cpu-sse42.dll",
                    "ggml-cpu-x64.dll",
                };
                for (const char * dll : kCpuDlls) {
                    std::string p = join_path(bin_dir, dll);
                    if (file_exists_utf8(p)) {
                        ggml_backend_reg_t reg = ggml_backend_load(p.c_str());
                        if (reg) {
                            dev = find_cpu_device();
                            if (dev) break;
                        }
                    }
                }
                if (!dev) {
                    ggml_backend_load_all_from_path(bin_dir.c_str());
                    dev = find_cpu_device();
                }
            } else {
                ggml_backend_load_all();
                dev = find_cpu_device();
            }
        }
        if (!dev) {
            err = "No GGML CPU backend device found. Registered devices: " + describe_registered_devices();
            return nullptr;
        }
        return dev;
    }

    err = "Unsupported device_pref '" + pref + "' (expected 'igpu' or 'cpu')";
    return nullptr;
}

} // namespace

struct gsv_gpt_engine {
    int32_t n_layer = 0;
    int32_t hidden_dim = 0;
    int32_t n_head = 0;
    int32_t head_dim = 0;
    int32_t ffn_dim = 0;
    int32_t max_len = 0;
    int32_t cur_len = 0;
    float   norm_eps = 1e-5f;
    float   attn_scale = 0.0f;

    bool using_flash_attn = false;
    bool prefill_flash_attn = false;
    bool use_set_rows = false;

    std::string device_name;
    std::string backend_name;

    ggml_backend_dev_t         dev = nullptr;
    ggml_backend_t             backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    ggml_context *        ctx_weights = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;
    std::vector<LayerWeights> layers;

    ggml_context *        ctx_kv = nullptr;
    ggml_backend_buffer_t buf_kv = nullptr;
    std::vector<ggml_tensor *> k_cache;
    std::vector<ggml_tensor *> v_cache;

    // Optional fused iGPU ar_predict_layer (F16 resident on iGPU) + host audio embeddings & PE
    ggml_context *        ctx_aux = nullptr;
    ggml_backend_buffer_t buf_aux = nullptr;
    ggml_tensor *         ar_predict_w = nullptr; // F16 [hidden_dim, vocab_size] on iGPU
    std::vector<float>    ar_predict_w_host;      // F32 [vocab_size, hidden_dim] for fast prefill_last logits
    std::vector<float>    ar_audio_emb_host;      // F32 [vocab_size, hidden_dim]
    std::vector<float>    mute_sim_host;          // F32 [vocab_size]
    std::vector<float>    sine_pe_host;           // F32 [pe_max_pos, hidden_dim]
    float                 ar_audio_pos_alpha = 1.0f;
    int32_t               vocab_size = 0;
    int32_t               eos_id = 0;
    int32_t               pe_max_pos = 0;
    uint64_t              aux_bytes = 0;

    ggml_gallocr_t step_allocr = nullptr;
    ggml_gallocr_t prefill_allocr = nullptr;

    StepGraphCache step_cache;
    std::vector<uint8_t> step_meta_buf;

    // 8-entry LRU cache of prefill graphs (eliminates graph rebuild thrashing on 2+ clause utterances)
    std::vector<PrefillGraphEntry> prefill_lru;
    uint64_t prefill_lru_tick = 0;
    int32_t  active_prefill_seq_len = -1;
    int32_t  active_prefill_n_kv_eff = -1;
    size_t   graph_meta_bytes = 0;

    // Reusable host staging buffers (avoid per-call heap allocations)
    std::vector<ggml_fp16_t> host_mask_f16;
    std::vector<float>       host_mask_f32;
    std::vector<float>       ar_logits_buf;
    std::vector<float>       ar_step_x_buf;
    std::vector<float>       ar_probs_buf;
    std::vector<int32_t>     ar_order_buf;
    std::vector<float>       ar_sorted_buf;
    std::vector<uint8_t>     ar_seen_buf;
    std::vector<float>       ar_score_buf;

    ArSessionState ar_state;

    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t compute_bytes = 0;

    void free_step_graph() {
        if (step_cache.ctx) {
            ggml_free(step_cache.ctx);
            step_cache.ctx = nullptr;
        }
        step_cache.gf = nullptr;
        step_cache.inp_x = nullptr;
        step_cache.inp_mask = nullptr;
        step_cache.inp_pos = nullptr;
        step_cache.out_tensor = nullptr;
        step_cache.bucket_n_kv = 0;
        step_cache.fixed_write_pos = -1;
        step_cache.with_predict = false;
    }

    void free_prefill_lru() {
        for (auto & e : prefill_lru) {
            e.reset();
        }
        prefill_lru.clear();
        active_prefill_seq_len = -1;
        active_prefill_n_kv_eff = -1;
    }

    void free_aux() {
        if (buf_aux) {
            ggml_backend_buffer_free(buf_aux);
            buf_aux = nullptr;
        }
        if (ctx_aux) {
            ggml_free(ctx_aux);
            ctx_aux = nullptr;
        }
        ar_predict_w = nullptr;
        aux_bytes = 0;
        vocab_size = 0;
        eos_id = 0;
        ar_predict_w_host.clear();
        ar_audio_emb_host.clear();
        mute_sim_host.clear();
        sine_pe_host.clear();
        pe_max_pos = 0;
    }

    ~gsv_gpt_engine() {
        free_step_graph();
        free_prefill_lru();
        if (step_allocr) ggml_gallocr_free(step_allocr);
        if (prefill_allocr) ggml_gallocr_free(prefill_allocr);
        free_aux();
        if (buf_kv) ggml_backend_buffer_free(buf_kv);
        if (ctx_kv) ggml_free(ctx_kv);
        if (buf_weights) ggml_backend_buffer_free(buf_weights);
        if (ctx_weights) ggml_free(ctx_weights);
        if (backend) ggml_backend_free(backend);
    }

    void ensure_sine_pe(int32_t min_positions) {
        if (min_positions <= pe_max_pos) return;
        int32_t target = std::max<int32_t>(min_positions + 256, std::max<int32_t>(4000, pe_max_pos * 2));
        sine_pe_host.assign(static_cast<size_t>(target) * static_cast<size_t>(hidden_dim), 0.0f);
        const int32_t half = hidden_dim / 2;
        std::vector<double> div_term(static_cast<size_t>(half));
        const double factor = -std::log(10000.0) / static_cast<double>(hidden_dim);
        for (int32_t i = 0; i < half; ++i) {
            div_term[static_cast<size_t>(i)] = std::exp(static_cast<double>(2 * i) * factor);
        }
        for (int32_t pos = 0; pos < target; ++pos) {
            float * row = sine_pe_host.data() + static_cast<size_t>(pos) * static_cast<size_t>(hidden_dim);
            for (int32_t i = 0; i < half; ++i) {
                double angle = static_cast<double>(pos) * div_term[static_cast<size_t>(i)];
                row[2 * i] = static_cast<float>(std::sin(angle));
                row[2 * i + 1] = static_cast<float>(std::cos(angle));
            }
        }
        pe_max_pos = target;
    }

    int32_t choose_n_kv_eff(int32_t needed_kv, bool is_step) const {
        const bool use_fa = is_step ? using_flash_attn : prefill_flash_attn;
        if (!use_fa && !is_step) {
            return needed_kv;
        }
        if (is_step && use_set_rows) {
            int32_t bucket = ((needed_kv + kStepBucketGranularity - 1) / kStepBucketGranularity) * kStepBucketGranularity;
            if (bucket < kStepBucketGranularity) bucket = kStepBucketGranularity;
            if (bucket > max_len) bucket = max_len;
            return bucket;
        }
        if (use_fa && max_len >= 64) {
            int32_t padded = ((needed_kv + 63) / 64) * 64;
            if (padded > max_len) padded = max_len;
            return padded;
        }
        return needed_kv;
    }

    bool probe_op_flash_attn() const {
        size_t mem = ggml_tensor_overhead() * 32;
        std::vector<uint8_t> buf(mem);
        ggml_init_params p{mem, buf.data(), true};
        ggml_context * ctx = ggml_init(p);
        if (!ctx) return false;
        int32_t test_kv = std::min<int32_t>(max_len, 64);
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 1, n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, test_kv, n_head, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, test_kv, n_head, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, test_kv, 16, 1, 1);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, attn_scale, 0.0f, 0.0f);
        bool ok = ggml_backend_dev_supports_op(dev, fa);
        ggml_free(ctx);
        return ok;
    }

    bool probe_op_set_rows() const {
        size_t mem = ggml_tensor_overhead() * 16;
        std::vector<uint8_t> buf(mem);
        ggml_init_params p{mem, buf.data(), true};
        ggml_context * ctx = ggml_init(p);
        if (!ctx) return false;
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden_dim, max_len);
        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, 1);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_tensor * op = ggml_set_rows(ctx, dst, src, idx);
        bool ok = ggml_backend_dev_supports_op(dev, op);
        ggml_free(ctx);
        return ok;
    }

    // Builds full 24-layer POST-NORM ReLU GPT-SoVITS transformer graph with in-place Vulkan ops
    // and optional fused iGPU ar_predict_layer at the end of the same Vulkan command buffer.
    void build_transformer_graph(
        ggml_context * ctx,
        ggml_cgraph * gf,
        int32_t n_tokens,
        int32_t n_kv_eff,
        bool is_step,
        int32_t fixed_write_pos,
        bool with_predict_head,
        ggml_tensor ** out_inp_x,
        ggml_tensor ** out_inp_mask,
        ggml_tensor ** out_inp_pos,
        ggml_tensor ** out_tensor
    ) {
        const bool use_fa = is_step ? using_flash_attn : prefill_flash_attn;
        ggml_tensor * inp_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, n_tokens);
        ggml_set_name(inp_x, "inp_x");
        ggml_set_input(inp_x);

        int32_t mask_rows = use_fa ? static_cast<int32_t>(GGML_PAD(n_tokens, 16)) : n_tokens;
        ggml_type mask_type = use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * inp_mask = ggml_new_tensor_2d(ctx, mask_type, n_kv_eff, mask_rows);
        ggml_set_name(inp_mask, "inp_mask");
        ggml_set_input(inp_mask);

        ggml_tensor * inp_pos = nullptr;
        if (is_step && use_set_rows) {
            inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
            ggml_set_name(inp_pos, "inp_pos");
            ggml_set_input(inp_pos);
        }

        ggml_tensor * cur = inp_x;
        const size_t f32_size = sizeof(float);
        const size_t f16_size = sizeof(ggml_fp16_t);

        for (int32_t l = 0; l < n_layer; ++l) {
            const LayerWeights & L = layers[static_cast<size_t>(l)];
            ggml_tensor * k_l = k_cache[static_cast<size_t>(l)];
            ggml_tensor * v_l = v_cache[static_cast<size_t>(l)];

            // 1. QKV projection: [3*H, n_tokens] (in-place bias add on fresh mul_mat temp)
            ggml_tensor * qkv = ggml_add_inplace(ctx, ggml_mul_mat(ctx, L.qkv_w, cur), L.qkv_b);

            const size_t row_stride_qkv = (n_tokens == 1)
                ? static_cast<size_t>(hidden_dim) * f32_size
                : qkv->nb[1];

            ggml_tensor * q_3d = ggml_view_3d(
                ctx, qkv,
                head_dim, n_head, n_tokens,
                static_cast<size_t>(head_dim) * f32_size,
                row_stride_qkv,
                0);

            ggml_tensor * k_flat = ggml_view_2d(
                ctx, qkv,
                hidden_dim, n_tokens,
                row_stride_qkv,
                static_cast<size_t>(hidden_dim) * f32_size);

            ggml_tensor * v_flat = ggml_view_2d(
                ctx, qkv,
                hidden_dim, n_tokens,
                row_stride_qkv,
                static_cast<size_t>(2 * hidden_dim) * f32_size);

            // 2. Write K/V into resident F16 KV cache
            ggml_tensor * k_upd = nullptr;
            ggml_tensor * v_upd = nullptr;
            if (is_step && use_set_rows) {
                k_upd = ggml_set_rows(ctx, k_l, k_flat, inp_pos);
                v_upd = ggml_set_rows(ctx, v_l, v_flat, inp_pos);
            } else {
                const size_t byte_off = static_cast<size_t>(fixed_write_pos) * k_l->nb[1];
                ggml_tensor * k_dst = ggml_view_2d(ctx, k_l, hidden_dim, n_tokens, k_l->nb[1], byte_off);
                ggml_tensor * v_dst = ggml_view_2d(ctx, v_l, hidden_dim, n_tokens, v_l->nb[1], byte_off);
                k_upd = ggml_cpy(ctx, k_flat, k_dst);
                v_upd = ggml_cpy(ctx, v_flat, v_dst);
            }
            ggml_build_forward_expand(gf, k_upd);
            ggml_build_forward_expand(gf, v_upd);

            // 3. Attention over [0..n_kv_eff-1]
            ggml_tensor * q_att = ggml_permute(ctx, q_3d, 0, 2, 1, 3); // [head_dim, n_tokens, n_head, 1]
            ggml_tensor * k_view = ggml_view_3d(
                ctx, k_l,
                head_dim, n_head, n_kv_eff,
                static_cast<size_t>(head_dim) * f16_size,
                k_l->nb[1],
                0);
            ggml_tensor * v_view = ggml_view_3d(
                ctx, v_l,
                head_dim, n_head, n_kv_eff,
                static_cast<size_t>(head_dim) * f16_size,
                v_l->nb[1],
                0);

            ggml_tensor * attn_out = nullptr;
            if (use_fa) {
                ggml_tensor * k_att = ggml_permute(ctx, k_view, 0, 2, 1, 3);
                ggml_tensor * v_att = ggml_permute(ctx, v_view, 0, 2, 1, 3);
                ggml_tensor * kqv = ggml_flash_attn_ext(
                    ctx, q_att, k_att, v_att, inp_mask, attn_scale, 0.0f, 0.0f);
                attn_out = ggml_reshape_2d(ctx, kqv, hidden_dim, n_tokens);
            } else {
                ggml_tensor * k_att = ggml_permute(ctx, k_view, 0, 2, 1, 3);
                ggml_tensor * kq = ggml_mul_mat(ctx, k_att, q_att);
                kq = ggml_soft_max_ext_inplace(ctx, kq, inp_mask, attn_scale, 0.0f);
                ggml_tensor * v_att = ggml_cont(ctx, ggml_permute(ctx, v_view, 1, 2, 0, 3));
                ggml_tensor * kqv = ggml_mul_mat(ctx, v_att, kq);
                kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);
                attn_out = ggml_cont_2d(ctx, kqv, hidden_dim, n_tokens);
            }

            // 4. Output projection + residual + Post-Norm 1 (all in-place on fresh attn_proj temp; never mutates inp_x)
            ggml_tensor * attn_proj = ggml_add_inplace(ctx, ggml_mul_mat(ctx, L.out_w, attn_out), L.out_b);
            cur = ggml_add_inplace(ctx, attn_proj, cur);
            cur = ggml_norm_inplace(ctx, cur, norm_eps);
            cur = ggml_mul_inplace(ctx, cur, L.norm1_w);
            cur = ggml_add_inplace(ctx, cur, L.norm1_b);

            // 5. FFN (ReLU) + residual + Post-Norm 2 (all in-place on fresh ffn temp)
            ggml_tensor * ffn = ggml_add_inplace(ctx, ggml_mul_mat(ctx, L.w1, cur), L.b1);
            ffn = ggml_relu_inplace(ctx, ffn);
            ffn = ggml_add_inplace(ctx, ggml_mul_mat(ctx, L.w2, ffn), L.b2);
            cur = ggml_add_inplace(ctx, ffn, cur);
            cur = ggml_norm_inplace(ctx, cur, norm_eps);
            cur = ggml_mul_inplace(ctx, cur, L.norm2_w);
            cur = ggml_add_inplace(ctx, cur, L.norm2_b);
        }

        if (with_predict_head && ar_predict_w != nullptr) {
            cur = ggml_mul_mat(ctx, ar_predict_w, cur); // [vocab_size, n_tokens] F32
            ggml_set_name(cur, "out_logits");
        } else {
            ggml_set_name(cur, "out_hidden");
        }
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        *out_inp_x = inp_x;
        *out_inp_mask = inp_mask;
        if (out_inp_pos) *out_inp_pos = inp_pos;
        *out_tensor = cur;
    }

    bool ensure_step_graph(int32_t write_pos, bool with_predict) {
        const int32_t needed_kv = write_pos + 1;
        const int32_t bucket = choose_n_kv_eff(needed_kv, true);
        if (step_cache.gf != nullptr &&
            step_cache.bucket_n_kv == bucket &&
            step_cache.with_predict == with_predict) {
            if (use_set_rows || step_cache.fixed_write_pos == write_pos) {
                return true;
            }
        }
        free_step_graph();
        ggml_init_params p{step_meta_buf.size(), step_meta_buf.data(), true};
        step_cache.ctx = ggml_init(p);
        if (!step_cache.ctx) return false;
        step_cache.gf = ggml_new_graph_custom(step_cache.ctx, kGraphCapacity, false);
        build_transformer_graph(
            step_cache.ctx, step_cache.gf,
            1, bucket, true, write_pos, with_predict,
            &step_cache.inp_x, &step_cache.inp_mask, &step_cache.inp_pos, &step_cache.out_tensor);
        if (!ggml_gallocr_alloc_graph(step_allocr, step_cache.gf)) {
            free_step_graph();
            return false;
        }
        step_cache.bucket_n_kv = bucket;
        step_cache.fixed_write_pos = use_set_rows ? -1 : write_pos;
        step_cache.with_predict = with_predict;
        update_compute_bytes();
        return true;
    }

    PrefillGraphEntry * ensure_prefill_graph(int32_t seq_len) {
        const int32_t n_kv_eff = choose_n_kv_eff(seq_len, false);
        ++prefill_lru_tick;

        // 1. LRU cache hit
        for (auto & e : prefill_lru) {
            if (e.gf != nullptr && e.seq_len == seq_len && e.n_kv_eff == n_kv_eff) {
                e.last_used = prefill_lru_tick;
                if (active_prefill_seq_len != seq_len || active_prefill_n_kv_eff != n_kv_eff) {
                    if (!ggml_gallocr_alloc_graph(prefill_allocr, e.gf)) {
                        return nullptr;
                    }
                    active_prefill_seq_len = seq_len;
                    active_prefill_n_kv_eff = n_kv_eff;
                    update_compute_bytes();
                }
                return &e;
            }
        }

        // 2. Miss: allocate new slot or evict least-recently-used entry
        PrefillGraphEntry * slot = nullptr;
        if (prefill_lru.size() < kPrefillLruCapacity) {
            prefill_lru.emplace_back();
            slot = &prefill_lru.back();
            slot->meta_buf.resize(graph_meta_bytes);
        } else {
            size_t victim = 0;
            uint64_t oldest = prefill_lru[0].last_used;
            for (size_t i = 1; i < prefill_lru.size(); ++i) {
                if (prefill_lru[i].last_used < oldest) {
                    oldest = prefill_lru[i].last_used;
                    victim = i;
                }
            }
            slot = &prefill_lru[victim];
            slot->reset();
        }

        ggml_init_params p{slot->meta_buf.size(), slot->meta_buf.data(), true};
        slot->ctx = ggml_init(p);
        if (!slot->ctx) return nullptr;
        slot->gf = ggml_new_graph_custom(slot->ctx, kGraphCapacity, false);
        build_transformer_graph(
            slot->ctx, slot->gf,
            seq_len, n_kv_eff, false, 0, false,
            &slot->inp_x, &slot->inp_mask, nullptr, &slot->out_hidden);
        if (!ggml_gallocr_alloc_graph(prefill_allocr, slot->gf)) {
            slot->reset();
            return nullptr;
        }
        slot->seq_len = seq_len;
        slot->n_kv_eff = n_kv_eff;
        slot->last_used = prefill_lru_tick;
        active_prefill_seq_len = seq_len;
        active_prefill_n_kv_eff = n_kv_eff;
        update_compute_bytes();
        return slot;
    }

    void update_compute_bytes() {
        uint64_t sb = step_allocr ? ggml_gallocr_get_buffer_size(step_allocr, 0) : 0;
        uint64_t pb = prefill_allocr ? ggml_gallocr_get_buffer_size(prefill_allocr, 0) : 0;
        compute_bytes = sb + pb;
    }

    bool reserve_allocators() {
        // Reserve step allocator for worst-case bucket (max_len)
        {
            ggml_init_params p{step_meta_buf.size(), step_meta_buf.data(), true};
            ggml_context * ctx = ggml_init(p);
            if (!ctx) return false;
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, kGraphCapacity, false);
            ggml_tensor * ix = nullptr, * im = nullptr, * ip = nullptr, * oh = nullptr;
            build_transformer_graph(ctx, gf, 1, max_len, true, 0, ar_predict_w != nullptr, &ix, &im, &ip, &oh);
            bool ok = ggml_gallocr_reserve(step_allocr, gf);
            ggml_free(ctx);
            if (!ok) return false;
        }
        // Reserve prefill allocator for 256 tokens (grows on demand if seq_len > 256)
        {
            int32_t reserve_seq = std::min<int32_t>(max_len, 256);
            int32_t reserve_kv = choose_n_kv_eff(reserve_seq, false);
            std::vector<uint8_t> tmp_meta(graph_meta_bytes);
            ggml_init_params p{tmp_meta.size(), tmp_meta.data(), true};
            ggml_context * ctx = ggml_init(p);
            if (!ctx) return false;
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, kGraphCapacity, false);
            ggml_tensor * ix = nullptr, * im = nullptr, * oh = nullptr;
            build_transformer_graph(ctx, gf, reserve_seq, reserve_kv, false, 0, false, &ix, &im, nullptr, &oh);
            bool ok = ggml_gallocr_reserve(prefill_allocr, gf);
            ggml_free(ctx);
            if (!ok) return false;
        }
        update_compute_bytes();
        return true;
    }

    int32_t run_prefill_internal(
        const float * x_f32,
        int32_t seq_len,
        const uint8_t * attn_mask_bool,
        float * out_buf,
        bool last_only
    ) {
        if (!x_f32 || !out_buf) return GSV_GPT_ERR_INVALID_ARG;
        if (seq_len <= 0 || seq_len > max_len) return GSV_GPT_ERR_OOB;

        PrefillGraphEntry * entry = ensure_prefill_graph(seq_len);
        if (!entry) return GSV_GPT_ERR_COMPUTE;

        const int32_t n_kv_eff = entry->n_kv_eff;
        const int32_t mask_rows = prefill_flash_attn
            ? static_cast<int32_t>(GGML_PAD(seq_len, 16))
            : seq_len;

        const float neg_inf = -std::numeric_limits<float>::infinity();
        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(neg_inf);

        const size_t mask_elems = static_cast<size_t>(n_kv_eff) * static_cast<size_t>(mask_rows);
        if (prefill_flash_attn) {
            if (host_mask_f16.size() < mask_elems) host_mask_f16.resize(mask_elems);
            for (int32_t q = 0; q < mask_rows; ++q) {
                ggml_fp16_t * row = host_mask_f16.data() + static_cast<size_t>(q) * n_kv_eff;
                if (q >= seq_len) {
                    for (int32_t k = 0; k < n_kv_eff; ++k) row[k] = f16_ninf;
                    continue;
                }
                for (int32_t k = 0; k < seq_len; ++k) {
                    bool masked = attn_mask_bool
                        ? (attn_mask_bool[static_cast<size_t>(q) * seq_len + k] != 0)
                        : (k > q);
                    row[k] = masked ? f16_ninf : f16_zero;
                }
                for (int32_t k = seq_len; k < n_kv_eff; ++k) row[k] = f16_ninf;
            }
            ggml_backend_tensor_set(
                entry->inp_mask, host_mask_f16.data(), 0, mask_elems * sizeof(ggml_fp16_t));
        } else {
            if (host_mask_f32.size() < mask_elems) host_mask_f32.resize(mask_elems);
            for (int32_t q = 0; q < seq_len; ++q) {
                float * row = host_mask_f32.data() + static_cast<size_t>(q) * n_kv_eff;
                for (int32_t k = 0; k < seq_len; ++k) {
                    bool masked = attn_mask_bool
                        ? (attn_mask_bool[static_cast<size_t>(q) * seq_len + k] != 0)
                        : (k > q);
                    row[k] = masked ? neg_inf : 0.0f;
                }
                for (int32_t k = seq_len; k < n_kv_eff; ++k) row[k] = neg_inf;
            }
            ggml_backend_tensor_set(
                entry->inp_mask, host_mask_f32.data(), 0, mask_elems * sizeof(float));
        }

        const size_t x_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(hidden_dim) * sizeof(float);
        ggml_backend_tensor_set(entry->inp_x, x_f32, 0, x_bytes);

        enum ggml_status st = ggml_backend_graph_compute(backend, entry->gf);
        if (st != GGML_STATUS_SUCCESS) return GSV_GPT_ERR_COMPUTE;

        if (last_only) {
            const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(float);
            const size_t last_off = static_cast<size_t>(seq_len - 1) * row_bytes;
            ggml_backend_tensor_get(entry->out_hidden, out_buf, last_off, row_bytes);
        } else {
            ggml_backend_tensor_get(entry->out_hidden, out_buf, 0, x_bytes);
        }
        cur_len = seq_len;
        return GSV_GPT_OK;
    }

    int32_t run_step_internal(const float * x_f32, float * out_f32, bool with_predict) {
        if (!x_f32 || !out_f32) return GSV_GPT_ERR_INVALID_ARG;
        if (with_predict && !ar_predict_w) return GSV_GPT_ERR_INVALID_ARG;
        const int32_t pos = cur_len;
        if (pos < 0 || pos >= max_len) return GSV_GPT_ERR_OOB;

        if (!ensure_step_graph(pos, with_predict)) return GSV_GPT_ERR_COMPUTE;

        const int32_t n_kv_eff = step_cache.bucket_n_kv;
        const int32_t mask_rows = using_flash_attn ? 16 : 1;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(neg_inf);

        const size_t mask_elems = static_cast<size_t>(n_kv_eff) * static_cast<size_t>(mask_rows);
        if (using_flash_attn) {
            if (host_mask_f16.size() < mask_elems) host_mask_f16.resize(mask_elems);
            ggml_fp16_t * row0 = host_mask_f16.data();
            for (int32_t k = 0; k <= pos; ++k) row0[k] = f16_zero;
            for (int32_t k = pos + 1; k < n_kv_eff; ++k) row0[k] = f16_ninf;
            for (int32_t r = 1; r < mask_rows; ++r) {
                std::memcpy(
                    row0 + static_cast<size_t>(r) * n_kv_eff,
                    row0,
                    static_cast<size_t>(n_kv_eff) * sizeof(ggml_fp16_t));
            }
            ggml_backend_tensor_set(
                step_cache.inp_mask, host_mask_f16.data(), 0, mask_elems * sizeof(ggml_fp16_t));
        } else {
            if (host_mask_f32.size() < mask_elems) host_mask_f32.resize(mask_elems);
            float * row0 = host_mask_f32.data();
            for (int32_t k = 0; k <= pos; ++k) row0[k] = 0.0f;
            for (int32_t k = pos + 1; k < n_kv_eff; ++k) row0[k] = neg_inf;
            ggml_backend_tensor_set(
                step_cache.inp_mask, host_mask_f32.data(), 0, mask_elems * sizeof(float));
        }

        if (use_set_rows && step_cache.inp_pos) {
            int64_t pos64 = static_cast<int64_t>(pos);
            ggml_backend_tensor_set(step_cache.inp_pos, &pos64, 0, sizeof(int64_t));
        }

        const size_t x_bytes = static_cast<size_t>(hidden_dim) * sizeof(float);
        ggml_backend_tensor_set(step_cache.inp_x, x_f32, 0, x_bytes);

        enum ggml_status st = ggml_backend_graph_compute(backend, step_cache.gf);
        if (st != GGML_STATUS_SUCCESS) return GSV_GPT_ERR_COMPUTE;

        const size_t out_bytes = static_cast<size_t>(with_predict ? vocab_size : hidden_dim) * sizeof(float);
        ggml_backend_tensor_get(step_cache.out_tensor, out_f32, 0, out_bytes);
        cur_len = pos + 1;
        return GSV_GPT_OK;
    }

    // Exact C++ port of GPT_SoVITS/AR/models/utils.py:logits_to_probs + sample
    int32_t sample_token_cpp(const float * logits_in, int32_t eff_vocab) {
        const auto & sp = ar_state.params;
        if (static_cast<int32_t>(ar_probs_buf.size()) < eff_vocab) {
            ar_probs_buf.resize(static_cast<size_t>(eff_vocab));
            ar_order_buf.resize(static_cast<size_t>(eff_vocab));
            ar_sorted_buf.resize(static_cast<size_t>(eff_vocab));
            ar_seen_buf.resize(static_cast<size_t>(eff_vocab));
        }

        // Copy logits into ar_probs_buf as scratch
        std::memcpy(ar_probs_buf.data(), logits_in, static_cast<size_t>(eff_vocab) * sizeof(float));

        // 1. Repetition penalty (unique previous tokens)
        if (sp.repetition_penalty != 1.0f && ar_state.y_cur > 0) {
            std::memset(ar_seen_buf.data(), 0, static_cast<size_t>(eff_vocab));
            const float rp = sp.repetition_penalty;
            const float inv_rp = 1.0f / rp;
            for (int32_t i = 0; i < ar_state.y_cur; ++i) {
                int64_t t = ar_state.y_buf[static_cast<size_t>(i)];
                if (t >= 0 && t < eff_vocab && !ar_seen_buf[static_cast<size_t>(t)]) {
                    ar_seen_buf[static_cast<size_t>(t)] = 1;
                    float & s = ar_probs_buf[static_cast<size_t>(t)];
                    s = (s < 0.0f) ? (s * rp) : (s * inv_rp);
                }
            }
        }

        const float temp = std::max(sp.temperature, 1e-5f);
        const float inv_temp = 1.0f / temp;
        const float neg_inf = -std::numeric_limits<float>::infinity();

        // 2. Top-p + top-k filtering (exact match to utils.py:169-192)
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            for (int32_t i = 0; i < eff_vocab; ++i) ar_order_buf[static_cast<size_t>(i)] = i;
            std::stable_sort(
                ar_order_buf.begin(),
                ar_order_buf.begin() + eff_vocab,
                [&](int32_t a, int32_t b) {
                    return ar_probs_buf[static_cast<size_t>(a)] > ar_probs_buf[static_cast<size_t>(b)];
                });
            for (int32_t i = 0; i < eff_vocab; ++i) {
                ar_sorted_buf[static_cast<size_t>(i)] = ar_probs_buf[static_cast<size_t>(ar_order_buf[static_cast<size_t>(i)])];
            }
            const float max_l = ar_sorted_buf[0];
            double sum_exp = 0.0;
            for (int32_t i = 0; i < eff_vocab; ++i) {
                sum_exp += std::exp(static_cast<double>(ar_sorted_buf[static_cast<size_t>(i)] - max_l));
            }
            double cum = 0.0;
            for (int32_t i = 0; i < eff_vocab; ++i) {
                cum += std::exp(static_cast<double>(ar_sorted_buf[static_cast<size_t>(i)] - max_l)) / sum_exp;
                if (i > 0 && cum > static_cast<double>(sp.top_p)) {
                    ar_sorted_buf[static_cast<size_t>(i)] = neg_inf;
                } else if (temp != 1.0f) {
                    ar_sorted_buf[static_cast<size_t>(i)] *= inv_temp;
                }
            }
            if (sp.top_k > 0) {
                int32_t k = std::min(sp.top_k, eff_vocab);
                float pivot = ar_sorted_buf[static_cast<size_t>(k - 1)];
                for (int32_t i = 0; i < eff_vocab; ++i) {
                    if (ar_sorted_buf[static_cast<size_t>(i)] < pivot) {
                        ar_sorted_buf[static_cast<size_t>(i)] = neg_inf;
                    }
                }
            }
            for (int32_t i = 0; i < eff_vocab; ++i) {
                ar_probs_buf[static_cast<size_t>(ar_order_buf[static_cast<size_t>(i)])] = ar_sorted_buf[static_cast<size_t>(i)];
            }
        } else {
            if (temp != 1.0f) {
                for (int32_t i = 0; i < eff_vocab; ++i) ar_probs_buf[static_cast<size_t>(i)] *= inv_temp;
            }
            if (sp.top_k > 0) {
                int32_t k = std::min(sp.top_k, eff_vocab);
                std::memcpy(ar_sorted_buf.data(), ar_probs_buf.data(), static_cast<size_t>(eff_vocab) * sizeof(float));
                std::nth_element(
                    ar_sorted_buf.begin(),
                    ar_sorted_buf.begin() + (eff_vocab - k),
                    ar_sorted_buf.begin() + eff_vocab);
                float pivot = ar_sorted_buf[static_cast<size_t>(eff_vocab - k)];
                for (int32_t i = 0; i < eff_vocab; ++i) {
                    if (ar_probs_buf[static_cast<size_t>(i)] < pivot) {
                        ar_probs_buf[static_cast<size_t>(i)] = neg_inf;
                    }
                }
            }
        }

        // 3. Softmax + Exp(1) multinomial sample (Gumbel-max trick, exact match to utils.py:143)
        float fmax = neg_inf;
        for (int32_t i = 0; i < eff_vocab; ++i) {
            if (ar_probs_buf[static_cast<size_t>(i)] > fmax) fmax = ar_probs_buf[static_cast<size_t>(i)];
        }
        double sum_p = 0.0;
        for (int32_t i = 0; i < eff_vocab; ++i) {
            float v = ar_probs_buf[static_cast<size_t>(i)];
            float e = (v > -1e30f) ? std::exp(v - fmax) : 0.0f;
            ar_probs_buf[static_cast<size_t>(i)] = e;
            sum_p += static_cast<double>(e);
        }
        const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
        std::exponential_distribution<double> exp_dist(1.0);
        int32_t best_id = 0;
        double best_score = -1.0;
        for (int32_t i = 0; i < eff_vocab; ++i) {
            double q = std::max(exp_dist(ar_state.rng), 1e-30);
            double score = (static_cast<double>(ar_probs_buf[static_cast<size_t>(i)]) * inv_sum) / q;
            if (score > best_score) {
                best_score = score;
                best_id = i;
            }
        }
        return best_id;
    }

    void compute_host_predict_logits(const float * hidden_f32, float * out_logits_f32) const {
        const int32_t H = hidden_dim;
        int32_t v = 0;
        for (; v + 3 < vocab_size; v += 4) {
            const float * r0 = ar_predict_w_host.data() + static_cast<size_t>(v + 0) * H;
            const float * r1 = ar_predict_w_host.data() + static_cast<size_t>(v + 1) * H;
            const float * r2 = ar_predict_w_host.data() + static_cast<size_t>(v + 2) * H;
            const float * r3 = ar_predict_w_host.data() + static_cast<size_t>(v + 3) * H;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int32_t d = 0; d < H; ++d) {
                const float x = hidden_f32[d];
                a0 += r0[d] * x;
                a1 += r1[d] * x;
                a2 += r2[d] * x;
                a3 += r3[d] * x;
            }
            out_logits_f32[v + 0] = a0;
            out_logits_f32[v + 1] = a1;
            out_logits_f32[v + 2] = a2;
            out_logits_f32[v + 3] = a3;
        }
        for (; v < vocab_size; ++v) {
            const float * r0 = ar_predict_w_host.data() + static_cast<size_t>(v) * H;
            float a0 = 0.0f;
            for (int32_t d = 0; d < H; ++d) a0 += r0[d] * hidden_f32[d];
            out_logits_f32[v] = a0;
        }
    }

    void build_step_embedding(int32_t token_id, int32_t audio_pos, float * out_x) {
        ensure_sine_pe(audio_pos + 1);
        const int32_t clamped = std::max<int32_t>(0, std::min<int32_t>(token_id, vocab_size - 1));
        const float * emb = ar_audio_emb_host.data() + static_cast<size_t>(clamped) * static_cast<size_t>(hidden_dim);
        const float * pe = sine_pe_host.data() + static_cast<size_t>(audio_pos) * static_cast<size_t>(hidden_dim);
        const float alpha = ar_audio_pos_alpha;
        for (int32_t d = 0; d < hidden_dim; ++d) {
            out_x[d] = emb[d] + alpha * pe[d];
        }
    }
};

extern "C" {

GSV_GPT_API int32_t gsv_gpt_create(
    const gsv_gpt_create_params * params,
    gsv_gpt_engine ** out_engine,
    char * err_buf,
    size_t err_buf_size
) {
    if (!params || !params->weights_path || !out_engine) {
        set_error(err_buf, err_buf_size, "Invalid arguments to gsv_gpt_create");
        return GSV_GPT_ERR_INVALID_ARG;
    }
    *out_engine = nullptr;

    FILE * f = open_file_utf8(params->weights_path, "rb");
    if (!f) {
        set_error(err_buf, err_buf_size, std::string("Cannot open weights file: ") + params->weights_path);
        return GSV_GPT_ERR_IO;
    }

    GgsvHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1) {
        std::fclose(f);
        set_error(err_buf, err_buf_size, "Truncated weights header");
        return GSV_GPT_ERR_FORMAT;
    }
    if (std::memcmp(hdr.magic, GGSV_MAGIC, sizeof(GGSV_MAGIC)) != 0 ||
        (hdr.version != GGSV_F16 && hdr.version != GGSV_Q8_0)) {
        std::fclose(f);
        set_error(err_buf, err_buf_size, "Invalid GGSV magic or version");
        return GSV_GPT_ERR_FORMAT;
    }
    const ggml_type matrix_type = hdr.version == GGSV_Q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    const int64_t block_size = ggml_blck_size(matrix_type);
    if (hdr.n_layer == 0 || hdr.n_layer > 128 ||
        hdr.hidden_dim == 0 || hdr.n_head == 0 ||
        (hdr.hidden_dim % hdr.n_head) != 0 ||
        hdr.hidden_dim % block_size != 0 || hdr.ffn_dim % block_size != 0 ||
        hdr.ffn_dim == 0 || hdr.max_len == 0 || hdr.max_len > 8192) {
        std::fclose(f);
        set_error(err_buf, err_buf_size, "Invalid model dimensions in GGSV header");
        return GSV_GPT_ERR_FORMAT;
    }

    std::string dev_err;
    ggml_backend_dev_t dev = select_device(params->device_pref, params->ggml_bin_dir, dev_err);
    if (!dev) {
        std::fclose(f);
        set_error(err_buf, err_buf_size, dev_err);
        return GSV_GPT_ERR_NO_DEVICE;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::fclose(f);
        set_error(err_buf, err_buf_size, "ggml_backend_dev_init failed");
        return GSV_GPT_ERR_BACKEND;
    }

    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg) {
            auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            if (set_threads) {
                int32_t nt = params->n_threads > 0 ? params->n_threads : 4;
                set_threads(backend, nt);
            }
        }
    }

    auto * eng = new gsv_gpt_engine();
    eng->n_layer = static_cast<int32_t>(hdr.n_layer);
    eng->hidden_dim = static_cast<int32_t>(hdr.hidden_dim);
    eng->n_head = static_cast<int32_t>(hdr.n_head);
    eng->head_dim = eng->hidden_dim / eng->n_head;
    eng->ffn_dim = static_cast<int32_t>(hdr.ffn_dim);
    eng->max_len = (params->max_len > 0) ? params->max_len : static_cast<int32_t>(hdr.max_len);
    eng->norm_eps = (hdr.norm_eps > 0.0f) ? hdr.norm_eps : 1e-5f;
    eng->attn_scale = 1.0f / std::sqrt(static_cast<float>(eng->head_dim));
    eng->dev = dev;
    eng->backend = backend;
    eng->buft = ggml_backend_get_default_buffer_type(backend);
    eng->device_name = ggml_backend_dev_description(dev) ? ggml_backend_dev_description(dev) : "unknown";
    eng->backend_name = ggml_backend_name(backend) ? ggml_backend_name(backend) : "unknown";

    bool fa_supported = eng->probe_op_flash_attn();
    if (params->use_flash_attn == 1) {
        if (!fa_supported) {
            std::fclose(f);
            delete eng;
            set_error(err_buf, err_buf_size, "Flash attention explicitly requested but not supported on selected backend");
            return GSV_GPT_ERR_BACKEND;
        }
        eng->using_flash_attn = true;
        eng->prefill_flash_attn = true;
    } else if (params->use_flash_attn == 0) {
        eng->using_flash_attn = false;
        eng->prefill_flash_attn = false;
    } else {
        eng->using_flash_attn = fa_supported;
        // On RDNA2 iGPU without coopmat, standard matmul+softmax is ~19 ms faster for prefill
        // while Flash Attention is ~1.6x faster for single-token AR decode steps.
        eng->prefill_flash_attn = false;
    }
    eng->use_set_rows = eng->probe_op_set_rows();

    const size_t n_weight_tensors = static_cast<size_t>(eng->n_layer) * 12;
    {
        ggml_init_params p{ggml_tensor_overhead() * (n_weight_tensors + 8), nullptr, true};
        eng->ctx_weights = ggml_init(p);
        if (!eng->ctx_weights) {
            std::fclose(f);
            delete eng;
            set_error(err_buf, err_buf_size, "Failed to create weight ggml_context");
            return GSV_GPT_ERR_BACKEND;
        }
    }

    eng->layers.resize(static_cast<size_t>(eng->n_layer));
    for (int32_t l = 0; l < eng->n_layer; ++l) {
        LayerWeights & L = eng->layers[static_cast<size_t>(l)];
        L.qkv_w   = ggml_new_tensor_2d(eng->ctx_weights, matrix_type, eng->hidden_dim, 3 * eng->hidden_dim);
        L.qkv_b   = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, 3 * eng->hidden_dim);
        L.out_w   = ggml_new_tensor_2d(eng->ctx_weights, matrix_type, eng->hidden_dim, eng->hidden_dim);
        L.out_b   = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->hidden_dim);
        L.norm1_w = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->hidden_dim);
        L.norm1_b = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->hidden_dim);
        L.w1      = ggml_new_tensor_2d(eng->ctx_weights, matrix_type, eng->hidden_dim, eng->ffn_dim);
        L.b1      = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->ffn_dim);
        L.w2      = ggml_new_tensor_2d(eng->ctx_weights, matrix_type, eng->ffn_dim, eng->hidden_dim);
        L.b2      = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->hidden_dim);
        L.norm2_w = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->hidden_dim);
        L.norm2_b = ggml_new_tensor_1d(eng->ctx_weights, GGML_TYPE_F32, eng->hidden_dim);
    }

    eng->buf_weights = ggml_backend_alloc_ctx_tensors(eng->ctx_weights, eng->backend);
    if (!eng->buf_weights) {
        std::fclose(f);
        delete eng;
        set_error(err_buf, err_buf_size, "Failed to allocate weights buffer on backend");
        return GSV_GPT_ERR_BACKEND;
    }
    ggml_backend_buffer_set_usage(eng->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    eng->weights_bytes = ggml_backend_buffer_get_size(eng->buf_weights);

    std::vector<uint8_t> read_buf;
    auto upload_tensor = [&](ggml_tensor * t) -> bool {
        const size_t nb = ggml_nbytes(t);
        if (read_buf.size() < nb) read_buf.resize(nb);
        if (std::fread(read_buf.data(), 1, nb, f) != nb) return false;
        ggml_backend_tensor_set(t, read_buf.data(), 0, nb);
        return true;
    };

    bool read_ok = true;
    for (int32_t l = 0; l < eng->n_layer && read_ok; ++l) {
        LayerWeights & L = eng->layers[static_cast<size_t>(l)];
        read_ok = upload_tensor(L.qkv_w)
               && upload_tensor(L.qkv_b)
               && upload_tensor(L.out_w)
               && upload_tensor(L.out_b)
               && upload_tensor(L.norm1_w)
               && upload_tensor(L.norm1_b)
               && upload_tensor(L.w1)
               && upload_tensor(L.b1)
               && upload_tensor(L.w2)
               && upload_tensor(L.b2)
               && upload_tensor(L.norm2_w)
               && upload_tensor(L.norm2_b);
    }
    const bool trailing_bytes = read_ok && std::fgetc(f) != EOF;
    std::fclose(f);
    if (!read_ok || trailing_bytes) {
        delete eng;
        set_error(err_buf, err_buf_size, trailing_bytes ? "Unexpected data after GGSV weights" : "Truncated weights payload in GGSV file");
        return GSV_GPT_ERR_FORMAT;
    }

    // Allocate resident F16 KV cache on backend and zero-init ONCE at creation (prevents NaNs in masked slots)
    {
        const size_t n_kv_tensors = static_cast<size_t>(eng->n_layer) * 2;
        ggml_init_params p{ggml_tensor_overhead() * (n_kv_tensors + 8), nullptr, true};
        eng->ctx_kv = ggml_init(p);
        if (!eng->ctx_kv) {
            delete eng;
            set_error(err_buf, err_buf_size, "Failed to create KV ggml_context");
            return GSV_GPT_ERR_BACKEND;
        }
    }
    eng->k_cache.resize(static_cast<size_t>(eng->n_layer));
    eng->v_cache.resize(static_cast<size_t>(eng->n_layer));
    for (int32_t l = 0; l < eng->n_layer; ++l) {
        eng->k_cache[static_cast<size_t>(l)] = ggml_new_tensor_2d(eng->ctx_kv, GGML_TYPE_F16, eng->hidden_dim, eng->max_len);
        eng->v_cache[static_cast<size_t>(l)] = ggml_new_tensor_2d(eng->ctx_kv, GGML_TYPE_F16, eng->hidden_dim, eng->max_len);
    }
    eng->buf_kv = ggml_backend_alloc_ctx_tensors(eng->ctx_kv, eng->backend);
    if (!eng->buf_kv) {
        delete eng;
        set_error(err_buf, err_buf_size, "Failed to allocate KV cache buffer on backend");
        return GSV_GPT_ERR_BACKEND;
    }
    ggml_backend_buffer_clear(eng->buf_kv, 0);
    eng->kv_bytes = ggml_backend_buffer_get_size(eng->buf_kv);

    eng->graph_meta_bytes = ggml_tensor_overhead() * kGraphCapacity + ggml_graph_overhead_custom(kGraphCapacity, false);
    eng->step_meta_buf.resize(eng->graph_meta_bytes);
    eng->prefill_lru.reserve(kPrefillLruCapacity);
    eng->step_allocr = ggml_gallocr_new(eng->buft);
    eng->prefill_allocr = ggml_gallocr_new(eng->buft);
    if (!eng->step_allocr || !eng->prefill_allocr) {
        delete eng;
        set_error(err_buf, err_buf_size, "Failed to create ggml_gallocr");
        return GSV_GPT_ERR_BACKEND;
    }

    if (!eng->reserve_allocators()) {
        delete eng;
        set_error(err_buf, err_buf_size, "Failed to reserve ggml graph allocators");
        return GSV_GPT_ERR_BACKEND;
    }

    *out_engine = eng;
    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_prefill(
    gsv_gpt_engine * engine,
    const float * x_f32,
    int32_t seq_len,
    const uint8_t * attn_mask_bool,
    float * out_hidden_f32
) {
    if (!engine) return GSV_GPT_ERR_INVALID_ARG;
    return engine->run_prefill_internal(x_f32, seq_len, attn_mask_bool, out_hidden_f32, false);
}

GSV_GPT_API int32_t gsv_gpt_prefill_last(
    gsv_gpt_engine * engine,
    const float * x_f32,
    int32_t seq_len,
    const uint8_t * attn_mask_bool,
    float * out_last_hidden_f32
) {
    if (!engine) return GSV_GPT_ERR_INVALID_ARG;
    return engine->run_prefill_internal(x_f32, seq_len, attn_mask_bool, out_last_hidden_f32, true);
}

GSV_GPT_API int32_t gsv_gpt_step(
    gsv_gpt_engine * engine,
    const float * x_f32,
    float * out_hidden_f32
) {
    if (!engine) return GSV_GPT_ERR_INVALID_ARG;
    return engine->run_step_internal(x_f32, out_hidden_f32, false);
}

GSV_GPT_API int32_t gsv_gpt_load_ar_aux(
    gsv_gpt_engine * engine,
    const gsv_gpt_ar_aux_params * aux
) {
    if (!engine || !aux || !aux->ar_predict_w_f32 || !aux->ar_audio_emb_f32 || aux->vocab_size <= 0) {
        return GSV_GPT_ERR_INVALID_ARG;
    }

    engine->free_step_graph();
    engine->free_aux();

    const int32_t vocab = aux->vocab_size;
    const size_t mat_elems = static_cast<size_t>(vocab) * static_cast<size_t>(engine->hidden_dim);

    // Upload ar_predict_w as F16 [hidden_dim, vocab_size] on iGPU (1.0 MiB for 1025x512)
    ggml_init_params p{ggml_tensor_overhead() * 4, nullptr, true};
    engine->ctx_aux = ggml_init(p);
    if (!engine->ctx_aux) return GSV_GPT_ERR_BACKEND;

    engine->ar_predict_w = ggml_new_tensor_2d(engine->ctx_aux, GGML_TYPE_F16, engine->hidden_dim, vocab);
    engine->buf_aux = ggml_backend_alloc_ctx_tensors(engine->ctx_aux, engine->backend);
    if (!engine->buf_aux) {
        engine->free_aux();
        return GSV_GPT_ERR_BACKEND;
    }
    ggml_backend_buffer_set_usage(engine->buf_aux, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<ggml_fp16_t> w_f16(mat_elems);
    ggml_fp32_to_fp16_row(aux->ar_predict_w_f32, w_f16.data(), static_cast<int64_t>(mat_elems));
    ggml_backend_tensor_set(engine->ar_predict_w, w_f16.data(), 0, w_f16.size() * sizeof(ggml_fp16_t));

    engine->aux_bytes = ggml_backend_buffer_get_size(engine->buf_aux);
    engine->vocab_size = vocab;
    engine->eos_id = aux->eos_id;
    engine->ar_audio_pos_alpha = aux->ar_audio_pos_alpha;

    engine->ar_predict_w_host.assign(aux->ar_predict_w_f32, aux->ar_predict_w_f32 + mat_elems);
    engine->ar_audio_emb_host.assign(aux->ar_audio_emb_f32, aux->ar_audio_emb_f32 + mat_elems);
    if (aux->mute_emb_sim_matrix_f32) {
        engine->mute_sim_host.assign(aux->mute_emb_sim_matrix_f32, aux->mute_emb_sim_matrix_f32 + vocab);
    } else {
        engine->mute_sim_host.clear();
    }

    engine->ensure_sine_pe(std::max<int32_t>(4000, engine->max_len + 256));
    engine->ar_logits_buf.resize(static_cast<size_t>(vocab));
    engine->ar_step_x_buf.resize(static_cast<size_t>(engine->hidden_dim));

    // Re-reserve step allocator to include the fused ar_predict_w output tensor
    {
        ggml_init_params sp{engine->step_meta_buf.size(), engine->step_meta_buf.data(), true};
        ggml_context * ctx = ggml_init(sp);
        if (ctx) {
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, kGraphCapacity, false);
            ggml_tensor * ix = nullptr, * im = nullptr, * ip = nullptr, * ot = nullptr;
            engine->build_transformer_graph(ctx, gf, 1, engine->max_len, true, 0, true, &ix, &im, &ip, &ot);
            ggml_gallocr_reserve(engine->step_allocr, gf);
            ggml_free(ctx);
            engine->update_compute_bytes();
        }
    }

    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_step_logits(
    gsv_gpt_engine * engine,
    const float * x_f32,
    float * out_logits_f32
) {
    if (!engine) return GSV_GPT_ERR_INVALID_ARG;
    return engine->run_step_internal(x_f32, out_logits_f32, true);
}

GSV_GPT_API int32_t gsv_gpt_ar_begin(
    gsv_gpt_engine * engine,
    const float * prefill_last_hidden_f32,
    const int64_t * prompt_tokens,
    int32_t prompt_len,
    const gsv_gpt_ar_session_params * params,
    const float * mute_override_f32
) {
    if (!engine || !prefill_last_hidden_f32 || !params || !engine->ar_predict_w) {
        return GSV_GPT_ERR_INVALID_ARG;
    }
    if (prompt_len < 0 || (prompt_len > 0 && !prompt_tokens)) {
        return GSV_GPT_ERR_INVALID_ARG;
    }

    auto & st = engine->ar_state;
    st.params = *params;
    st.params.chunk_length = std::max<int32_t>(1, st.params.chunk_length);

    if (st.params.seed >= 0) {
        st.rng.seed(static_cast<uint64_t>(st.params.seed));
    } else {
        std::random_device rd;
        st.rng.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
    }

    const int32_t remaining_kv = std::max<int32_t>(1, engine->max_len - engine->cur_len + 1);
    st.max_gen_steps = std::min<int32_t>(1500, remaining_kv);

    st.y_buf.resize(static_cast<size_t>(prompt_len + st.max_gen_steps + 4));
    if (prompt_len > 0) {
        std::memcpy(st.y_buf.data(), prompt_tokens, static_cast<size_t>(prompt_len) * sizeof(int64_t));
    }
    st.prefill_last_hidden.assign(prefill_last_hidden_f32, prefill_last_hidden_f32 + engine->hidden_dim);

    if (st.params.use_mute_split) {
        if (mute_override_f32) {
            st.mute_sim.assign(mute_override_f32, mute_override_f32 + engine->vocab_size);
        } else {
            st.mute_sim = engine->mute_sim_host;
        }
    } else {
        st.mute_sim.clear();
    }

    st.prefix_len = prompt_len;
    st.y_cur = prompt_len;
    st.curr_ptr = prompt_len;
    st.token_counter = 0;
    st.step_idx = 0;
    st.finished = false;
    st.active = true;
    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_decode_chunk(
    gsv_gpt_engine * engine,
    int64_t * out_tokens,
    int32_t max_out_tokens,
    const volatile int32_t * cancel_flag,
    gsv_gpt_cancel_cb cancel_cb,
    void * cancel_user_data,
    gsv_gpt_decode_chunk_result * out_result
) {
    if (!engine || !out_tokens || max_out_tokens <= 0 || !out_result) {
        return GSV_GPT_ERR_INVALID_ARG;
    }
    std::memset(out_result, 0, sizeof(*out_result));

    auto & st = engine->ar_state;
    if (!st.active) return GSV_GPT_ERR_INVALID_ARG;
    if (st.finished) {
        out_result->is_final = 1;
        out_result->n_tokens = 0;
        return GSV_GPT_OK;
    }

    auto is_cancelled = [&]() -> bool {
        if (cancel_flag && (*cancel_flag != 0)) return true;
        if (cancel_cb && (cancel_cb(cancel_user_data) != 0)) return true;
        return false;
    };

    const int32_t check_token_num = 2;
    const bool streaming = (st.params.streaming != 0);
    const bool use_mute = streaming && !st.mute_sim.empty();

    while (st.step_idx < st.max_gen_steps) {
        if (is_cancelled()) {
            st.active = false;
            st.finished = true;
            out_result->cancelled = 1;
            return GSV_GPT_ERR_CANCELLED;
        }

        const int32_t idx = st.step_idx;
        st.token_counter += 1;

        if (idx == 0) {
            engine->compute_host_predict_logits(st.prefill_last_hidden.data(), engine->ar_logits_buf.data());
        } else {
            int32_t prev_tok = static_cast<int32_t>(st.y_buf[static_cast<size_t>(st.y_cur - 1)]);
            engine->build_step_embedding(prev_tok, st.prefix_len + idx - 1, engine->ar_step_x_buf.data());
            // Run 24L transformer on iGPU (reads back 2 KiB hidden), then compute 1025x512 predict logits
            // in L2-cached C++ on CPU (~0.04 ms vs ~0.37 ms extra Vulkan dispatch on 2-CU iGPU, and exact FP32).
            float hidden_out[4096];
            std::vector<float> hidden_dyn;
            float * h_ptr = (engine->hidden_dim <= 4096) ? hidden_out : (hidden_dyn.resize(static_cast<size_t>(engine->hidden_dim)), hidden_dyn.data());
            int32_t rc = engine->run_step_internal(engine->ar_step_x_buf.data(), h_ptr, false);
            if (rc != GSV_GPT_OK) {
                st.active = false;
                st.finished = true;
                return rc;
            }
            engine->compute_host_predict_logits(h_ptr, engine->ar_logits_buf.data());
            out_result->steps_run += 1;
        }

        // Suppress EOS for first 11 steps (matches minimal_t2s.py:1030)
        const int32_t eff_vocab = (idx < 11 && engine->vocab_size > 1) ? (engine->vocab_size - 1) : engine->vocab_size;

        // Argmax check before sampling (matches minimal_t2s.py:1043)
        int32_t argmax_tok = 0;
        float argmax_val = engine->ar_logits_buf[0];
        for (int32_t v = 1; v < eff_vocab; ++v) {
            if (engine->ar_logits_buf[static_cast<size_t>(v)] > argmax_val) {
                argmax_val = engine->ar_logits_buf[static_cast<size_t>(v)];
                argmax_tok = v;
            }
        }

        int32_t sampled = engine->sample_token_cpp(engine->ar_logits_buf.data(), eff_vocab);
        st.y_buf[static_cast<size_t>(st.y_cur)] = static_cast<int64_t>(sampled);
        st.y_cur += 1;
        st.step_idx += 1;

        bool stop = false;
        if (st.params.early_stop_num > 0 && (st.y_cur - st.prefix_len) > st.params.early_stop_num) {
            stop = true;
        }
        if (argmax_tok == engine->eos_id || sampled == engine->eos_id) {
            stop = true;
            st.y_cur -= 1;
            st.token_counter -= 1;
        }
        if (idx == st.max_gen_steps - 1) {
            stop = true;
        }

        if (stop) {
            if (st.y_cur == 0) {
                st.y_buf[0] = 0;
                st.y_cur = 1;
            }
            st.finished = true;
            const int32_t start = streaming ? st.curr_ptr : st.prefix_len;
            const int32_t n = std::max<int32_t>(0, st.y_cur - start);
            if (n > max_out_tokens) return GSV_GPT_ERR_OOB;
            if (n > 0) {
                std::memcpy(out_tokens, st.y_buf.data() + start, static_cast<size_t>(n) * sizeof(int64_t));
            }
            out_result->n_tokens = n;
            out_result->is_final = 1;
            return GSV_GPT_OK;
        }

        if (streaming) {
            if (use_mute && st.token_counter >= st.params.chunk_length + check_token_num) {
                const int32_t seg_len = st.y_cur - st.curr_ptr;
                if (static_cast<int32_t>(engine->ar_score_buf.size()) < seg_len) {
                    engine->ar_score_buf.resize(static_cast<size_t>(seg_len));
                }
                for (int32_t i = 0; i < seg_len; ++i) {
                    int64_t tok = st.y_buf[static_cast<size_t>(st.curr_ptr + i)];
                    int32_t clamped = static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(tok, engine->vocab_size - 1)));
                    float sc = st.mute_sim[static_cast<size_t>(clamped)] - st.params.chunk_split_threshold;
                    engine->ar_score_buf[static_cast<size_t>(i)] = (sc < 0.0f) ? -1.0f : sc;
                }
                for (int32_t i = 0; i + 1 < seg_len; ++i) {
                    engine->ar_score_buf[static_cast<size_t>(i)] += engine->ar_score_buf[static_cast<size_t>(i + 1)];
                }
                int32_t best_i = 0;
                float best_s = engine->ar_score_buf[0];
                for (int32_t i = 1; i < seg_len; ++i) {
                    if (engine->ar_score_buf[static_cast<size_t>(i)] > best_s) {
                        best_s = engine->ar_score_buf[static_cast<size_t>(i)];
                        best_i = i;
                    }
                }
                if (best_s >= 0.0f && (best_i + 1) >= st.params.chunk_length) {
                    const int32_t split_len = best_i + 1;
                    if (split_len > max_out_tokens) return GSV_GPT_ERR_OOB;
                    std::memcpy(out_tokens, st.y_buf.data() + st.curr_ptr, static_cast<size_t>(split_len) * sizeof(int64_t));
                    st.token_counter -= split_len;
                    st.curr_ptr += split_len;
                    out_result->n_tokens = split_len;
                    out_result->is_final = 0;
                    return GSV_GPT_OK;
                }
            } else if (!use_mute && st.token_counter >= st.params.chunk_length) {
                const int32_t n = st.token_counter;
                if (n > max_out_tokens) return GSV_GPT_ERR_OOB;
                std::memcpy(out_tokens, st.y_buf.data() + st.curr_ptr, static_cast<size_t>(n) * sizeof(int64_t));
                st.curr_ptr += n;
                st.token_counter = 0;
                out_result->n_tokens = n;
                out_result->is_final = 0;
                return GSV_GPT_OK;
            }
        }
    }

    st.finished = true;
    const int32_t start = streaming ? st.curr_ptr : st.prefix_len;
    const int32_t n = std::max<int32_t>(0, st.y_cur - start);
    if (n > max_out_tokens) return GSV_GPT_ERR_OOB;
    if (n > 0) {
        std::memcpy(out_tokens, st.y_buf.data() + start, static_cast<size_t>(n) * sizeof(int64_t));
    }
    out_result->n_tokens = n;
    out_result->is_final = 1;
    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_set_kv_f16(
    gsv_gpt_engine * engine,
    const uint16_t * k_f16,
    const uint16_t * v_f16,
    int32_t n_kv
) {
    if (!engine || !k_f16 || !v_f16) return GSV_GPT_ERR_INVALID_ARG;
    if (n_kv < 0 || n_kv > engine->max_len) return GSV_GPT_ERR_OOB;
    // Note: buf_kv is zero-initialized at gsv_gpt_create and masked slots >= cur_len are -inf in attention;
    // skip redundant 24 MiB buffer clear and batch all 48 layer copies asynchronously for < 0.5 ms KV inject.
    if (n_kv > 0) {
        const size_t layer_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(engine->hidden_dim);
        const size_t layer_bytes = layer_elems * sizeof(uint16_t);
        const size_t nl = static_cast<size_t>(engine->n_layer);
        std::vector<size_t> offsets(nl, 0);
        std::vector<size_t> sizes(nl, layer_bytes);
        std::vector<size_t> data_offsets(nl);
        for (size_t l = 0; l < nl; ++l) {
            data_offsets[l] = l * layer_bytes;
        }
        ggml_backend_tensor_set_n(engine->k_cache.data(), k_f16, offsets.data(), sizes.data(), data_offsets.data(), nl);
        ggml_backend_tensor_set_n(engine->v_cache.data(), v_f16, offsets.data(), sizes.data(), data_offsets.data(), nl);
    }
    engine->cur_len = n_kv;
    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_get_kv_f16(
    gsv_gpt_engine * engine,
    uint16_t * out_k_f16,
    uint16_t * out_v_f16,
    int32_t max_kv
) {
    if (!engine || !out_k_f16 || !out_v_f16) return GSV_GPT_ERR_INVALID_ARG;
    if (max_kv < engine->cur_len) return GSV_GPT_ERR_OOB;
    const int32_t n_kv = engine->cur_len;
    if (n_kv > 0) {
        const size_t layer_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(engine->hidden_dim);
        const size_t layer_bytes = layer_elems * sizeof(uint16_t);
        for (int32_t l = 0; l < engine->n_layer; ++l) {
            ggml_backend_tensor_get_async(
                engine->backend,
                engine->k_cache[static_cast<size_t>(l)],
                out_k_f16 + static_cast<size_t>(l) * layer_elems,
                0,
                layer_bytes);
            ggml_backend_tensor_get_async(
                engine->backend,
                engine->v_cache[static_cast<size_t>(l)],
                out_v_f16 + static_cast<size_t>(l) * layer_elems,
                0,
                layer_bytes);
        }
        ggml_backend_synchronize(engine->backend);
    }
    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_reset(gsv_gpt_engine * engine) {
    if (!engine) return GSV_GPT_ERR_INVALID_ARG;
    engine->cur_len = 0;
    engine->ar_state.active = false;
    engine->ar_state.finished = false;
    return GSV_GPT_OK;
}

GSV_GPT_API int32_t gsv_gpt_get_info(
    const gsv_gpt_engine * engine,
    gsv_gpt_info * out_info
) {
    if (!engine || !out_info) return GSV_GPT_ERR_INVALID_ARG;
    std::memset(out_info, 0, sizeof(*out_info));
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", engine->device_name.c_str());
    std::snprintf(out_info->backend_name, sizeof(out_info->backend_name), "%s", engine->backend_name.c_str());
    out_info->n_layer = engine->n_layer;
    out_info->hidden_dim = engine->hidden_dim;
    out_info->n_head = engine->n_head;
    out_info->head_dim = engine->head_dim;
    out_info->ffn_dim = engine->ffn_dim;
    out_info->max_len = engine->max_len;
    out_info->cur_len = engine->cur_len;
    out_info->using_flash_attn = engine->using_flash_attn ? 1 : 0;
    out_info->weights_bytes = engine->weights_bytes + engine->aux_bytes;
    out_info->kv_bytes = engine->kv_bytes;
    out_info->compute_bytes = engine->compute_bytes;
    out_info->total_memory_bytes = engine->weights_bytes + engine->aux_bytes + engine->kv_bytes + engine->compute_bytes;
    return GSV_GPT_OK;
}

GSV_GPT_API void gsv_gpt_destroy(gsv_gpt_engine * engine) {
    delete engine;
}

} // extern "C"
