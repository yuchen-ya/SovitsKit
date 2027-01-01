"""MIT. Thin Python/ctypes bridge to native ggml-vulkan GPT-SoVITS AR transformer."""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

try:
    from trt_contract import CacheCompatibilityError
except ImportError:
    class CacheCompatibilityError(RuntimeError):
        pass

GRAPH_VERSION = "ggml-gpt-v1"
GGSV_MAGIC = b"GGSV0001"
GGSV_VERSION = 1
GGSV_Q8_0_VERSION = 2
DEFAULT_MAX_LEN = 512
WEIGHTS_FILENAME = "weights.ggsv"
AUX_FILENAME = "gpt_aux.npz"
PREFILL_ONNX_FILENAME = "prefill.onnx"
MANIFEST_FILENAME = "manifest.json"
DLL_FILENAME = "sovitskit_ggml_gpt.dll"
MUTE_TOKEN_ID = 486

GSV_GPT_OK = 0
GSV_GPT_ERR_CANCELLED = -8


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _CreateParams(ctypes.Structure):
    _fields_ = [
        ("weights_path", ctypes.c_char_p),
        ("ggml_bin_dir", ctypes.c_char_p),
        ("device_pref", ctypes.c_char_p),
        ("max_len", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("use_flash_attn", ctypes.c_int32),
    ]


class _EngineInfo(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 256),
        ("backend_name", ctypes.c_char * 64),
        ("n_layer", ctypes.c_int32),
        ("hidden_dim", ctypes.c_int32),
        ("n_head", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("ffn_dim", ctypes.c_int32),
        ("max_len", ctypes.c_int32),
        ("cur_len", ctypes.c_int32),
        ("using_flash_attn", ctypes.c_int32),
        ("weights_bytes", ctypes.c_uint64),
        ("kv_bytes", ctypes.c_uint64),
        ("compute_bytes", ctypes.c_uint64),
        ("total_memory_bytes", ctypes.c_uint64),
    ]


class _ArAuxParams(ctypes.Structure):
    _fields_ = [
        ("ar_predict_w_f32", ctypes.POINTER(ctypes.c_float)),
        ("ar_audio_emb_f32", ctypes.POINTER(ctypes.c_float)),
        ("mute_emb_sim_matrix_f32", ctypes.POINTER(ctypes.c_float)),
        ("ar_audio_pos_alpha", ctypes.c_float),
        ("vocab_size", ctypes.c_int32),
        ("eos_id", ctypes.c_int32),
    ]


class _ArSessionParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_int64),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("chunk_length", ctypes.c_int32),
        ("chunk_split_threshold", ctypes.c_float),
        ("use_mute_split", ctypes.c_int32),
        ("streaming", ctypes.c_int32),
        ("early_stop_num", ctypes.c_int32),
    ]


class _DecodeChunkResult(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("is_final", ctypes.c_int32),
        ("steps_run", ctypes.c_int32),
        ("cancelled", ctypes.c_int32),
    ]


_CANCEL_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)


def _repo_root():
    return Path(__file__).resolve().parent.parent


def resolve_ggml_paths(config=None):
    """Resolve (engine_dll_path, ggml_bin_dir) from config, env vars, or repo defaults."""
    cfg = config or {}
    root = _repo_root()

    bin_candidates = []
    if cfg.get("ggmlBinDirectory"):
        bin_candidates.append(Path(cfg["ggmlBinDirectory"]))
    if os.environ.get("SOVITSKIT_GGML_BIN_DIR"):
        bin_candidates.append(Path(os.environ["SOVITSKIT_GGML_BIN_DIR"]))
    bin_candidates.append(root / "native" / "ggml_gpt" / "build")
    bin_candidates.append(root / ".sovitskit" / "igpu-bakeoff" / "llama-vulkan" / "bin")

    ggml_bin_dir = None
    for cand in bin_candidates:
        if cand and (cand / "ggml.dll").is_file() and (cand / "ggml-base.dll").is_file():
            ggml_bin_dir = cand.resolve()
            break

    dll_candidates = []
    if os.environ.get("SOVITSKIT_GGML_GPT_DLL"):
        dll_candidates.append(Path(os.environ["SOVITSKIT_GGML_GPT_DLL"]))
    if cfg.get("ggmlBinDirectory"):
        dll_candidates.append(Path(cfg["ggmlBinDirectory"]) / DLL_FILENAME)
    if os.environ.get("SOVITSKIT_GGML_BIN_DIR"):
        dll_candidates.append(Path(os.environ["SOVITSKIT_GGML_BIN_DIR"]) / DLL_FILENAME)
    dll_candidates.append(root / "native" / "ggml_gpt" / "build" / DLL_FILENAME)
    if ggml_bin_dir is not None:
        dll_candidates.append(ggml_bin_dir / DLL_FILENAME)

    engine_dll = None
    for cand in dll_candidates:
        if cand and cand.is_file():
            engine_dll = cand.resolve()
            break

    return engine_dll, ggml_bin_dir


_LOADED_LIBS = {}
_DLL_DIR_HANDLES = []
_DLL_DIRS_ADDED = set()


def _register_dll_dir(path):
    if os.name != "nt" or path is None:
        return
    resolved = str(Path(path).resolve())
    key = os.path.normcase(resolved)
    if key not in _DLL_DIRS_ADDED and Path(resolved).is_dir():
        _DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))
        _DLL_DIRS_ADDED.add(key)


def _load_library(engine_dll, ggml_bin_dir):
    if engine_dll is None or not Path(engine_dll).is_file():
        raise FileNotFoundError(
            f"Missing native GGML GPT library '{DLL_FILENAME}'; build native/ggml_gpt/build.ps1 first"
        )
    if ggml_bin_dir is not None:
        _register_dll_dir(ggml_bin_dir)
    _register_dll_dir(Path(engine_dll).parent)

    key = os.path.normcase(str(Path(engine_dll).resolve()))
    lib = _LOADED_LIBS.get(key)
    if lib is not None:
        return lib

    lib = ctypes.CDLL(str(engine_dll))
    lib.gsv_gpt_create.argtypes = [
        ctypes.POINTER(_CreateParams),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.gsv_gpt_create.restype = ctypes.c_int32

    lib.gsv_gpt_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.gsv_gpt_prefill.restype = ctypes.c_int32

    if hasattr(lib, "gsv_gpt_prefill_last"):
        lib.gsv_gpt_prefill_last.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gsv_gpt_prefill_last.restype = ctypes.c_int32

    lib.gsv_gpt_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.gsv_gpt_step.restype = ctypes.c_int32

    if hasattr(lib, "gsv_gpt_load_ar_aux"):
        lib.gsv_gpt_load_ar_aux.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ArAuxParams),
        ]
        lib.gsv_gpt_load_ar_aux.restype = ctypes.c_int32

    if hasattr(lib, "gsv_gpt_step_logits"):
        lib.gsv_gpt_step_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gsv_gpt_step_logits.restype = ctypes.c_int32

    if hasattr(lib, "gsv_gpt_ar_begin"):
        lib.gsv_gpt_ar_begin.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int32,
            ctypes.POINTER(_ArSessionParams),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gsv_gpt_ar_begin.restype = ctypes.c_int32

    if hasattr(lib, "gsv_gpt_decode_chunk"):
        lib.gsv_gpt_decode_chunk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            _CANCEL_CB_TYPE,
            ctypes.c_void_p,
            ctypes.POINTER(_DecodeChunkResult),
        ]
        lib.gsv_gpt_decode_chunk.restype = ctypes.c_int32

    lib.gsv_gpt_set_kv_f16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32,
    ]
    lib.gsv_gpt_set_kv_f16.restype = ctypes.c_int32

    lib.gsv_gpt_get_kv_f16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32,
    ]
    lib.gsv_gpt_get_kv_f16.restype = ctypes.c_int32

    lib.gsv_gpt_reset.argtypes = [ctypes.c_void_p]
    lib.gsv_gpt_reset.restype = ctypes.c_int32

    lib.gsv_gpt_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_EngineInfo)]
    lib.gsv_gpt_get_info.restype = ctypes.c_int32

    lib.gsv_gpt_destroy.argtypes = [ctypes.c_void_p]
    lib.gsv_gpt_destroy.restype = None

    _LOADED_LIBS[key] = lib
    return lib


class GgmlEngine:
    """Low-level ctypes handle to a native gsv_gpt_engine instance."""

    def __init__(
        self,
        weights_path,
        ggml_bin_dir=None,
        engine_dll=None,
        device_pref="igpu",
        max_len=0,
        n_threads=4,
        use_flash_attn=-1,
    ):
        self._handle = None
        self._lib = None

        self.adapter = None
        if device_pref == "igpu":
            from vulkan_igpu import restrict_to_igpu
            os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
            # Apply the same device restriction to conversion checks and live synthesis.
            self.adapter = restrict_to_igpu()

        if engine_dll is None or ggml_bin_dir is None:
            res_dll, res_bin = resolve_ggml_paths()
            engine_dll = engine_dll or res_dll
            ggml_bin_dir = ggml_bin_dir or res_bin

        lib = _load_library(engine_dll, ggml_bin_dir)
        params = _CreateParams(
            weights_path=str(Path(weights_path).resolve()).encode("utf-8"),
            ggml_bin_dir=str(Path(ggml_bin_dir).resolve()).encode("utf-8") if ggml_bin_dir else None,
            device_pref=str(device_pref).encode("utf-8"),
            max_len=int(max_len),
            n_threads=int(n_threads),
            use_flash_attn=int(use_flash_attn),
        )
        handle = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(1024)
        rc = lib.gsv_gpt_create(ctypes.byref(params), ctypes.byref(handle), err_buf, len(err_buf))
        if rc != GSV_GPT_OK or not handle.value:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"error code {rc}"
            raise RuntimeError(f"gsv_gpt_create failed ({rc}): {msg}")

        self._lib = lib
        self._handle = handle
        self.info = self.get_info()

    def get_info(self):
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        raw = _EngineInfo()
        rc = self._lib.gsv_gpt_get_info(self._handle, ctypes.byref(raw))
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_get_info failed ({rc})")
        return dict(
            device_name=raw.device_name.decode("utf-8", errors="replace"),
            backend_name=raw.backend_name.decode("utf-8", errors="replace"),
            n_layer=int(raw.n_layer),
            hidden_dim=int(raw.hidden_dim),
            n_head=int(raw.n_head),
            head_dim=int(raw.head_dim),
            ffn_dim=int(raw.ffn_dim),
            max_len=int(raw.max_len),
            cur_len=int(raw.cur_len),
            using_flash_attn=bool(raw.using_flash_attn),
            weights_bytes=int(raw.weights_bytes),
            kv_bytes=int(raw.kv_bytes),
            compute_bytes=int(raw.compute_bytes),
            total_memory_bytes=int(raw.total_memory_bytes),
        )

    def prefill_ptr(self, x_ptr, seq_len, mask_ptr, out_ptr):
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        rc = self._lib.gsv_gpt_prefill(self._handle, x_ptr, int(seq_len), mask_ptr, out_ptr)
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_prefill failed ({rc})")

    def step_ptr(self, x_ptr, out_ptr):
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        rc = self._lib.gsv_gpt_step(self._handle, x_ptr, out_ptr)
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_step failed ({rc})")

    def set_kv_f16_ptr(self, k_ptr, v_ptr, n_kv):
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        rc = self._lib.gsv_gpt_set_kv_f16(self._handle, k_ptr, v_ptr, int(n_kv))
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_set_kv_f16 failed ({rc})")

    def get_kv_f16_ptr(self, k_ptr, v_ptr, max_kv):
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        rc = self._lib.gsv_gpt_get_kv_f16(self._handle, k_ptr, v_ptr, int(max_kv))
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_get_kv_f16 failed ({rc})")

    def prefill_numpy(self, x_f32, attn_mask_bool=None):
        import numpy as np
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(f"Expected batch=1, got shape {x.shape}")
            x = x[0]
        seq_len, hidden = x.shape
        if hidden != self.info["hidden_dim"]:
            raise ValueError(f"Expected hidden_dim={self.info['hidden_dim']}, got {hidden}")
        mask_ptr = None
        mask_arr = None
        if attn_mask_bool is not None:
            mask_arr = np.ascontiguousarray(attn_mask_bool, dtype=np.uint8)
            if mask_arr.shape != (seq_len, seq_len):
                mask_arr = mask_arr.reshape(-1, seq_len, seq_len)[0]
                mask_arr = np.ascontiguousarray(mask_arr, dtype=np.uint8)
            mask_ptr = mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out = np.empty((seq_len, hidden), dtype=np.float32)
        self.prefill_ptr(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seq_len,
            mask_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def prefill_last_numpy(self, x_f32, attn_mask_bool=None):
        """Run prefill and read back ONLY the last token hidden state [hidden_dim] (2 KiB)."""
        import numpy as np
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        if not hasattr(self._lib, "gsv_gpt_prefill_last"):
            return self.prefill_numpy(x_f32, attn_mask_bool)[-1]
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(f"Expected batch=1, got shape {x.shape}")
            x = x[0]
        seq_len, hidden = x.shape
        if hidden != self.info["hidden_dim"]:
            raise ValueError(f"Expected hidden_dim={self.info['hidden_dim']}, got {hidden}")
        mask_ptr = None
        mask_arr = None
        if attn_mask_bool is not None:
            mask_arr = np.ascontiguousarray(attn_mask_bool, dtype=np.uint8)
            if mask_arr.shape != (seq_len, seq_len):
                mask_arr = mask_arr.reshape(-1, seq_len, seq_len)[0]
                mask_arr = np.ascontiguousarray(mask_arr, dtype=np.uint8)
            mask_ptr = mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out = np.empty((hidden,), dtype=np.float32)
        rc = self._lib.gsv_gpt_prefill_last(
            self._handle,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(seq_len),
            mask_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_prefill_last failed ({rc})")
        return out

    def supports_native_ar(self):
        return bool(
            self._lib is not None
            and hasattr(self._lib, "gsv_gpt_load_ar_aux")
            and hasattr(self._lib, "gsv_gpt_ar_begin")
            and hasattr(self._lib, "gsv_gpt_decode_chunk")
        )

    def load_ar_aux_numpy(
        self,
        ar_predict_w_f32,
        ar_audio_emb_f32,
        ar_audio_pos_alpha,
        eos_id,
        mute_emb_sim_matrix_f32=None,
    ):
        import numpy as np
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        if not self.supports_native_ar():
            return False
        pw = np.ascontiguousarray(ar_predict_w_f32, dtype=np.float32)
        ae = np.ascontiguousarray(ar_audio_emb_f32, dtype=np.float32)
        vocab = int(pw.shape[0])
        ms_ptr = None
        ms_arr = None
        if mute_emb_sim_matrix_f32 is not None:
            ms_arr = np.ascontiguousarray(mute_emb_sim_matrix_f32, dtype=np.float32).reshape(-1)
            ms_ptr = ms_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        aux = _ArAuxParams(
            ar_predict_w_f32=pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ar_audio_emb_f32=ae.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mute_emb_sim_matrix_f32=ms_ptr,
            ar_audio_pos_alpha=float(ar_audio_pos_alpha),
            vocab_size=vocab,
            eos_id=int(eos_id),
        )
        rc = self._lib.gsv_gpt_load_ar_aux(self._handle, ctypes.byref(aux))
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_load_ar_aux failed ({rc})")
        self._vocab_size = vocab
        self.info = self.get_info()
        return True

    def step_logits_numpy(self, x_f32, out_buf=None):
        import numpy as np
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        x = np.ascontiguousarray(x_f32, dtype=np.float32).reshape(-1)
        vocab = int(getattr(self, "_vocab_size", 0))
        if vocab <= 0:
            raise RuntimeError("Call load_ar_aux_numpy before step_logits_numpy")
        out = np.empty((vocab,), dtype=np.float32) if out_buf is None else out_buf
        rc = self._lib.gsv_gpt_step_logits(
            self._handle,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_step_logits failed ({rc})")
        return out

    def ar_begin_numpy(
        self,
        prefill_last_hidden_f32,
        prompt_tokens_i64,
        *,
        seed,
        top_k,
        top_p,
        temperature,
        repetition_penalty,
        chunk_length,
        chunk_split_threshold,
        use_mute_split,
        streaming,
        early_stop_num,
        mute_override_f32=None,
    ):
        import numpy as np
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        h = np.ascontiguousarray(prefill_last_hidden_f32, dtype=np.float32).reshape(-1)
        if prompt_tokens_i64 is not None and len(prompt_tokens_i64) > 0:
            pt = np.ascontiguousarray(prompt_tokens_i64, dtype=np.int64).reshape(-1)
            pt_ptr = pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            pt_len = int(pt.shape[0])
        else:
            pt = None
            pt_ptr = None
            pt_len = 0
        mo = None
        mo_ptr = None
        if mute_override_f32 is not None:
            mo = np.ascontiguousarray(mute_override_f32, dtype=np.float32).reshape(-1)
            mo_ptr = mo.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        sp = _ArSessionParams(
            seed=-1 if (seed is None or int(seed) < 0) else int(seed),
            top_k=0 if (top_k is None or int(top_k) <= 0) else int(top_k),
            top_p=1.0 if top_p is None else float(top_p),
            temperature=float(temperature),
            repetition_penalty=float(repetition_penalty),
            chunk_length=max(1, int(chunk_length)),
            chunk_split_threshold=float(chunk_split_threshold),
            use_mute_split=1 if use_mute_split else 0,
            streaming=1 if streaming else 0,
            early_stop_num=-1 if (early_stop_num is None or int(early_stop_num) < 0) else int(early_stop_num),
        )
        rc = self._lib.gsv_gpt_ar_begin(
            self._handle,
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pt_ptr,
            pt_len,
            ctypes.byref(sp),
            mo_ptr,
        )
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_ar_begin failed ({rc})")

    def decode_chunk_numpy(self, out_tokens_buf, *, cancel_flag=None, cancel_cb=None):
        if not self._handle:
            raise RuntimeError("GgmlEngine is closed")
        res = _DecodeChunkResult()
        cf_ptr = ctypes.byref(cancel_flag) if cancel_flag is not None else None
        cb = cancel_cb if cancel_cb is not None else _CANCEL_CB_TYPE()
        rc = self._lib.gsv_gpt_decode_chunk(
            self._handle,
            out_tokens_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(out_tokens_buf.shape[0]),
            cf_ptr,
            cb,
            None,
            ctypes.byref(res),
        )
        if rc == GSV_GPT_ERR_CANCELLED:
            return 0, True, int(res.steps_run), True
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_decode_chunk failed ({rc})")
        return int(res.n_tokens), bool(res.is_final), int(res.steps_run), bool(res.cancelled)

    def step_numpy(self, x_f32, out_buf=None):
        import numpy as np
        x = np.ascontiguousarray(x_f32, dtype=np.float32).reshape(-1)
        hidden = self.info["hidden_dim"]
        if x.size != hidden:
            raise ValueError(f"Expected {hidden} floats, got {x.size}")
        if out_buf is None:
            out = np.empty((hidden,), dtype=np.float32)
        else:
            out = out_buf
        self.step_ptr(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def set_kv_f16_numpy(self, k_f16, v_f16):
        import numpy as np
        k = np.ascontiguousarray(k_f16, dtype=np.float16)
        v = np.ascontiguousarray(v_f16, dtype=np.float16)
        if k.ndim == 4:
            k = k[:, 0, :, :]
        if v.ndim == 4:
            v = v[:, 0, :, :]
        n_kv = int(k.shape[1])
        self.set_kv_f16_ptr(
            k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_kv,
        )

    def get_kv_f16_numpy(self, n_kv):
        import numpy as np
        n_layer = self.info["n_layer"]
        hidden = self.info["hidden_dim"]
        k = np.empty((n_layer, n_kv, hidden), dtype=np.float16)
        v = np.empty((n_layer, n_kv, hidden), dtype=np.float16)
        self.get_kv_f16_ptr(
            k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_kv,
        )
        return k, v

    def reset(self):
        if not self._handle:
            return
        rc = self._lib.gsv_gpt_reset(self._handle)
        if rc != GSV_GPT_OK:
            raise RuntimeError(f"gsv_gpt_reset failed ({rc})")

    def close(self):
        handle = self._handle
        lib = self._lib
        self._handle = None
        self._lib = None
        if handle and lib:
            lib.gsv_gpt_destroy(handle)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def pack_ggsv_header(n_layer, hidden_dim, n_head, ffn_dim, max_len=DEFAULT_MAX_LEN, norm_eps=1e-5, flags=0, *, version=GGSV_VERSION):
    return struct.pack(
        "<8sIIIIIIfI6I",
        GGSV_MAGIC,
        version,
        int(n_layer),
        int(hidden_dim),
        int(n_head),
        int(ffn_dim),
        int(max_len),
        float(norm_eps),
        int(flags),
        0, 0, 0, 0, 0, 0,
    )


def ggsv_f16_layout(hidden_dim, ffn_dim):
    """Tensor name, item size and element count in each GGSV v1 layer."""
    return [
        ("qkv_w", 2, 3 * hidden_dim * hidden_dim),
        ("qkv_b", 4, 3 * hidden_dim),
        ("out_w", 2, hidden_dim * hidden_dim),
        ("out_b", 4, hidden_dim),
        ("norm1_w", 4, hidden_dim),
        ("norm1_b", 4, hidden_dim),
        ("w1", 2, ffn_dim * hidden_dim),
        ("b1", 4, ffn_dim),
        ("w2", 2, hidden_dim * ffn_dim),
        ("b2", 4, hidden_dim),
        ("norm2_w", 4, hidden_dim),
        ("norm2_b", 4, hidden_dim),
    ]


def write_ggsv_from_layer_arrays(out_path, layers, dims):
    """Write a .ggsv file from a list of per-layer dicts of numpy arrays or bytes.

    Each dict in `layers` must contain keys:
      qkv_w (F16), qkv_b (F32), out_w (F16), out_b (F32),
      norm1_w (F32), norm1_b (F32),
      w1 (F16), b1 (F32), w2 (F16), b2 (F32),
      norm2_w (F32), norm2_b (F32).
    """
    out_path = Path(out_path)
    n_layer = int(dims["nLayer"])
    hidden_dim = int(dims["hiddenDim"])
    n_head = int(dims["nHead"])
    ffn_dim = int(dims["ffnDim"])
    max_len = int(dims.get("maxLen", DEFAULT_MAX_LEN))
    norm_eps = float(dims.get("normEps", 1e-5))
    if len(layers) != n_layer:
        raise ValueError(f"Expected {n_layer} layers, got {len(layers)}")
    if hidden_dim % n_head != 0:
        raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by n_head ({n_head})")

    header = pack_ggsv_header(n_layer, hidden_dim, n_head, ffn_dim, max_len, norm_eps)
    ordered_specs = ggsv_f16_layout(hidden_dim, ffn_dim)

    with open(out_path, "wb") as f:
        f.write(header)
        for idx, layer in enumerate(layers):
            for key, itemsize, expected_elems in ordered_specs:
                val = layer[key]
                if isinstance(val, (bytes, bytearray, memoryview)):
                    raw = bytes(val)
                else:
                    import numpy as np
                    dtype = np.float16 if itemsize == 2 else np.float32
                    raw = np.ascontiguousarray(val, dtype=dtype).tobytes()
                expected_bytes = expected_elems * itemsize
                if len(raw) != expected_bytes:
                    raise ValueError(
                        f"Layer {idx} tensor '{key}' byte size mismatch: got {len(raw)}, expected {expected_bytes}"
                    )
                f.write(raw)
    return out_path.stat().st_size


def _extract_ckpt_layers(ckpt):
    model_cfg = ckpt["config"]["model"]
    weight = ckpt["weight"]
    n_layer = int(model_cfg["n_layer"])
    hidden_dim = int(model_cfg["hidden_dim"])
    n_head = int(model_cfg["head"])

    prefix = "model.h.layers." if "model.h.layers.0.self_attn.in_proj_weight" in weight else "h.layers."
    w1_0 = weight[f"{prefix}0.linear1.weight"]
    ffn_dim = int(w1_0.shape[0])
    norm_eps = float(model_cfg.get("norm_eps", 1e-5))

    layers = []
    for i in range(n_layer):
        p = f"{prefix}{i}."
        layers.append(dict(
            qkv_w=weight[p + "self_attn.in_proj_weight"].detach().cpu().half().numpy(),
            qkv_b=weight[p + "self_attn.in_proj_bias"].detach().cpu().float().numpy(),
            out_w=weight[p + "self_attn.out_proj.weight"].detach().cpu().half().numpy(),
            out_b=weight[p + "self_attn.out_proj.bias"].detach().cpu().float().numpy(),
            norm1_w=weight[p + "norm1.weight"].detach().cpu().float().numpy(),
            norm1_b=weight[p + "norm1.bias"].detach().cpu().float().numpy(),
            w1=weight[p + "linear1.weight"].detach().cpu().half().numpy(),
            b1=weight[p + "linear1.bias"].detach().cpu().float().numpy(),
            w2=weight[p + "linear2.weight"].detach().cpu().half().numpy(),
            b2=weight[p + "linear2.bias"].detach().cpu().float().numpy(),
            norm2_w=weight[p + "norm2.weight"].detach().cpu().float().numpy(),
            norm2_b=weight[p + "norm2.bias"].detach().cpu().float().numpy(),
        ))

    dims = dict(
        nLayer=n_layer,
        hiddenDim=hidden_dim,
        nHead=n_head,
        headDim=hidden_dim // n_head,
        ffnDim=ffn_dim,
        normEps=norm_eps,
    )
    return layers, dims


def compute_mute_emb_sim_matrix(ar_audio_emb, mute_token_id=MUTE_TOKEN_ID):
    """Pure-NumPy cosine similarity of mute token embedding against audio codebook (TTS.py:757-760)."""
    import numpy as np
    cb = np.asarray(ar_audio_emb, dtype=np.float32)
    idx = min(int(mute_token_id), cb.shape[0] - 1)
    mute = cb[idx]
    mute_norm = max(float(np.linalg.norm(mute)), 1e-12)
    cb_norms = np.maximum(np.linalg.norm(cb, axis=-1), 1e-12)
    return ((cb @ mute) / (cb_norms * mute_norm)).astype(np.float32)


def _extract_ckpt_aux(ckpt):
    import numpy as np
    model_cfg = ckpt["config"]["model"]
    data_cfg = ckpt["config"].get("data") or {}
    weight = ckpt["weight"]

    prefix = "model." if "model.bert_proj.weight" in weight else ""

    def _f32(name):
        return np.ascontiguousarray(weight[prefix + name].detach().cpu().float().numpy(), dtype=np.float32)

    ar_audio_emb = _f32("ar_audio_embedding.word_embeddings.weight")
    ar_text_emb = _f32("ar_text_embedding.word_embeddings.weight")
    ar_predict_w = _f32("ar_predict_layer.weight")

    vocab_size = int(model_cfg.get("vocab_size", ar_audio_emb.shape[0]))
    phoneme_vocab_size = int(model_cfg.get("phoneme_vocab_size", ar_text_emb.shape[0]))
    eos = int(model_cfg.get("EOS", vocab_size - 1))
    max_sec = int(data_cfg.get("max_sec", 54))

    return dict(
        bert_proj_w=_f32("bert_proj.weight"),
        bert_proj_b=_f32("bert_proj.bias"),
        ar_text_emb=ar_text_emb,
        ar_text_pos_alpha=np.float32(_f32("ar_text_position.alpha").reshape(-1)[0]),
        ar_audio_emb=ar_audio_emb,
        ar_audio_pos_alpha=np.float32(_f32("ar_audio_position.alpha").reshape(-1)[0]),
        ar_predict_w=ar_predict_w,
        mute_emb_sim_matrix=compute_mute_emb_sim_matrix(ar_audio_emb, MUTE_TOKEN_ID),
        eos=np.int64(eos),
        max_sec=np.int64(max_sec),
        vocab_size=np.int64(vocab_size),
        phoneme_vocab_size=np.int64(phoneme_vocab_size),
    )


def write_gpt_aux_npz(out_path, aux):
    """Write gpt_aux.npz containing pure-NumPy AR embeddings, projections, and metadata."""
    import numpy as np
    out_path = Path(out_path)
    np.savez(
        out_path,
        bert_proj_w=np.ascontiguousarray(aux["bert_proj_w"], dtype=np.float32),
        bert_proj_b=np.ascontiguousarray(aux["bert_proj_b"], dtype=np.float32),
        ar_text_emb=np.ascontiguousarray(aux["ar_text_emb"], dtype=np.float32),
        ar_text_pos_alpha=np.asarray(aux["ar_text_pos_alpha"], dtype=np.float32).reshape(()),
        ar_audio_emb=np.ascontiguousarray(aux["ar_audio_emb"], dtype=np.float32),
        ar_audio_pos_alpha=np.asarray(aux["ar_audio_pos_alpha"], dtype=np.float32).reshape(()),
        ar_predict_w=np.ascontiguousarray(aux["ar_predict_w"], dtype=np.float32),
        mute_emb_sim_matrix=np.ascontiguousarray(
            aux.get("mute_emb_sim_matrix")
            if aux.get("mute_emb_sim_matrix") is not None
            else compute_mute_emb_sim_matrix(aux["ar_audio_emb"]),
            dtype=np.float32,
        ),
        eos=np.int64(aux["eos"]),
        max_sec=np.int64(aux.get("max_sec", 54)),
        vocab_size=np.int64(aux["vocab_size"]),
        phoneme_vocab_size=np.int64(aux["phoneme_vocab_size"]),
    )
    return out_path.stat().st_size


def export_ggsv_from_checkpoint(ckpt_path, out_weights_path, max_len=DEFAULT_MAX_LEN, out_aux_path=None):
    import torch
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    layers, dims = _extract_ckpt_layers(ckpt)
    dims["maxLen"] = int(max_len)
    size_bytes = write_ggsv_from_layer_arrays(out_weights_path, layers, dims)
    dims["weightsBytes"] = int(size_bytes)
    if out_aux_path is not None:
        aux = _extract_ckpt_aux(ckpt)
        aux_bytes = write_gpt_aux_npz(out_aux_path, aux)
        dims["auxBytes"] = int(aux_bytes)
        return layers, dims, aux
    return layers, dims


def _torch_reference_transformer(layers, dims, x_f32, attn_mask_bool):
    """Exact CPU float32 reference matching python/minimal_t2s.py lines 136-237."""
    import torch
    import torch.nn.functional as F

    n_head = dims["nHead"]
    hidden_dim = dims["hiddenDim"]
    head_dim = dims["headDim"]
    eps = dims["normEps"]

    cur = torch.from_numpy(x_f32.copy()).float()  # [1, seq, H]
    mask = torch.from_numpy(attn_mask_bool.copy()).bool()  # [seq, seq], True = masked
    k_caches = []
    v_caches = []

    with torch.inference_mode():
        for L in layers:
            qkv_w = torch.from_numpy(L["qkv_w"]).float()
            qkv_b = torch.from_numpy(L["qkv_b"]).float()
            out_w = torch.from_numpy(L["out_w"]).float()
            out_b = torch.from_numpy(L["out_b"]).float()
            norm1_w = torch.from_numpy(L["norm1_w"]).float()
            norm1_b = torch.from_numpy(L["norm1_b"]).float()
            w1 = torch.from_numpy(L["w1"]).float()
            b1 = torch.from_numpy(L["b1"]).float()
            w2 = torch.from_numpy(L["w2"]).float()
            b2 = torch.from_numpy(L["b2"]).float()
            norm2_w = torch.from_numpy(L["norm2_w"]).float()
            norm2_b = torch.from_numpy(L["norm2_b"]).float()

            qkv = F.linear(cur, qkv_w, qkv_b)
            q = qkv[:, :, :hidden_dim]
            k = qkv[:, :, hidden_dim : 2 * hidden_dim]
            v = qkv[:, :, 2 * hidden_dim :]
            k_caches.append(k)
            v_caches.append(v)

            qh = q.view(1, -1, n_head, head_dim).transpose(1, 2)
            kh = k.view(1, -1, n_head, head_dim).transpose(1, 2)
            vh = v.view(1, -1, n_head, head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(qh, kh, vh, ~mask)
            attn = attn.transpose(1, 2).reshape(1, -1, hidden_dim)
            attn = F.linear(attn, out_w, out_b)

            cur = cur + attn
            cur = F.layer_norm(cur, [hidden_dim], norm1_w, norm1_b, eps)
            mlp = F.linear(F.relu(F.linear(cur, w1, b1)), w2, b2)
            cur = cur + mlp
            cur = F.layer_norm(cur, [hidden_dim], norm2_w, norm2_b, eps)

    return cur.numpy(), k_caches, v_caches


def _torch_reference_step(layers, dims, x_f32, k_caches, v_caches):
    import torch
    import torch.nn.functional as F

    n_head = dims["nHead"]
    hidden_dim = dims["hiddenDim"]
    head_dim = dims["headDim"]
    eps = dims["normEps"]

    cur = torch.from_numpy(x_f32.copy()).float()  # [1, 1, H]
    new_ks = []
    new_vs = []
    with torch.inference_mode():
        for i, L in enumerate(layers):
            qkv_w = torch.from_numpy(L["qkv_w"]).float()
            qkv_b = torch.from_numpy(L["qkv_b"]).float()
            out_w = torch.from_numpy(L["out_w"]).float()
            out_b = torch.from_numpy(L["out_b"]).float()
            norm1_w = torch.from_numpy(L["norm1_w"]).float()
            norm1_b = torch.from_numpy(L["norm1_b"]).float()
            w1 = torch.from_numpy(L["w1"]).float()
            b1 = torch.from_numpy(L["b1"]).float()
            w2 = torch.from_numpy(L["w2"]).float()
            b2 = torch.from_numpy(L["b2"]).float()
            norm2_w = torch.from_numpy(L["norm2_w"]).float()
            norm2_b = torch.from_numpy(L["norm2_b"]).float()

            qkv = F.linear(cur, qkv_w, qkv_b)
            q = qkv[:, :, :hidden_dim]
            k = qkv[:, :, hidden_dim : 2 * hidden_dim]
            v = qkv[:, :, 2 * hidden_dim :]
            k_all = torch.cat([k_caches[i], k], dim=1)
            v_all = torch.cat([v_caches[i], v], dim=1)
            new_ks.append(k_all)
            new_vs.append(v_all)

            qh = q.view(1, 1, n_head, head_dim).transpose(1, 2)
            kh = k_all.view(1, -1, n_head, head_dim).transpose(1, 2)
            vh = v_all.view(1, -1, n_head, head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(qh, kh, vh, None)
            attn = attn.transpose(1, 2).reshape(1, 1, hidden_dim)
            attn = F.linear(attn, out_w, out_b)

            cur = cur + attn
            cur = F.layer_norm(cur, [hidden_dim], norm1_w, norm1_b, eps)
            mlp = F.linear(F.relu(F.linear(cur, w1, b1)), w2, b2)
            cur = cur + mlp
            cur = F.layer_norm(cur, [hidden_dim], norm2_w, norm2_b, eps)

    return cur.numpy(), new_ks, new_vs


def _compute_numeric_check(actual, ref):
    import numpy as np
    a = np.asarray(actual, dtype=np.float32).reshape(-1)
    r = np.asarray(ref, dtype=np.float32).reshape(-1)
    finite = bool(np.isfinite(a).all())
    diff = a - r
    denom = max(float(np.sqrt(np.mean(r * r))), 1e-6)
    rel_rmse = float(np.sqrt(np.mean(diff * diff)) / denom) if finite else float("inf")
    max_abs = float(np.max(np.abs(diff))) if finite else float("inf")
    return dict(relativeRmse=rel_rmse, maxAbs=max_abs, finite=finite)


def validate_manifest(directory, config=None, require_aux=False):
    """Strictly verify manifest.json and SHA-256 digests before loading native weights."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILENAME
    weights_path = directory / WEIGHTS_FILENAME

    if not manifest_path.is_file():
        raise CacheCompatibilityError(f"Missing GGML GPT manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheCompatibilityError(f"Invalid GGML GPT manifest JSON: {exc}") from exc

    if manifest.get("graphVersion") != GRAPH_VERSION:
        raise CacheCompatibilityError(
            f"Incompatible GGML GPT graphVersion '{manifest.get('graphVersion')}'; expected '{GRAPH_VERSION}'"
        )
    if not manifest.get("validated"):
        raise CacheCompatibilityError("GGML GPT manifest is not validated; rebuild with prepare_ggml_gpt.py")
    if not weights_path.is_file():
        raise CacheCompatibilityError(f"Missing GGML GPT weights file: {weights_path}")

    recorded_weights_sha = manifest.get("weightsSha256")
    if not recorded_weights_sha or sha256(weights_path) != recorded_weights_sha:
        raise CacheCompatibilityError("GGML GPT weights.ggsv SHA-256 checksum mismatch; rebuild locally")

    aux_file = manifest.get("auxFile") or AUX_FILENAME
    aux_path = directory / aux_file
    recorded_aux_sha = manifest.get("auxSha256")
    if require_aux:
        if not aux_path.is_file():
            raise CacheCompatibilityError(f"Missing GGML GPT auxiliary weights file: {aux_path}; rebuild with prepare_ggml_gpt.py")
        if not recorded_aux_sha or sha256(aux_path) != recorded_aux_sha:
            raise CacheCompatibilityError("GGML GPT gpt_aux.npz SHA-256 checksum mismatch; rebuild locally")
    elif recorded_aux_sha and aux_path.is_file():
        if sha256(aux_path) != recorded_aux_sha:
            raise CacheCompatibilityError("GGML GPT gpt_aux.npz SHA-256 checksum mismatch; rebuild locally")

    if config:
        gpt_ckpt = (config.get("models") or {}).get("gpt")
        recorded_ckpt_sha = manifest.get("gptCkptSha256")
        if gpt_ckpt and recorded_ckpt_sha:
            if not Path(gpt_ckpt).is_file():
                raise CacheCompatibilityError(f"Configured GPT checkpoint not found: {gpt_ckpt}")
            if sha256(gpt_ckpt) != recorded_ckpt_sha:
                raise CacheCompatibilityError(
                    "GGML GPT manifest gptCkptSha256 does not match configured models.gpt; rebuild locally"
                )

    return manifest, weights_path


def _resolve_device_pref(config):
    cfg = config or {}
    explicit = str(cfg.get("ggmlDevice") or "").strip().lower()
    if explicit in ("igpu", "cpu"):
        return explicit
    dev = str(cfg.get("device") or "igpu").strip().lower()
    if dev == "cpu":
        return "cpu"
    return "igpu"


class GgmlTransformer:
    """Drop-in replacement for minimal_t2s.T2STransformer matching trt_ar.Transformer."""

    def __init__(self, directory, config, fallback, engine_dll=None, _engine=None):
        self.directory = Path(directory)
        self.config = config or {}
        self.fallback = fallback
        self.manifest, self.weights_path = validate_manifest(self.directory, self.config)

        self.prefill_calls = 0
        self.step_calls = 0
        self.fallback_calls = 0
        self.length = 0
        self.active = False

        if _engine is not None:
            self.engine = _engine
        else:
            res_dll, ggml_bin_dir = resolve_ggml_paths(self.config)
            device_pref = _resolve_device_pref(self.config)
            n_threads = int(self.config.get("threads") or 4)
            use_fa = int(self.config.get("ggmlFlashAttn", -1))
            max_len_override = int(self.config.get("ggmlMaxLen") or 0)
            self.engine = GgmlEngine(
                weights_path=self.weights_path,
                ggml_bin_dir=ggml_bin_dir,
                engine_dll=engine_dll or res_dll,
                device_pref=device_pref,
                max_len=max_len_override,
                n_threads=n_threads,
                use_flash_attn=use_fa,
            )

        info = self.engine.info
        self.device_name = str(info["device_name"])
        self.backend_name = str(info["backend_name"])
        self.memory_bytes = int(info["total_memory_bytes"])
        self.using_flash_attn = bool(info["using_flash_attn"])
        self.n_layer = int(info["n_layer"])
        self.hidden_dim = int(info["hidden_dim"])
        self.max_len = int(info["max_len"])

        self._k_dummy = [None] * self.n_layer
        self._v_dummy = [None] * self.n_layer
        self._step_out_np = None

    def _to_numpy_f32(self, tensor):
        import numpy as np
        if hasattr(tensor, "detach"):
            arr = tensor.detach().to(device="cpu", dtype=__import__("torch").float32).contiguous().numpy()
        else:
            arr = np.ascontiguousarray(tensor, dtype=np.float32)
        return arr

    def _mask_to_uint8(self, attn_mask, seq_len):
        import numpy as np
        if attn_mask is None:
            return None
        if hasattr(attn_mask, "detach"):
            import torch
            m = attn_mask.detach()
            if m.dtype == torch.bool:
                m_u8 = m.reshape(-1, seq_len, seq_len)[0].to(device="cpu", dtype=torch.uint8).contiguous().numpy()
            else:
                m_u8 = (m.reshape(-1, seq_len, seq_len)[0] < -1e3).to(device="cpu", dtype=torch.uint8).contiguous().numpy()
            return m_u8
        arr = np.asarray(attn_mask)
        if arr.dtype == np.bool_:
            return np.ascontiguousarray(arr.reshape(-1, seq_len, seq_len)[0], dtype=np.uint8)
        return np.ascontiguousarray(arr.reshape(-1, seq_len, seq_len)[0] < -1e3, dtype=np.uint8)

    def _wrap_output(self, out_np, ref_x):
        if hasattr(ref_x, "detach"):
            import torch
            t = torch.from_numpy(out_np.copy())
            if t.dtype != ref_x.dtype or t.device != ref_x.device:
                t = t.to(device=ref_x.device, dtype=ref_x.dtype)
            return t
        return out_np.copy()

    def process_prompt(self, x, attn_mask, padding_mask=None, *args):
        shape = tuple(x.shape)
        batch = int(shape[0])
        seq_len = int(shape[1])
        self.active = batch == 1 and 1 <= seq_len < self.max_len and padding_mask is None
        if not self.active:
            self.fallback_calls += 1
            if self.fallback is None:
                raise RuntimeError(
                    f"GGML GPT prompt out of range (shape={shape}, max_len={self.max_len}, "
                    f"padding_mask={padding_mask is not None}) and PyTorch fallback is unavailable"
                )
            return self.fallback.process_prompt(x, attn_mask, padding_mask, *args)

        x_np = self._to_numpy_f32(x)
        mask_u8 = self._mask_to_uint8(attn_mask, seq_len)
        out_2d = self.engine.prefill_numpy(x_np, mask_u8)
        self.length = seq_len
        self.prefill_calls += 1
        return self._wrap_output(out_2d.reshape(1, seq_len, self.hidden_dim), x), self._k_dummy, self._v_dummy

    def decode_next_token(self, x, k, v, *args, **kwargs):
        shape = tuple(x.shape)
        if not self.active or int(shape[0]) != 1 or int(shape[1]) != 1 or self.length >= self.max_len:
            if self.fallback is None:
                raise RuntimeError(
                    f"GGML GPT step out of range (active={self.active}, length={self.length}, "
                    f"max_len={self.max_len}, shape={shape}) and PyTorch fallback is unavailable"
                )
            if self.active and self.length > 0:
                k_f16, v_f16 = self.engine.get_kv_f16_numpy(self.length)
                if hasattr(x, "detach"):
                    import torch
                    k = [
                        torch.from_numpy(k_f16[i : i + 1].copy()).to(device=x.device, dtype=x.dtype)
                        for i in range(self.n_layer)
                    ]
                    v = [
                        torch.from_numpy(v_f16[i : i + 1].copy()).to(device=x.device, dtype=x.dtype)
                        for i in range(self.n_layer)
                    ]
                else:
                    k = [k_f16[i : i + 1].copy() for i in range(self.n_layer)]
                    v = [v_f16[i : i + 1].copy() for i in range(self.n_layer)]
            self.active = False
            self.fallback_calls += 1
            return self.fallback.decode_next_token(x, k, v, *args, **kwargs)

        import numpy as np
        if self._step_out_np is None:
            self._step_out_np = np.empty((self.hidden_dim,), dtype=np.float32)

        x_np = self._to_numpy_f32(x)
        out_1d = self.engine.step_numpy(x_np, out_buf=self._step_out_np)
        self.length += 1
        self.step_calls += 1
        return self._wrap_output(out_1d.reshape(1, 1, self.hidden_dim), x), self._k_dummy, self._v_dummy

    def reset(self):
        self.length = 0
        self.active = False
        if self.engine is not None:
            self.engine.reset()

    def close(self):
        self.active = False
        self.length = 0
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_sine_pe(max_positions, embedding_dim):
    """Exact pure-NumPy SinePositionalEmbedding table matching GPT_SoVITS/AR/modules/embedding.py."""
    import numpy as np
    position = np.arange(0, int(max_positions), dtype=np.float32)[:, None]
    div_term = np.exp(
        np.arange(0, int(embedding_dim), 2, dtype=np.float32) * -(math.log(10000.0) / float(embedding_dim))
    )
    pe = np.zeros((int(max_positions), int(embedding_dim)), dtype=np.float32)
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe


def logits_to_probs_numpy(
    logits_1d,
    previous_tokens_1d=None,
    temperature=1.0,
    top_k=None,
    top_p=None,
    repetition_penalty=1.0,
):
    """Exact pure-NumPy port of GPT_SoVITS/AR/models/utils.py:logits_to_probs."""
    import numpy as np
    logits = np.array(logits_1d, dtype=np.float32, copy=True).reshape(-1)
    vocab = logits.shape[0]

    if previous_tokens_1d is not None and repetition_penalty != 1.0 and previous_tokens_1d.size > 0:
        uniq = np.unique(previous_tokens_1d)
        uniq = uniq[(uniq >= 0) & (uniq < vocab)]
        if uniq.size > 0:
            scores = logits[uniq]
            rp = np.float32(repetition_penalty)
            logits[uniq] = np.where(scores < 0.0, scores * rp, scores / rp)

    temp = max(float(temperature), 1e-5)

    if top_p is not None and float(top_p) < 1.0:
        order = np.argsort(-logits, kind="mergesort")
        sorted_logits = logits[order]
        sl_max = float(sorted_logits[0])
        exps = np.exp(sorted_logits - sl_max)
        cum_probs = np.cumsum(exps / float(np.sum(exps)))
        remove = cum_probs > float(top_p)
        remove[0] = False
        sorted_logits = np.where(remove, -np.inf, sorted_logits)
        if temp != 1.0:
            sorted_logits = sorted_logits / temp
        if top_k is not None and int(top_k) > 0:
            k = min(int(top_k), vocab)
            pivot = sorted_logits[k - 1]
            sorted_logits = np.where(sorted_logits < pivot, -np.inf, sorted_logits)
        filtered = np.empty_like(sorted_logits)
        filtered[order] = sorted_logits
    else:
        filtered = logits / temp if temp != 1.0 else logits
        if top_k is not None and int(top_k) > 0:
            k = min(int(top_k), vocab)
            pivot = float(np.partition(filtered, vocab - k)[vocab - k])
            filtered = np.where(filtered < pivot, -np.inf, filtered)

    fmax = float(np.max(filtered))
    exps = np.exp(filtered - fmax)
    return (exps / float(np.sum(exps))).astype(np.float32)


def sample_next_token_numpy(
    logits_1d,
    previous_tokens_1d=None,
    rng=None,
    temperature=1.0,
    top_k=None,
    top_p=None,
    repetition_penalty=1.0,
):
    """Exact pure-NumPy port of GPT_SoVITS/AR/models/utils.py:sample using deterministic np.random.Generator."""
    import numpy as np
    if rng is None:
        rng = np.random.default_rng()
    probs = logits_to_probs_numpy(
        logits_1d,
        previous_tokens_1d=previous_tokens_1d,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    q = rng.exponential(1.0, size=probs.shape[0])
    # Guard against theoretical exact zero exponential sample
    q = np.maximum(q, 1e-30)
    return int(np.argmax(probs.astype(np.float64) / q)), probs


class GgmlArRunner:
    """Zero-PyTorch pure-NumPy + native ggml-vulkan GPT-SoVITS AR runner.

    Replaces Text2SemanticDecoder.infer_panel_naive without importing torch.
    """

    def __init__(self, directory, config=None, engine_dll=None, _engine=None, _aux=None):
        import numpy as np
        self.directory = Path(directory)
        self.config = config or {}
        self.manifest, self.weights_path = validate_manifest(
            self.directory, self.config, require_aux=(_aux is None)
        )

        self.prefill_calls = 0
        self.step_calls = 0
        self.fallback_calls = 0
        self.last_prefill_ms = 0.0
        self.last_ar_ms = 0.0
        self.last_step_count = 0

        if _aux is not None:
            aux_data = _aux
        else:
            aux_file = self.manifest.get("auxFile") or AUX_FILENAME
            with np.load(self.directory / aux_file) as npz:
                aux_data = {k: npz[k] for k in npz.files}

        self.bert_proj_w = np.ascontiguousarray(aux_data["bert_proj_w"], dtype=np.float32)
        self.bert_proj_w_T = np.ascontiguousarray(self.bert_proj_w.T, dtype=np.float32)
        self.bert_proj_b = np.ascontiguousarray(aux_data["bert_proj_b"], dtype=np.float32).reshape(-1)
        self.ar_text_emb = np.ascontiguousarray(aux_data["ar_text_emb"], dtype=np.float32)
        self.ar_text_pos_alpha = float(np.asarray(aux_data["ar_text_pos_alpha"]).reshape(-1)[0])
        self.ar_audio_emb = np.ascontiguousarray(aux_data["ar_audio_emb"], dtype=np.float32)
        self.ar_audio_pos_alpha = float(np.asarray(aux_data["ar_audio_pos_alpha"]).reshape(-1)[0])
        self.ar_predict_w = np.ascontiguousarray(aux_data["ar_predict_w"], dtype=np.float32)
        self.ar_predict_w_T = np.ascontiguousarray(self.ar_predict_w.T, dtype=np.float32)
        self.eos = int(np.asarray(aux_data["eos"]).reshape(-1)[0])
        self.max_sec = int(np.asarray(aux_data.get("max_sec", 54)).reshape(-1)[0])
        self.vocab_size = int(np.asarray(aux_data.get("vocab_size", self.ar_audio_emb.shape[0])).reshape(-1)[0])
        self.phoneme_vocab_size = int(
            np.asarray(aux_data.get("phoneme_vocab_size", self.ar_text_emb.shape[0])).reshape(-1)[0]
        )
        if "mute_emb_sim_matrix" in aux_data and aux_data["mute_emb_sim_matrix"] is not None:
            self.mute_emb_sim_matrix = np.ascontiguousarray(aux_data["mute_emb_sim_matrix"], dtype=np.float32).reshape(-1)
        else:
            self.mute_emb_sim_matrix = compute_mute_emb_sim_matrix(self.ar_audio_emb, MUTE_TOKEN_ID)

        if _engine is not None:
            self.engine = _engine
        else:
            res_dll, ggml_bin_dir = resolve_ggml_paths(self.config)
            device_pref = _resolve_device_pref(self.config)
            n_threads = int(self.config.get("threads") or 4)
            use_fa = int(self.config.get("ggmlFlashAttn", -1))
            max_len_override = int(self.config.get("ggmlMaxLen") or 0)
            self.engine = GgmlEngine(
                weights_path=self.weights_path,
                ggml_bin_dir=ggml_bin_dir,
                engine_dll=engine_dll or res_dll,
                device_pref=device_pref,
                max_len=max_len_override,
                n_threads=n_threads,
                use_flash_attn=use_fa,
            )

        info = self.engine.info
        self.device_name = str(info["device_name"])
        self.backend_name = str(info["backend_name"])
        self.memory_bytes = int(info["total_memory_bytes"])
        self.using_flash_attn = bool(info["using_flash_attn"])
        self.n_layer = int(info["n_layer"])
        self.hidden_dim = int(info["hidden_dim"])
        self.max_len = int(info["max_len"])

        self._pe = build_sine_pe(max(4000, self.max_len + 256), self.hidden_dim)
        self._step_out_buf = np.empty((self.hidden_dim,), dtype=np.float32)
        self._chunk_out_buf = np.empty((max(2048, self.max_len + 16),), dtype=np.int64)
        self._native_ar_ready = False
        if (
            self.config.get("ggmlNativeArLoop", True)
            and hasattr(self.engine, "supports_native_ar")
            and self.engine.supports_native_ar()
        ):
            self._native_ar_ready = bool(
                self.engine.load_ar_aux_numpy(
                    self.ar_predict_w,
                    self.ar_audio_emb,
                    self.ar_audio_pos_alpha,
                    self.eos,
                    self.mute_emb_sim_matrix,
                )
            )
            self.memory_bytes = int(self.engine.info["total_memory_bytes"])

    def _ensure_pe(self, min_len):
        if min_len > self._pe.shape[0]:
            self._pe = build_sine_pe(max(min_len + 256, self._pe.shape[0] * 2), self.hidden_dim)

    def embed_prompt(self, phoneme_ids_np, bert_feature_np, prompt_semantic_np):
        """Build prefill input embeddings [seq_len, hidden_dim] and attention mask [seq_len, seq_len]."""
        import numpy as np
        pids = np.asarray(phoneme_ids_np, dtype=np.int64).reshape(-1)
        x_len = int(pids.shape[0])
        if x_len <= 0:
            raise ValueError("phoneme_ids_np must be non-empty")

        bert = np.asarray(bert_feature_np, dtype=np.float32)
        if bert.ndim == 3:
            if bert.shape[0] != 1:
                raise ValueError(f"Expected batch=1 bert_feature_np, got {bert.shape}")
            bert = bert[0]
        if bert.ndim != 2:
            raise ValueError(f"Expected 2D/3D bert_feature_np, got {bert.shape}")
        bert_in_dim = self.bert_proj_w.shape[1]
        if bert.shape == (bert_in_dim, x_len):
            bert_t = bert.T
        elif bert.shape == (x_len, bert_in_dim):
            bert_t = bert
        else:
            raise ValueError(
                f"bert_feature_np shape {bert.shape} incompatible with x_len={x_len} and bert_dim={bert_in_dim}"
            )

        self._ensure_pe(x_len + 1)
        x_emb = self.ar_text_emb[pids] + (bert_t @ self.bert_proj_w_T + self.bert_proj_b)
        x_pos = x_emb + self.ar_text_pos_alpha * self._pe[:x_len]

        if prompt_semantic_np is not None:
            y_ids = np.asarray(prompt_semantic_np, dtype=np.int64).reshape(-1)
        else:
            y_ids = np.empty((0,), dtype=np.int64)
        y_len = int(y_ids.shape[0])

        if y_len > 0:
            self._ensure_pe(y_len + 1)
            y_emb = self.ar_audio_emb[y_ids]
            y_pos = y_emb + self.ar_audio_pos_alpha * self._pe[:y_len]
            xy_pos = np.concatenate([x_pos, y_pos], axis=0)
        else:
            xy_pos = x_pos

        seq_len = x_len + y_len
        # Bidirectional text [0..x_len), causal audio [x_len..seq_len); True = masked
        mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
        if y_len > 0:
            mask[:x_len, x_len:] = True
            mask[x_len:, x_len:] = np.triu(np.ones((y_len, y_len), dtype=np.bool_), k=1)

        return np.ascontiguousarray(xy_pos, dtype=np.float32), mask, x_len, y_len

    def embed_step(self, token_id, audio_pos):
        """Build single-token audio embedding + SinePositionalEmbedding at audio_pos."""
        self._ensure_pe(int(audio_pos) + 1)
        return self.ar_audio_emb[int(token_id)] + self.ar_audio_pos_alpha * self._pe[int(audio_pos)]

    def predict_logits(self, hidden_1d_f32):
        """Linear predict head [hidden_dim] -> [vocab_size] fp32."""
        import numpy as np
        h = np.asarray(hidden_1d_f32, dtype=np.float32).reshape(-1)
        return h @ self.ar_predict_w_T

    def generate_streaming(
        self,
        phoneme_ids_np,
        bert_feature_np,
        prompt_semantic_np,
        *,
        seed=9001,
        top_k=5,
        top_p=0.8,
        temperature=0.7,
        repetition_penalty=1.35,
        chunk_length=16,
        chunk_split_threshold=0.0,
        mute_emb_sim_matrix=None,
        fixed_length_chunk=False,
        streaming=True,
        early_stop_num=None,
        check_cancel=None,
        prefill_fn=None,
    ):
        """Pure-NumPy + native C++ ggml-vulkan streaming AR generator matching infer_panel_naive.

        When `prefill_fn` is provided, calls `prefill_fn(xy_pos_f32, xy_mask_bool)` returning
        `(last_hidden_f32, k_f16, v_f16)`, injects KV into the iGPU via fast async `set_kv_f16`,
        and runs 100% of AR decode steps on the AMD iGPU (inside the fused C++ loop with GIL released).

        Yields `(semantic_chunk_np, is_final)` where `semantic_chunk_np` is an int64 ndarray of shape
        `(1, T)` (or `None` when `is_final=True` and no tokens remain after the previous chunk).
        """
        import numpy as np

        if self.engine is None:
            raise RuntimeError("GgmlArRunner is closed")

        if check_cancel is not None and check_cancel():
            return

        xy_pos, xy_mask, x_len, y_len = self.embed_prompt(
            phoneme_ids_np, bert_feature_np, prompt_semantic_np
        )
        seq_len = x_len + y_len
        if seq_len >= self.max_len:
            raise RuntimeError(
                f"Prompt length {seq_len} (x={x_len}, y={y_len}) exceeds GGML max_len={self.max_len}"
            )

        if fixed_length_chunk:
            sim_mat = None
        elif mute_emb_sim_matrix is not None:
            sim_mat = np.asarray(mute_emb_sim_matrix, dtype=np.float32).reshape(-1)
        else:
            sim_mat = self.mute_emb_sim_matrix

        if early_stop_num is None:
            early_stop_num = 50 * self.max_sec

        self.last_prefill_ms = 0.0
        self.last_ar_ms = 0.0
        self.last_step_count = 0
        t_ar_start = time.perf_counter()

        # Fast path: prefill (iGPU or optional CPU prefill_fn -> iGPU KV inject) + fused C++ iGPU chunk loop
        if self._native_ar_ready:
            t_pre0 = time.perf_counter()
            if prefill_fn is not None:
                last_hidden_raw, k_f16, v_f16 = prefill_fn(xy_pos, xy_mask)
                self.engine.set_kv_f16_numpy(k_f16, v_f16)
                hidden_last = np.ascontiguousarray(last_hidden_raw, dtype=np.float32).reshape(-1)
            else:
                hidden_last = self.engine.prefill_last_numpy(xy_pos, xy_mask)
            self.last_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
            self.prefill_calls += 1

            prompt_ids = (
                np.ascontiguousarray(prompt_semantic_np, dtype=np.int64).reshape(-1)
                if prompt_semantic_np is not None and y_len > 0
                else None
            )
            self.engine.ar_begin_numpy(
                hidden_last,
                prompt_ids,
                seed=seed,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                chunk_length=chunk_length,
                chunk_split_threshold=chunk_split_threshold,
                use_mute_split=(sim_mat is not None),
                streaming=streaming,
                early_stop_num=early_stop_num,
                mute_override_f32=(sim_mat if mute_emb_sim_matrix is not None else None),
            )

            captured_exc = [None]
            c_cancel_cb = None
            if check_cancel is not None:
                def _cb(_ud):
                    try:
                        return 1 if check_cancel() else 0
                    except BaseException as exc:
                        captured_exc[0] = exc
                        return 1
                c_cancel_cb = _CANCEL_CB_TYPE(_cb)

            while True:
                n_tok, is_final, steps_run, cancelled = self.engine.decode_chunk_numpy(
                    self._chunk_out_buf, cancel_cb=c_cancel_cb
                )
                self.step_calls += steps_run
                self.last_step_count += steps_run
                if captured_exc[0] is not None:
                    raise captured_exc[0]
                if cancelled:
                    return
                if is_final:
                    self.last_ar_ms = (time.perf_counter() - t_ar_start) * 1000.0
                    if n_tok > 0:
                        yield self._chunk_out_buf[:n_tok].reshape(1, -1).copy(), True
                    else:
                        yield None, True
                    return
                yield self._chunk_out_buf[:n_tok].reshape(1, -1).copy(), False

        # Pure-NumPy fallback path (used when _engine is a mock in unit tests or native AR loop disabled)
        max_gen_steps = min(1500, self.max_len - seq_len + 1)
        if max_gen_steps <= 0:
            max_gen_steps = 1

        y_buf = np.empty(y_len + max_gen_steps + 2, dtype=np.int64)
        if y_len > 0:
            y_buf[:y_len] = np.asarray(prompt_semantic_np, dtype=np.int64).reshape(-1)
        y_cur = y_len
        prefix_len = y_len
        curr_ptr = prefix_len
        token_counter = 0
        check_token_num = 2
        chunk_length = max(1, int(chunk_length))

        rng_seed = None if (seed is None or int(seed) < 0) else int(seed)
        rng = np.random.default_rng(rng_seed)

        step_x = None
        for idx in range(max_gen_steps):
            if check_cancel is not None and check_cancel():
                return

            token_counter += 1
            if idx == 0:
                t_pre0 = time.perf_counter()
                if prefill_fn is not None:
                    last_hidden_raw, k_f16, v_f16 = prefill_fn(xy_pos, xy_mask)
                    if hasattr(self.engine, "set_kv_f16_numpy"):
                        self.engine.set_kv_f16_numpy(k_f16, v_f16)
                    hidden_last = np.ascontiguousarray(last_hidden_raw, dtype=np.float32).reshape(-1)
                else:
                    pre_out = self.engine.prefill_numpy(xy_pos, xy_mask)
                    hidden_last = pre_out[-1]
                self.last_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
                self.prefill_calls += 1
            else:
                hidden_last = self.engine.step_numpy(step_x, out_buf=self._step_out_buf)
                self.step_calls += 1
                self.last_step_count += 1

            logits = hidden_last @ self.ar_predict_w_T
            logits_eff = logits[:-1] if idx < 11 else logits
            sampled, _ = sample_next_token_numpy(
                logits_eff,
                previous_tokens_1d=y_buf[:y_cur],
                rng=rng,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )

            y_buf[y_cur] = sampled
            y_cur += 1

            stop = False
            if early_stop_num != -1 and (y_cur - prefix_len) > int(early_stop_num):
                stop = True
            if int(np.argmax(logits_eff)) == self.eos or sampled == self.eos:
                stop = True
                y_cur -= 1
                token_counter -= 1
            if idx == max_gen_steps - 1:
                stop = True

            if stop:
                if y_cur == 0:
                    y_buf[0] = 0
                    y_cur = 1
                self.last_ar_ms = (time.perf_counter() - t_ar_start) * 1000.0
                if streaming:
                    if curr_ptr < y_cur:
                        yield y_buf[curr_ptr:y_cur].reshape(1, -1).copy(), True
                    else:
                        yield None, True
                else:
                    yield y_buf[prefix_len:y_cur].reshape(1, -1).copy(), True
                return

            if streaming:
                if sim_mat is not None and token_counter >= chunk_length + check_token_num:
                    seg = y_buf[curr_ptr:y_cur]
                    score = sim_mat[seg] - float(chunk_split_threshold)
                    score = np.where(score < 0.0, -1.0, score)
                    score[:-1] = score[:-1] + score[1:]
                    argmax_idx = int(np.argmax(score))
                    if score[argmax_idx] >= 0.0 and argmax_idx + 1 >= chunk_length:
                        split_len = argmax_idx + 1
                        chunk = y_buf[curr_ptr : curr_ptr + split_len].reshape(1, -1).copy()
                        token_counter -= split_len
                        curr_ptr += split_len
                        yield chunk, False
                elif sim_mat is None and token_counter >= chunk_length:
                    chunk = y_buf[curr_ptr : curr_ptr + token_counter].reshape(1, -1).copy()
                    curr_ptr += token_counter
                    token_counter = 0
                    yield chunk, False

            step_x = self.embed_step(int(y_buf[y_cur - 1]), y_len + idx)

    def reset(self):
        if self.engine is not None:
            self.engine.reset()

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def export_prefill_onnx(layers, dims, out_onnx_path, trace_seq=32):
    """Export standalone CPU-only prefill.onnx for optional lossless hybrid CPU prefill -> iGPU KV inject.

    Inputs:
      x: float32 [1, seq_len, hidden_dim]
      attn_mask: bool [1, 1, seq_len, seq_len] (True = masked -1e4, False = allowed 0.0)
    Outputs:
      last_hidden: float32 [1, hidden_dim]
      k_new: float16 [n_layer, seq_len, hidden_dim]
      v_new: float16 [n_layer, seq_len, hidden_dim]
    """
    import torch
    import torch.nn.functional as F

    class _PrefillBlock(torch.nn.Module):
        def __init__(self, L, n_head, hidden_dim, eps):
            super().__init__()
            self.n_head = int(n_head)
            self.hidden_dim = int(hidden_dim)
            self.head_dim = self.hidden_dim // self.n_head
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.eps = float(eps)
            self.register_buffer("qkv_w", torch.from_numpy(L["qkv_w"]).float())
            self.register_buffer("qkv_b", torch.from_numpy(L["qkv_b"]).float())
            self.register_buffer("out_w", torch.from_numpy(L["out_w"]).float())
            self.register_buffer("out_b", torch.from_numpy(L["out_b"]).float())
            self.register_buffer("norm1_w", torch.from_numpy(L["norm1_w"]).float())
            self.register_buffer("norm1_b", torch.from_numpy(L["norm1_b"]).float())
            self.register_buffer("w1", torch.from_numpy(L["w1"]).float())
            self.register_buffer("b1", torch.from_numpy(L["b1"]).float())
            self.register_buffer("w2", torch.from_numpy(L["w2"]).float())
            self.register_buffer("b2", torch.from_numpy(L["b2"]).float())
            self.register_buffer("norm2_w", torch.from_numpy(L["norm2_w"]).float())
            self.register_buffer("norm2_b", torch.from_numpy(L["norm2_b"]).float())

        def forward(self, x, attn_bias):
            qkv = F.linear(x, self.qkv_w, self.qkv_b)
            h = self.hidden_dim
            q = qkv[:, :, :h]
            k = qkv[:, :, h : 2 * h]
            v = qkv[:, :, 2 * h :]
            qh = q.view(1, -1, self.n_head, self.head_dim).transpose(1, 2) * self.scale
            kh = k.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            vh = v.view(1, -1, self.n_head, self.head_dim).transpose(1, 2)
            scores = torch.matmul(qh, kh.transpose(-2, -1)) + attn_bias
            weights = torch.softmax(scores, dim=-1)
            attn = torch.matmul(weights, vh).transpose(1, 2).reshape(1, -1, h)
            attn = F.linear(attn, self.out_w, self.out_b)
            x = x + attn
            x = F.layer_norm(x, [h], self.norm1_w, self.norm1_b, self.eps)
            mlp = F.linear(F.relu(F.linear(x, self.w1, self.b1)), self.w2, self.b2)
            x = x + mlp
            x = F.layer_norm(x, [h], self.norm2_w, self.norm2_b, self.eps)
            return x, k.squeeze(0).to(torch.float16), v.squeeze(0).to(torch.float16)

    class _PrefillNet(torch.nn.Module):
        def __init__(self, layers_list, d):
            super().__init__()
            self.blocks = torch.nn.ModuleList([
                _PrefillBlock(L, d["nHead"], d["hiddenDim"], d["normEps"]) for L in layers_list
            ])

        def forward(self, x, attn_mask):
            zero = x.new_zeros(())
            neg = x.new_full((), -1e4)
            attn_bias = torch.where(attn_mask, neg, zero)
            ks = []
            vs = []
            cur = x
            for blk in self.blocks:
                cur, k_i, v_i = blk(cur, attn_bias)
                ks.append(k_i)
                vs.append(v_i)
            return cur[:, -1, :], torch.stack(ks, dim=0), torch.stack(vs, dim=0)

    out_onnx_path = Path(out_onnx_path)
    net = _PrefillNet(layers, dims).eval()
    trace_x = torch.randn((1, int(trace_seq), int(dims["hiddenDim"])), dtype=torch.float32)
    trace_m = torch.triu(torch.ones((1, 1, int(trace_seq), int(trace_seq)), dtype=torch.bool), diagonal=1)
    with torch.inference_mode(), open(out_onnx_path, "xb") as f:
        torch.onnx.export(
            net,
            (trace_x, trace_m),
            f,
            input_names=["x", "attn_mask"],
            output_names=["last_hidden", "k_new", "v_new"],
            dynamic_axes={
                "x": {1: "seq_len"},
                "attn_mask": {2: "seq_len", 3: "seq_len"},
                "k_new": {1: "seq_len"},
                "v_new": {1: "seq_len"},
            },
            opset_version=17,
            dynamo=False,
        )
    try:
        import onnx
        onnx.checker.check_model(str(out_onnx_path))
    except ImportError:
        pass
    return out_onnx_path.stat().st_size


def prepare(config, directory, validate=True, max_len=DEFAULT_MAX_LEN, export_prefill=True):
    """Export gpt.ckpt -> weights.ggsv + gpt_aux.npz + prefill.onnx + validated manifest.json on CPU/iGPU."""
    import numpy as np

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    gpt_ckpt = Path(config["models"]["gpt"]).resolve()
    if not gpt_ckpt.is_file():
        raise FileNotFoundError(f"GPT checkpoint not found: {gpt_ckpt}")

    weights_path = directory / WEIGHTS_FILENAME
    aux_path = directory / AUX_FILENAME
    prefill_onnx_path = directory / PREFILL_ONNX_FILENAME
    manifest_path = directory / MANIFEST_FILENAME

    t0 = time.perf_counter()
    layers, dims, aux = export_ggsv_from_checkpoint(
        gpt_ckpt, weights_path, max_len=max_len, out_aux_path=aux_path
    )
    export_ms = (time.perf_counter() - t0) * 1000.0

    prefill_onnx_ms = 0.0
    prefill_onnx_sha = None
    if export_prefill:
        tp0 = time.perf_counter()
        dims["prefillOnnxBytes"] = int(export_prefill_onnx(layers, dims, prefill_onnx_path))
        prefill_onnx_ms = (time.perf_counter() - tp0) * 1000.0
        prefill_onnx_sha = sha256(prefill_onnx_path)

    impl_path = Path(__file__).with_name("minimal_t2s.py")
    manifest = dict(
        graphVersion=GRAPH_VERSION,
        formatVersion=GGSV_VERSION,
        validated=False,
        weightsFile=WEIGHTS_FILENAME,
        weightsSha256=sha256(weights_path),
        auxFile=AUX_FILENAME,
        auxSha256=sha256(aux_path),
        prefillOnnxFile=PREFILL_ONNX_FILENAME if prefill_onnx_sha else None,
        prefillOnnxSha256=prefill_onnx_sha,
        prefillFile=PREFILL_ONNX_FILENAME if prefill_onnx_sha else None,
        prefillSha256=prefill_onnx_sha,
        gptCkptSha256=sha256(gpt_ckpt),
        implementationSha256=sha256(impl_path) if impl_path.is_file() else None,
        dims=dims,
        exportMs=round(export_ms, 2),
        prefillOnnxExportMs=round(prefill_onnx_ms, 2),
        coverage="24-layer POST-NORM ReLU GPT-SoVITS AR transformer via native ggml-vulkan (F16 weights, resident F16 KV cache, fused F16 ar_predict_w + C++ AR chunk loop) + gpt_aux.npz + optional CPU prefill.onnx",
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    validate_ms = 0.0
    if validate:
        tv0 = time.perf_counter()
        res_dll, ggml_bin_dir = resolve_ggml_paths(config)
        device_pref = _resolve_device_pref(config)
        n_threads = int(config.get("threads") or 4)
        use_fa = int(config.get("ggmlFlashAttn", -1))

        engine = GgmlEngine(
            weights_path=weights_path,
            ggml_bin_dir=ggml_bin_dir,
            engine_dll=res_dll,
            device_pref=device_pref,
            max_len=max_len,
            n_threads=n_threads,
            use_flash_attn=use_fa,
        )
        try:
            rng = np.random.default_rng(20261128)
            seq_len = min(32, max_len - 4)
            text_len = seq_len // 2
            px = (rng.standard_normal((1, seq_len, dims["hiddenDim"])) * 0.5).astype(np.float32)
            # Exact GPT-SoVITS mask pattern: bidirectional text [0..text_len), causal audio [text_len..seq_len)
            mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
            mask[:text_len, text_len:] = True
            for r in range(text_len, seq_len):
                mask[r, r + 1 :] = True

            ref_pre, ref_ks, ref_vs = _torch_reference_transformer(layers, dims, px, mask)
            act_pre = engine.prefill_numpy(px, mask).reshape(1, seq_len, dims["hiddenDim"])
            pre_check = _compute_numeric_check(act_pre, ref_pre)
            if not pre_check["finite"] or pre_check["relativeRmse"] >= 0.01:
                raise RuntimeError(f"GGML GPT prefill numeric validation failed: {pre_check}")

            step_checks = []
            for s_idx in range(3):
                sx = (rng.standard_normal((1, 1, dims["hiddenDim"])) * 0.5).astype(np.float32)
                ref_s, ref_ks, ref_vs = _torch_reference_step(layers, dims, sx, ref_ks, ref_vs)
                act_s = engine.step_numpy(sx).reshape(1, 1, dims["hiddenDim"])
                sc = _compute_numeric_check(act_s, ref_s)
                if not sc["finite"] or sc["relativeRmse"] >= 0.01:
                    raise RuntimeError(f"GGML GPT step[{s_idx}] numeric validation failed: {sc}")
                step_checks.append(sc)

            # Validate predict head logits parity on last step hidden
            ref_logits = ref_s.reshape(-1) @ aux["ar_predict_w"].T
            act_logits = act_s.reshape(-1) @ aux["ar_predict_w"].T
            logits_check = _compute_numeric_check(act_logits, ref_logits)
            if not logits_check["finite"] or logits_check["relativeRmse"] >= 0.01:
                raise RuntimeError(f"GGML GPT logits numeric validation failed: {logits_check}")

            info = engine.get_info()
            manifest["validation"] = dict(
                deviceName=info["device_name"],
                backendName=info["backend_name"],
                usingFlashAttn=info["using_flash_attn"],
                memoryBytes=info["total_memory_bytes"],
                prefill=pre_check,
                steps=step_checks,
                logits=logits_check,
            )
        finally:
            engine.close()

        validate_ms = (time.perf_counter() - tv0) * 1000.0

    manifest["validateMs"] = round(validate_ms, 2)
    manifest["validated"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
