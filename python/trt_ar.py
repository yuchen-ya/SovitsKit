"""MIT integration of Apache-2.0 GPT-SoVITS_minimal_inference transformer.

Upstream 6916eb2e9c227aeb28468ce6fa86ad5b17ead532, see minimal_t2s.py.
Unified dual-profile FP16 transformer engine (Profile 0 static step, Profile 1 dynamic prefill);
embeddings, exact upstream sampling and streaming stay Torch.
"""
import json
from pathlib import Path
import time
import torch
from trt_contract import engine_contract, validate_identity, CacheCompatibilityError, guarded_initialization
from trt_speaker import logger, sha256

MAX_LEN = 512
GRAPH_VERSION = 'unified-dual-profile-transformer-v3'
STEP_PROFILE_INDEX = 0
PREFILL_PROFILE_INDEX = 1

UNIFIED_INPUT_NAMES = ['x', 'k_cache', 'v_cache', 'attn_mask']
UNIFIED_OUTPUT_NAMES = ['hidden', 'k_new', 'v_new']
UNIFIED_DYNAMIC_AXES = {
    'x': {1: 'q_len'},
    'k_cache': {2: 'kv_len'},
    'v_cache': {2: 'kv_len'},
    'attn_mask': {2: 'q_len', 3: 'total_len'},
    'hidden': {1: 'q_len'},
    'k_new': {2: 'q_len'},
    'v_new': {2: 'q_len'},
}


def _engine_memory_size(trt_engine):
    for attr in ('device_memory_size_v2', 'device_memory_size'):
        if hasattr(trt_engine, attr):
            val = getattr(trt_engine, attr)
            return int(val() if callable(val) else val)
    return 0


def _bind_device_memory(ctx, ptr, size):
    if hasattr(ctx, 'set_device_memory_v2'):
        ctx.set_device_memory_v2(ptr, size)
    elif hasattr(ctx, 'set_device_memory'):
        ctx.set_device_memory(ptr, size)
    else:
        ctx.device_memory = ptr


def _current_cuda_stream_handle():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.cuda.current_stream().cuda_stream
    return 0


def _select_optimization_profile(ctx, profile_index):
    if ctx is None or profile_index is None:
        return
    profile_index = int(profile_index)
    active = getattr(ctx, 'active_optimization_profile', None)
    if active is not None and int(active) == profile_index:
        return
    if hasattr(ctx, 'set_optimization_profile_async'):
        if not ctx.set_optimization_profile_async(profile_index, _current_cuda_stream_handle()):
            raise RuntimeError(f'Cannot select TensorRT optimization profile {profile_index}')


def _move_tensor_attr(obj, attr, device):
    val = getattr(obj, attr, None)
    if not torch.is_tensor(val) or val.device == device:
        return
    if isinstance(val, torch.nn.Parameter):
        val.data = val.data.to(device)
    else:
        setattr(obj, attr, val.to(device))


def identity(config, graph_version=GRAPH_VERSION):
    import tensorrt as trt
    return dict(
        engineContract=engine_contract('gpt', prepare),
        weights=sha256(config['models']['gpt']),
        implementation=sha256(Path(__file__).with_name('minimal_t2s.py')),
        graphVersion=graph_version,
        tensorrt=trt.__version__,
        gpuUuid=str(torch.cuda.get_device_properties(0).uuid),
        capability=list(torch.cuda.get_device_capability()),
        maxLength=MAX_LEN,
    )


class UnifiedTransformerModule(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, k_cache, v_cache, attn_mask):
        return self.model.t2s_transformer.forward_unified(x, k_cache, v_cache, attn_mask)


def export_unified_transformer_onnx(model, onnx_path, device='cuda', dtype=torch.float16, trace_q=18, trace_kv=10):
    import onnx
    hidden_dim = int(model.model_dim)
    num_layers = int(model.num_layers)
    wrapped = UnifiedTransformerModule(model)
    trace_args = (
        torch.randn((1, trace_q, hidden_dim), device=device, dtype=dtype),
        torch.randn((num_layers, 1, trace_kv, hidden_dim), device=device, dtype=dtype),
        torch.randn((num_layers, 1, trace_kv, hidden_dim), device=device, dtype=dtype),
        torch.zeros((1, 1, trace_q, trace_kv + trace_q), device=device, dtype=torch.bool),
    )
    onnx_path = Path(onnx_path)
    with open(onnx_path, 'xb') as f:
        torch.onnx.export(
            wrapped,
            trace_args,
            f,
            input_names=UNIFIED_INPUT_NAMES,
            output_names=UNIFIED_OUTPUT_NAMES,
            dynamic_axes=UNIFIED_DYNAMIC_AXES,
            opset_version=17,
            dynamo=False,
        )
    onnx.checker.check_model(str(onnx_path))
    return wrapped


class Engine:
    def __init__(self, path, allocate_device_memory=True, profile_index=0):
        import tensorrt as trt
        self.log = logger()
        self.runtime = trt.Runtime(self.log)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError('Invalid GPT engine')
        self.profile_index = int(profile_index)
        self._shared_device_memory = None
        if allocate_device_memory:
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError('Cannot create GPT TensorRT execution context')
            _select_optimization_profile(self.context, self.profile_index)
        else:
            self.context = None
        self.outputs = {}
        self.calls = 0

    def fork(self, profile_index=None, allocate_device_memory=True):
        result = object.__new__(Engine)
        result.log = self.log
        result.runtime = self.runtime
        result.engine = self.engine
        result.profile_index = int(getattr(self, 'profile_index', 0) if profile_index is None else profile_index)
        result._shared_device_memory = self._shared_device_memory
        if not allocate_device_memory:
            result.context = None
        elif self._shared_device_memory is not None:
            result.context = self.engine.create_execution_context_without_device_memory()
            if result.context is None:
                raise RuntimeError('Cannot create independent GPT graph context')
            size = _engine_memory_size(self.engine)
            if size > 0:
                buf_bytes = self._shared_device_memory.numel() * self._shared_device_memory.element_size()
                _bind_device_memory(result.context, self._shared_device_memory.data_ptr(), buf_bytes)
            _select_optimization_profile(result.context, result.profile_index)
        else:
            result.context = self.engine.create_execution_context()
            if result.context is None:
                raise RuntimeError('Cannot create independent GPT graph context')
            _select_optimization_profile(result.context, result.profile_index)
        result.outputs = {}
        result.calls = 0
        return result

    @classmethod
    def share_device_memory(cls, engines, device='cuda'):
        unique = []
        seen = set()
        for eng in engines:
            if eng is None or id(eng) in seen:
                continue
            seen.add(id(eng))
            unique.append(eng)
        if not unique:
            return None
        sizes = [_engine_memory_size(eng.engine) for eng in unique]
        max_size = max(sizes, default=0)
        # Release private context memory before allocating the shared scratch buffer.
        for eng in unique:
            eng.context = None
            eng._shared_device_memory = None
        shared_buf = torch.empty((max_size,), dtype=torch.uint8, device=device) if max_size > 0 else None
        ptr = shared_buf.data_ptr() if shared_buf is not None else 0
        for eng, size in zip(unique, sizes):
            ctx = eng.engine.create_execution_context_without_device_memory()
            if ctx is None:
                raise RuntimeError('Cannot create TensorRT execution context without device memory')
            if size > 0 and ptr:
                _bind_device_memory(ctx, ptr, max_size)
            _select_optimization_profile(ctx, getattr(eng, 'profile_index', 0))
            eng.context = ctx
            eng._shared_device_memory = shared_buf
        return shared_buf

    def tensor_names(self):
        import tensorrt as trt
        inputs, outputs = set(), set()
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                inputs.add(name)
            else:
                outputs.add(name)
        return inputs, outputs

    def __call__(self, inputs, outputs=None):
        import tensorrt as trt
        _select_optimization_profile(self.context, getattr(self, 'profile_index', 0))
        held = []
        for name, value in inputs.items():
            value = value.contiguous()
            held.append(value)
            if not self.context.set_input_shape(name, tuple(value.shape)):
                raise RuntimeError('GPT input shape rejected: ' + name)
            self.context.set_tensor_address(name, value.data_ptr())
        result = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                continue
            shape = tuple(self.context.get_tensor_shape(name))
            if any(n < 0 for n in shape):
                raise RuntimeError('Unresolved GPT output: ' + name)
            dtype = {
                trt.float16: torch.float16,
                trt.float32: torch.float32,
                trt.int32: torch.int32,
                trt.int64: torch.int64,
                trt.bool: torch.bool,
            }[self.engine.get_tensor_dtype(name)]
            if outputs and name in outputs:
                value = outputs[name]
                if value.dtype != dtype or tuple(value.shape) != shape:
                    raise RuntimeError('GPT output buffer type/shape mismatch: ' + name)
            else:
                if name not in self.outputs or tuple(self.outputs[name].shape) != shape or self.outputs[name].dtype != dtype:
                    self.outputs[name] = torch.empty(shape, device='cuda', dtype=dtype)
                value = self.outputs[name]
            result[name] = value
            self.context.set_tensor_address(name, value.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('GPT TRT execution failed')
        self.calls += 1
        return result


@guarded_initialization
class Transformer:
    def __init__(self, directory, config, fallback):
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        recorded_version = manifest.get('identity', {}).get('graphVersion')
        if recorded_version != GRAPH_VERSION:
            raise CacheCompatibilityError(
                f"Incompatible GPT TensorRT engine ('{recorded_version}'); "
                f"expected unified dual-profile engine ('{GRAPH_VERSION}'); "
                "rebuild locally with prepare_trt_ar.py; ordinary CUDA fallback is permitted"
            )
        plans = manifest.get('plans', {})
        validate_identity(directory / 'manifest.json', manifest, identity(config, graph_version=GRAPH_VERSION))
        if 'transformer.plan' not in plans:
            raise CacheCompatibilityError('Missing required GPT TensorRT plan in manifest: transformer.plan')
        for name, digest in plans.items():
            if sha256(directory / name) != digest:
                raise CacheCompatibilityError('TensorRT plan checksum mismatch; rebuild locally')
        self.unified = True
        # Deserialize transformer.plan ONCE; Profile 0 = static step, Profile 1 = dynamic prefill.
        self.step = Engine(directory / 'transformer.plan', allocate_device_memory=False, profile_index=STEP_PROFILE_INDEX)
        if getattr(self.step.engine, 'num_optimization_profiles', 2) < 2:
            raise CacheCompatibilityError('Unified GPT transformer.plan requires 2 optimization profiles; rebuild locally')
        self.prefill = self.step.fork(profile_index=PREFILL_PROFILE_INDEX, allocate_device_memory=False)
        Engine.share_device_memory([self.step, self.prefill])
        step_inputs, step_outputs = self.step.tensor_names()
        if not {'x', 'k_cache', 'v_cache', 'attn_mask'}.issubset(step_inputs) or not {'hidden', 'k_new', 'v_new'}.issubset(step_outputs):
            raise CacheCompatibilityError(
                f"GPT transformer tensor signature mismatch (inputs={sorted(step_inputs)}, outputs={sorted(step_outputs)}); "
                f"expected '{GRAPH_VERSION}' layout; rebuild locally"
            )
        self.fallback = fallback
        self.fallback_calls = 0
        self.active = False
        # Single static KV cache (eliminates 24 MiB double buffer and 48 MiB per-step copies).
        self.k_cache = torch.zeros((24, 1, MAX_LEN, 512), device='cuda', dtype=torch.float16)
        self.v_cache = torch.zeros((24, 1, MAX_LEN, 512), device='cuda', dtype=torch.float16)
        self.k_views = [self.k_cache[i] for i in range(24)]
        self.v_views = [self.v_cache[i] for i in range(24)]
        self.step_x = torch.empty((1, 1, 512), device='cuda', dtype=torch.float16)
        self.step_idx = torch.zeros((1,), device='cuda', dtype=torch.int64)
        self.step_mask = torch.ones((1, 1, 1, MAX_LEN + 1), device='cuda', dtype=torch.bool)
        self.step_mask[:, :, :, MAX_LEN:].fill_(False)
        self.false_mask = torch.zeros((1, 1, 1, 1), device='cuda', dtype=torch.bool)
        self.true_mask = torch.ones((1, 1, 1, 1), device='cuda', dtype=torch.bool)
        self.mask_positions = torch.arange(MAX_LEN, device='cuda', dtype=torch.int64).view(1, 1, 1, MAX_LEN)
        self.graph = None
        self.graphs = None
        self.graph_contexts = []
        self.graph_hidden = None
        self.graph_error = None
        self.graph_setup_ms = 0.0
        self.graph_attempted = False
        self.graph_replays = 0
        self.capture_enabled = config.get('trtCudaGraph', True)
        self.length = 0

    def all_engines(self):
        engines = []
        seen = set()
        for eng in [self.prefill, self.step, *getattr(self, 'graph_contexts', [])]:
            if eng is not None and id(eng) not in seen:
                seen.add(id(eng))
                engines.append(eng)
        return engines

    def _ensure_fallback_device(self, device):
        fb = self.fallback
        if fb is None:
            return
        if isinstance(fb, torch.nn.Module):
            for tensor in (*fb.parameters(), *fb.buffers()):
                if tensor.device != device:
                    fb.to(device)
                    break
        blocks = getattr(fb, 'blocks', None)
        if not blocks:
            return
        first = blocks[0]
        first_w = getattr(first, 'qkv_w', None)
        if torch.is_tensor(first_w) and first_w.device == device:
            return
        for block in blocks:
            for attr in ('qkv_w', 'qkv_b', 'out_w', 'out_b', 'norm_w1', 'norm_b1', 'norm_w2', 'norm_b2'):
                _move_tensor_attr(block, attr, device)
            mlp = getattr(block, 'mlp', None)
            if mlp is not None:
                for attr in ('w1', 'b1', 'w2', 'b2'):
                    _move_tensor_attr(mlp, attr, device)

    def _step_inputs(self):
        return dict(x=self.step_x, k_cache=self.k_cache, v_cache=self.v_cache, attn_mask=self.step_mask)

    def _apply_kv_update(self, out):
        k_new = out['k_new'].detach()
        v_new = out['v_new'].detach()
        if k_new.dtype != self.k_cache.dtype:
            k_new = k_new.to(self.k_cache.dtype)
        if v_new.dtype != self.v_cache.dtype:
            v_new = v_new.to(self.v_cache.dtype)
        self.k_cache.index_copy_(2, self.step_idx, k_new)
        self.v_cache.index_copy_(2, self.step_idx, v_new)
        self.step_mask.index_copy_(3, self.step_idx, self.false_mask)
        self.step_idx.add_(1)

    def capture(self, x):
        self.graph_attempted = True
        start = time.perf_counter()
        initial_calls = self.step.calls
        self.step_x.copy_(x)
        self.step_idx.fill_(self.length)
        inputs = self._step_inputs()
        warmup_mutated = False
        try:
            # TensorRT requires a warm enqueue before CUDA graph capture.
            out = self.step(inputs)
            self._apply_kv_update(out)
            torch.cuda.current_stream().synchronize()
            warmup_mutated = True
            # Restore slot self.length before capture so the real replay executes cleanly.
            self.step_idx.fill_(self.length)
            self.step_mask.index_copy_(3, self.step_idx, self.true_mask)
            self.k_cache[:, :, self.length, :].zero_()
            self.v_cache[:, :, self.length, :].zero_()
            torch.cuda.current_stream().synchronize()
            warmup_mutated = False

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = self.step(inputs)
                self._apply_kv_update(out)
            self.graph = graph
            self.graphs = [graph]
            self.graph_contexts = [self.step]
            self.graph_hidden = out['hidden']
            self.captured_bindings = self.binding_state()
        except RuntimeError as exc:
            self.graph = None
            self.graphs = None
            self.graph_contexts = []
            self.graph_hidden = None
            self.graph_error = f'GPT step CUDA graph unavailable; ordinary TRT used: {exc}'
        finally:
            if warmup_mutated:
                self.step_idx.fill_(self.length)
                self.step_mask.index_copy_(3, self.step_idx, self.true_mask)
                self.k_cache[:, :, self.length, :].zero_()
                self.v_cache[:, :, self.length, :].zero_()
            self.step.calls = initial_calls
            self.graph_setup_ms = (time.perf_counter() - start) * 1000

    def binding_state(self):
        states = []
        for runner in getattr(self, 'graph_contexts', []):
            tensors = dict(
                x=self.step_x,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                attn_mask=self.step_mask,
                hidden=runner.outputs['hidden'],
                k_new=runner.outputs['k_new'],
                v_new=runner.outputs['v_new'],
            )
            states.append(dict(
                context=id(runner.context),
                buffers={
                    name: dict(
                        address=t.data_ptr(),
                        shape=list(t.shape),
                        contextAddress=runner.context.get_tensor_address(name),
                        contextShape=list(runner.context.get_tensor_shape(name)),
                    )
                    for name, t in tensors.items()
                },
            ))
        return states

    def process_prompt(self, x, attn_mask, padding_mask=None, *args):
        if self.graphs and self.binding_state() != self.captured_bindings:
            self.graph = None
            self.graphs = None
            self.graph_contexts = []
            self.graph_hidden = None
            self.capture_enabled = False
            self.graph_error = 'Captured GPT shape/address/context changed; ordinary TRT used safely'
        max_len = self.k_cache.shape[2]
        self.active = x.shape[0] == 1 and 16 <= x.shape[1] < max_len and padding_mask is None
        if not self.active:
            self.fallback_calls += 1
            self._ensure_fallback_device(x.device)
            return self.fallback.process_prompt(x, attn_mask, padding_mask, *args)
        seq_len = x.shape[1]
        mask = attn_mask.reshape(-1, seq_len, seq_len)[0].contiguous()
        prefill_mask = torch.ones((1, 1, seq_len, seq_len + 1), device=x.device, dtype=torch.bool)
        prefill_mask[0, 0, :, 1:].copy_(mask)
        out = self.prefill(dict(
            x=x,
            k_cache=self.k_cache[:, :, :1, :],
            v_cache=self.v_cache[:, :, :1, :],
            attn_mask=prefill_mask,
        ))
        self.k_cache[:, :, :seq_len, :].copy_(out['k_new'])
        self.v_cache[:, :, :seq_len, :].copy_(out['v_new'])
        hidden = out['hidden'].to(x.dtype)
        out = None
        # Immediately release transient prefill outputs (avoids retaining 24-48 MiB KV buffers).
        if hasattr(self.prefill, 'outputs') and isinstance(self.prefill.outputs, dict):
            self.prefill.outputs.pop('k_new', None)
            self.prefill.outputs.pop('v_new', None)
            self.prefill.outputs.pop('hidden', None)
        self.length = seq_len
        torch.ge(self.mask_positions, self.length, out=self.step_mask[:, :, :, :max_len])
        self.step_mask[:, :, :, max_len:].fill_(False)
        self.step_idx.fill_(self.length)
        return hidden, self.k_views, self.v_views

    def decode_next_token(self, x, k, v, *args, **kwargs):
        max_len = self.k_cache.shape[2]
        if not self.active or self.length >= max_len:
            if self.active:
                k = [t[:, :self.length] for t in k]
                v = [t[:, :self.length] for t in v]
            self.active = False
            self.fallback_calls += 1
            self._ensure_fallback_device(x.device)
            return self.fallback.decode_next_token(x, k, v, *args, **kwargs)
        if self.capture_enabled and not self.graph_attempted:
            self.capture(x)
        if self.graph is not None:
            self.step_x.copy_(x)
            self.graph.replay()
            self.step.calls += 1
            self.graph_replays += 1
            hidden = self.graph_hidden
        else:
            self.step_x.copy_(x)
            out = self.step(self._step_inputs())
            self._apply_kv_update(out)
            hidden = out['hidden']
        self.length += 1
        return hidden.to(x.dtype), self.k_views, self.v_views


def prepare(config, directory, capture=None):
    import tensorrt as trt
    from minimal_t2s import Text2SemanticDecoder
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    data = torch.load(config['models']['gpt'], map_location='cpu', weights_only=False)
    if data['config']['model']['n_layer'] != 24 or data['config']['model']['hidden_dim'] != 512:
        raise RuntimeError('This GPT engine profile requires 24 layers and width 512; use ordinary CUDA for other models')
    model = Text2SemanticDecoder(data['config']).eval().cuda().half()
    model.load_state_dict({k.removeprefix('model.'): v for k, v in data['weight'].items()})
    for p in model.parameters():
        p.requires_grad_(False)
    real = (
        torch.load(capture, map_location='cuda', weights_only=False)
        if capture
        else dict(
            x=torch.randn((1, 1, 512), device='cuda', dtype=torch.float16),
            k=[torch.randn((1, 138, 512), device='cuda', dtype=torch.float16) for _ in range(24)],
            v=[torch.randn((1, 138, 512), device='cuda', dtype=torch.float16) for _ in range(24)],
        )
    )
    n = int(real['k'][0].shape[1])
    prefill_opt = max(16, min(n, MAX_LEN - 1))

    report = dict(
        identity=identity(config),
        validated=False,
        plans={},
        modules={},
        coverage='Unified dual-profile FP16 TRT GPT transformer (Profile 0 static in-place KV step, Profile 1 dynamic prefill); exact sampling, embeddings and SoVITS stay Torch',
    )
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2))

    onnx_path = directory / 'transformer.onnx'
    start = time.perf_counter()
    export_unified_transformer_onnx(model, onnx_path, device='cuda', dtype=torch.float16, trace_q=18, trace_kv=10)
    export_ms = (time.perf_counter() - start) * 1000

    log = logger()
    builder = trt.Builder(log)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, log)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    bc = builder.create_builder_config()
    # Lossless FP16 only; never enable INT8/FP8 quantization.
    bc.set_flag(trt.BuilderFlag.FP16)
    bc.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
    if hasattr(bc, 'builder_optimization_level'):
        bc.builder_optimization_level = 5

    # Profile 0 (Step): fully static shapes for optimal kernel selection and CUDA Graph capture.
    step_profile = builder.create_optimization_profile()
    step_profile.set_shape('x', (1, 1, 512), (1, 1, 512), (1, 1, 512))
    step_profile.set_shape('k_cache', (24, 1, MAX_LEN, 512), (24, 1, MAX_LEN, 512), (24, 1, MAX_LEN, 512))
    step_profile.set_shape('v_cache', (24, 1, MAX_LEN, 512), (24, 1, MAX_LEN, 512), (24, 1, MAX_LEN, 512))
    step_profile.set_shape('attn_mask', (1, 1, 1, MAX_LEN + 1), (1, 1, 1, MAX_LEN + 1), (1, 1, 1, MAX_LEN + 1))
    bc.add_optimization_profile(step_profile)

    # Profile 1 (Prefill): dynamic q_len in [16, MAX_LEN - 1], static dummy kv_len = 1.
    prefill_profile = builder.create_optimization_profile()
    prefill_profile.set_shape('x', (1, 16, 512), (1, prefill_opt, 512), (1, MAX_LEN - 1, 512))
    prefill_profile.set_shape('k_cache', (24, 1, 1, 512), (24, 1, 1, 512), (24, 1, 1, 512))
    prefill_profile.set_shape('v_cache', (24, 1, 1, 512), (24, 1, 1, 512), (24, 1, 1, 512))
    prefill_profile.set_shape('attn_mask', (1, 1, 16, 17), (1, 1, prefill_opt, prefill_opt + 1), (1, 1, MAX_LEN - 1, MAX_LEN))
    bc.add_optimization_profile(prefill_profile)

    start = time.perf_counter()
    plan = builder.build_serialized_network(net, bc)
    build_ms = (time.perf_counter() - start) * 1000
    if plan is None:
        raise RuntimeError('GPT unified transformer build failed')
    pp = directory / 'transformer.plan'
    with open(pp, 'xb') as f:
        f.write(bytes(plan))

    step_runner = Engine(pp, allocate_device_memory=False, profile_index=STEP_PROFILE_INDEX)
    prefill_runner = step_runner.fork(profile_index=PREFILL_PROFILE_INDEX, allocate_device_memory=False)
    Engine.share_device_memory([step_runner, prefill_runner])

    def validate_outputs(label, expected_tuple, actual_dict):
        checks = {}
        for key, ref in zip(('hidden', 'k_new', 'v_new'), expected_tuple):
            out = actual_dict[key].float()
            ref = ref.float()
            error = (out - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-6)
            checks[key] = dict(
                relativeRmse=error.item(),
                maxAbs=(out - ref).abs().max().item(),
                finite=bool(torch.isfinite(out).all()),
            )
            if not checks[key]['finite'] or error > 0.03:
                raise RuntimeError(f'GPT {label} numeric validation failed: {checks}')
        return checks

    with torch.inference_mode():
        # Validate Profile 0 (Step) against original PyTorch T2STransformer.decode_next_token.
        k_pad = torch.nn.functional.pad(torch.stack(real['k']), (0, 0, 0, MAX_LEN - n))
        v_pad = torch.nn.functional.pad(torch.stack(real['v']), (0, 0, 0, MAX_LEN - n))
        step_mask = torch.ones((1, 1, 1, MAX_LEN + 1), device='cuda', dtype=torch.bool)
        step_mask[:, :, :, :n] = False
        step_mask[:, :, :, MAX_LEN] = False
        ref_step_h, ref_step_ks, ref_step_vs = model.t2s_transformer.decode_next_token(
            real['x'], [t.clone() for t in real['k']], [t.clone() for t in real['v']]
        )
        expected_step = (
            ref_step_h,
            torch.stack([t[:, -1:, :] for t in ref_step_ks]),
            torch.stack([t[:, -1:, :] for t in ref_step_vs]),
        )
        actual_step = step_runner(dict(x=real['x'], k_cache=k_pad, v_cache=v_pad, attn_mask=step_mask))
        torch.cuda.synchronize()
        step_checks = validate_outputs('step(profile0)', expected_step, actual_step)

        # Validate Profile 1 (Prefill) against original PyTorch T2STransformer.process_prompt.
        px = torch.randn((1, prefill_opt, 512), device='cuda', dtype=torch.float16)
        pm = torch.triu(torch.ones((prefill_opt, prefill_opt), device='cuda', dtype=torch.bool), 1)
        prefill_mask = torch.ones((1, 1, prefill_opt, prefill_opt + 1), device='cuda', dtype=torch.bool)
        prefill_mask[0, 0, :, 1:].copy_(pm)
        dummy_k = torch.zeros((24, 1, 1, 512), device='cuda', dtype=torch.float16)
        dummy_v = torch.zeros((24, 1, 1, 512), device='cuda', dtype=torch.float16)
        ref_pre_h, ref_pre_ks, ref_pre_vs = model.t2s_transformer.process_prompt(px, pm)
        expected_prefill = (ref_pre_h, torch.stack(ref_pre_ks), torch.stack(ref_pre_vs))
        actual_prefill = prefill_runner(dict(x=px, k_cache=dummy_k, v_cache=dummy_v, attn_mask=prefill_mask))
        torch.cuda.synchronize()
        prefill_checks = validate_outputs('prefill(profile1)', expected_prefill, actual_prefill)

    report['plans'][pp.name] = sha256(pp)
    report['modules']['transformer'] = dict(
        exportMs=export_ms,
        buildMs=build_ms,
        onnxSha256=sha256(onnx_path),
        profiles=dict(
            step=dict(profileIndex=STEP_PROFILE_INDEX, checks=step_checks),
            prefill=dict(profileIndex=PREFILL_PROFILE_INDEX, optTokens=prefill_opt, checks=prefill_checks),
        ),
    )
    report['validated'] = True
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2))
    return report
