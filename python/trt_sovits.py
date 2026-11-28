"""MIT split export bridge for pinned MIT GPT-SoVITS acoustic inference.

Reuses SynthesizerTrn modules directly, as in Apache minimal_inference exports.
Streaming crop/crossfade, noise generation and statistics projection stay Torch.
"""
import json
from pathlib import Path
import time
import torch
from trt_contract import engine_contract, validate_identity, CacheCompatibilityError, guarded_initialization
from trt_ar import Engine
from trt_speaker import sha256, logger

ENCODER_MAX_FRAMES = 512
FLOW_DECODER_MAX_FRAMES = 160
GRAPH_VERSION_V2 = 'sovits-streaming-cores-v2'


def _ensure_module_on_device(module, device):
    if module is None:
        return
    for p in module.parameters():
        if p.device != device:
            module.to(device)
            return
    for b in module.buffers():
        if b.device != device:
            module.to(device)
            return


def identity(config, graph_version=GRAPH_VERSION_V2, flow_decoder_max_frames=FLOW_DECODER_MAX_FRAMES):
    import tensorrt as trt
    root = Path(config['source']) / 'GPT_SoVITS/module'
    info = dict(
        engineContract=engine_contract('sovits', prepare),
        weights=sha256(config['models']['sovits']),
        sources={n: sha256(root / n) for n in ['models.py', 'modules.py', 'attentions.py', 'commons.py']},
        graphVersion=graph_version,
        tensorrt=trt.__version__,
        gpuUuid=str(torch.cuda.get_device_properties(0).uuid),
        capability=list(torch.cuda.get_device_capability()),
    )
    if graph_version == GRAPH_VERSION_V2:
        info['flowDecoderMaxFrames'] = int(flow_decoder_max_frames)
    return info


@guarded_initialization
class Modules:
    def __init__(self, directory, config, model):
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        plans = manifest.get('plans', {})
        validate_identity(directory / 'manifest.json', manifest, identity(config, graph_version=GRAPH_VERSION_V2))
        for req_name in ('encoder.plan', 'flow_decoder.plan'):
            if req_name not in plans:
                raise CacheCompatibilityError('Missing required TensorRT plan in manifest: ' + req_name)
        for name, digest in plans.items():
            if sha256(directory / name) != digest:
                raise CacheCompatibilityError('TensorRT plan checksum mismatch; rebuild locally')
        self.fused_flow_decoder = True
        self.engines = {
            'encoder': Engine(directory / 'encoder.plan'),
            'flow_decoder': Engine(directory / 'flow_decoder.plan'),
        }
        self.flow_decoder_max_frames = int(
            manifest.get('identity', {}).get('flowDecoderMaxFrames', FLOW_DECODER_MAX_FRAMES)
        )
        self.calls = 0
        self.fallback_calls = 0
        self._window_cache = {}
        enc = model.enc_p
        orig_enc = enc.forward
        orig_flow = model.flow.forward
        orig_dec = model.dec.forward

        def encoder(y, y_lengths, text, text_lengths, ge, speed=1, test=None, result_length=None, overlap_frames=None, padding_length=None):
            if y.shape[0] != 1 or not 16 <= y.shape[2] <= ENCODER_MAX_FRAMES or not 1 <= text.shape[1] <= 256 or speed != 1 or test is not None or padding_length:
                self.fallback_calls += 1
                _ensure_module_on_device(enc, y.device)
                return orig_enc(y, y_lengths, text, text_lengths, ge, speed, test, result_length, overlap_frames, padding_length)
            enc_engine = self.engines['encoder']
            if overlap_frames is not None:
                prev_buf = enc_engine.outputs.get('encoded') if hasattr(enc_engine, 'outputs') else None
                if prev_buf is not None and overlap_frames.untyped_storage().data_ptr() == prev_buf.untyped_storage().data_ptr():
                    overlap_frames = overlap_frames.clone()
            out = enc_engine(dict(y=y, text=text, ge=ge))
            x = out['encoded']
            mask = out['mask']
            out = None
            if hasattr(enc_engine, 'outputs') and isinstance(enc_engine.outputs, dict):
                enc_engine.outputs.clear()
            if result_length is not None:
                x = x[:, :, -result_length:]
                mask = mask[:, :, -result_length:]
            if x.dtype != y.dtype:
                x = x.to(y.dtype)
            if mask.dtype != y.dtype:
                mask = mask.to(y.dtype)
            # Same overlap operation as pinned MIT TextEncoder.forward.
            if overlap_frames is not None:
                n = overlap_frames.shape[-1]
                win_key = (n, y.device)
                win_pair = self._window_cache.get(win_key)
                if win_pair is None:
                    window = torch.sin(torch.arange(n * 2, device=y.device) * torch.pi / (n * 2))
                    win_pair = (window[:n].view(1, 1, -1), window[n:].view(1, 1, -1))
                    self._window_cache[win_key] = win_pair
                x[:, :, :n] = win_pair[0] * x[:, :, :n] + win_pair[1] * overlap_frames
            stats = enc.proj(x) * mask
            mean, logs = torch.split(stats, enc.out_channels, dim=1)
            self.calls += 1
            return x, mean, logs, mask, x, mask

        enc.forward = encoder

        def flow_decoder(z_p, y_mask, ge):
            if ge is None or z_p.shape[0] != 1 or not 8 <= z_p.shape[2] <= self.flow_decoder_max_frames:
                self.fallback_calls += 1
                _ensure_module_on_device(model.flow, z_p.device)
                _ensure_module_on_device(model.dec, z_p.device)
                z = orig_flow(z_p, y_mask, g=ge, reverse=True)
                return orig_dec((z * y_mask)[:, :, :], g=ge)
            self.calls += 1
            fd_engine = self.engines['flow_decoder']
            out = fd_engine(dict(latent=z_p, mask=y_mask, ge=ge))['audio']
            result = out if out.dtype == z_p.dtype else out.to(z_p.dtype)
            if hasattr(fd_engine, 'outputs') and isinstance(fd_engine.outputs, dict):
                fd_engine.outputs.clear()
            return result

        def safe_orig_flow(x, x_mask, g=None, reverse=False):
            _ensure_module_on_device(model.flow, x.device)
            return orig_flow(x, x_mask, g=g, reverse=reverse)

        def safe_orig_dec(x, g=None):
            _ensure_module_on_device(model.dec, x.device)
            return orig_dec(x, g=g)

        model._flow_and_decode = flow_decoder
        model.flow.forward = safe_orig_flow
        model.dec.forward = safe_orig_dec

    def all_engines(self):
        return list(self.engines.values())


def prepare(config, directory, capture):
    import tensorrt as trt
    import onnx
    from process_ckpt import load_sovits_new, get_sovits_version_from_path_fast
    from module.models import SynthesizerTrn
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if capture:
        data = load_sovits_new(config['models']['sovits'])
        hps = data['config']
        kwargs = dict(hps['model'])
        kwargs.update(semantic_frame_rate='25hz', version=get_sovits_version_from_path_fast(config['models']['sovits'])[1])
        model = SynthesizerTrn(
            hps['data']['filter_length'] // 2 + 1,
            hps['train']['segment_size'] // hps['data']['hop_length'],
            n_speakers=hps['data']['n_speakers'],
            **kwargs,
        )
        model.load_state_dict(data['weight'], strict=False)
        model = model.eval().cuda().half()
        real = torch.load(capture, map_location='cuda', weights_only=False)
    else:
        # Prepare from the user's fixed reference using the same real TTS path.
        # This one-time calibration is not included in request latency numbers.
        import os
        os.environ['version'] = 'v2ProPlus'
        os.environ['bert_path'] = config['models']['bert']
        from TTS_infer_pack import TTS as upstream
        from reference_audio import install_reference_audio
        install_reference_audio(upstream)
        TTS, TTS_Config = upstream.TTS, upstream.TTS_Config
        cfg = TTS_Config({'custom': dict(
            device='cuda',
            is_half=True,
            version='v2ProPlus',
            t2s_weights_path=config['models']['gpt'],
            vits_weights_path=config['models']['sovits'],
            bert_base_path=config['models']['bert'],
            cnhuhbert_base_path=config['models']['hubert'],
        )})
        cfg.configs_path = str(Path(config['stateDir']) / 'runtime-infer.yaml')
        tts = TTS(cfg)
        model = tts.vits_model
        real = {}
        originals = []
        for label, part in [('encoder', model.enc_p), ('flow', model.flow), ('decoder', model.dec)]:
            fn = part.forward
            originals.append((part, fn))

            def capture_call(label, fn):
                def wrapped(*a, **kw):
                    if label not in real:
                        def clone(t):
                            return t.detach().clone() if torch.is_tensor(t) else t
                        real[label] = dict(args=[clone(t) for t in a], kwargs={k: clone(v) for k, v in kw.items()})
                    return fn(*a, **kw)
                return wrapped

            part.forward = capture_call(label, fn)
        inputs = dict(
            text=config['reference']['text'],
            text_lang=config['reference']['language'],
            ref_audio_path=config['reference']['audio'],
            prompt_text=config['reference']['text'],
            prompt_lang=config['reference']['language'],
            seed=9001,
            top_k=5,
            top_p=0.8,
            temperature=0.7,
            batch_size=1,
            text_split_method='cut5',
            split_bucket=False,
            parallel_infer=True,
            streaming_mode=True,
            return_fragment=False,
            use_cuda_graph=False,
            use_flash_attention=False,
        )
        gen = tts.run(inputs)
        try:
            next(gen)
        finally:
            gen.close()
            for part, fn in originals:
                part.forward = fn
        if 'encoder' not in real or 'flow' not in real:
            raise RuntimeError('Reference calibration produced no complete SoVITS input')
        del tts
        torch.cuda.empty_cache()
    for p in model.parameters():
        p.requires_grad_(False)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.enc_p

        def forward(self, y, text, ge):
            yl = torch.ones(1, device=y.device, dtype=torch.int64) * y.shape[2]
            tl = torch.ones(1, device=y.device, dtype=torch.int64) * text.shape[1]
            result = self.model(y, yl, text, tl, ge)
            return result[-2], result[-1]

    class FlowDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.flow = model.flow
            self.dec = model.dec

        def forward(self, latent, mask, ge):
            z = self.flow(latent, mask, g=ge, reverse=True)
            return self.dec(z * mask, g=ge)

    ea = real['encoder']['args']
    fa = real['flow']['args']
    fk = real['flow']['kwargs']
    f_latent, f_mask = fa[0], fa[1]
    if f_latent.shape[2] > FLOW_DECODER_MAX_FRAMES:
        f_latent = f_latent[:, :, :FLOW_DECODER_MAX_FRAMES].contiguous()
        f_mask = f_mask[:, :, :FLOW_DECODER_MAX_FRAMES].contiguous()
    cases = [
        ('encoder', Encoder(), (ea[0], ea[2], ea[4]), ['y', 'text', 'ge'], ['encoded', 'mask']),
        ('flow_decoder', FlowDecoder(), (f_latent, f_mask, fk['g']), ['latent', 'mask', 'ge'], ['audio']),
    ]
    report = dict(
        identity=identity(config),
        validated=False,
        plans={},
        modules={},
        coverage='SoVITS acoustic encoder core and fused reverse flow + waveform decoder; streaming overlap, projection, noise and reference encoders remain Torch',
    )
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2))
    for name, wrapped, args, names, output_names in cases:
        axes = {n: {2: 'frames'} for n in names + output_names if n not in ['text', 'ge']}
        if name == 'encoder':
            axes['text'] = {1: 'phones'}
        if name == 'flow_decoder':
            axes['audio'] = {2: 'samples'}
        path = directory / (name + '.onnx')
        start = time.perf_counter()
        with open(path, 'xb') as f:
            torch.onnx.export(wrapped, args, f, input_names=names, output_names=output_names, dynamic_axes=axes, opset_version=17, dynamo=False)
        onnx.checker.check_model(str(path))
        export_ms = (time.perf_counter() - start) * 1000
        log = logger()
        builder = trt.Builder(log)
        net = builder.create_network(0)
        parser = trt.OnnxParser(net, log)
        if not parser.parse(path.read_bytes()):
            raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        bc = builder.create_builder_config()
        bc.set_flag(trt.BuilderFlag.FP16)
        bc.builder_optimization_level = 5
        bc.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
        profile = builder.create_optimization_profile()
        for n, t in zip(names, args):
            shape = tuple(t.shape)
            if n == 'ge':
                continue
            low = list(shape)
            opt = list(shape)
            high = list(shape)
            axis = 1 if n == 'text' else 2
            low[axis] = 1 if n == 'text' else (16 if name == 'encoder' else 8)
            high[axis] = 256 if n == 'text' else (ENCODER_MAX_FRAMES if name == 'encoder' else FLOW_DECODER_MAX_FRAMES)
            opt[axis] = max(low[axis], min(opt[axis], high[axis]))
            profile.set_shape(n, tuple(low), tuple(opt), tuple(high))
        bc.add_optimization_profile(profile)
        start = time.perf_counter()
        plan = builder.build_serialized_network(net, bc)
        build_ms = (time.perf_counter() - start) * 1000
        if plan is None:
            raise RuntimeError('SoVITS ' + name + ' engine build failed')
        pp = directory / (name + '.plan')
        with open(pp, 'xb') as f:
            f.write(bytes(plan))
        runner = Engine(pp)
        with torch.inference_mode():
            expected = wrapped(*args)
            expected = expected if isinstance(expected, tuple) else (expected,)
            actual = runner(dict(zip(names, args)))
            torch.cuda.synchronize()
            checks = {}
            for key, ref in zip(output_names, expected):
                out = actual[key].float()
                ref = ref.float()
                rmse = (out - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-6)
                checks[key] = dict(relativeRmse=rmse.item(), maxAbs=(out - ref).abs().max().item(), finite=bool(torch.isfinite(out).all()))
                if not checks[key]['finite'] or rmse > 0.03:
                    raise RuntimeError('SoVITS numeric validation failed: ' + str(checks))
        report['plans'][pp.name] = sha256(pp)
        report['modules'][name] = dict(exportMs=export_ms, buildMs=build_ms, checks=checks, onnxSha256=sha256(path))
        (directory / 'manifest.json').write_text(json.dumps(report, indent=2))
    report['validated'] = True
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2))
    return report
