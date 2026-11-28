"""MIT. Opt-in wall-clock lifecycle spans; no warmup, GPU synchronization or cache."""
import json
import os
import time
import functools
import itertools
import threading
import sys

_path = os.environ.get('SOVITSKIT_LIFECYCLE_TRACE')
_start = time.perf_counter()
_request_id = None
_sequence = itertools.count(1)
_local = threading.local()
_cupti_clock = None  # Set only by the explicit process-local CUPTI diagnostic wrapper.

def mark(name, event='point', **fields):
    if _path:
        global _request_id
        if name=='request.start': _request_id=fields.get('requestId')
        if _request_id is not None: fields.setdefault('requestId',_request_id)
        with open(_path, 'a', encoding='utf8') as file:
            file.write(json.dumps(dict(name=name,event=event,atMs=(time.perf_counter()-_start)*1000,pid=os.getpid(),threadId=threading.get_ident(),**({'cuptiNs':_cupti_clock()}if _cupti_clock else {}),**fields))+'\n')

def hook(obj, attr, name=None, describe=None):
    if not _path or not hasattr(obj,attr): return
    original=getattr(obj,attr)
    if getattr(original,'_sovitskit_lifecycle_hook',False): return
    @functools.wraps(original)
    def wrapped(*args,**kwargs):
        stack=getattr(_local,'stack',[]);_local.stack=stack
        span=next(_sequence);parent=stack[-1] if stack else None
        fields=describe(args,kwargs) if describe else {}
        nvtx=None
        if os.environ.get('SOVITSKIT_LIFECYCLE_NVTX')=='1' and (name=='ort.run' or (name or '').startswith('bert.')):
            torch=sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                fields.update(torchAllocatedBytes=torch.cuda.memory_allocated(),torchReservedBytes=torch.cuda.memory_reserved())
                nvtx=torch.cuda.nvtx;nvtx.range_push('sovitskit.'+name)
        start=time.perf_counter();mark(name or attr,'start',spanId=span,parentSpanId=parent,**fields)
        stack.append(span);outcome='error'
        try:
            result=original(*args,**kwargs);outcome='ok';return result
        finally:
            if nvtx is not None:nvtx.range_pop()
            stack.pop()
            mark(name or attr,'end',spanId=span,parentSpanId=parent,durationMs=(time.perf_counter()-start)*1000,outcome=outcome)
    wrapped._sovitskit_lifecycle_hook=True
    setattr(obj,attr,wrapped)

def install_components(tts,upstream):
    """Wall spans only. Do not add a warmup, synchronize CUDA or retain tensors."""
    if not _path:return
    import onnxruntime
    hook(onnxruntime.InferenceSession,'run','ort.run',lambda args,kwargs:dict(providers=args[0].get_providers()))
    hook(tts.text_preprocessor,'clean_text_inf','text.clean_text_inf')
    def bert_text(args,kwargs):
        text=args[0] if args else kwargs.get('text')
        if os.environ.get('SOVITSKIT_TRACE_TEXT')=='1':
            return dict(text=text,word2ph=args[1] if len(args)>1 else kwargs.get('word2ph'))
        return dict(characters=len(text) if text is not None else 0)
    hook(tts.text_preprocessor,'get_bert_feature','text.get_bert_feature',bert_text)
    hook(tts.text_preprocessor,'tokenizer','bert.tokenize')
    def bert_inputs(args,kwargs):
        return dict(inputs={key:dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device)) for key,value in kwargs.items() if hasattr(value,'shape')})
    hook(tts.bert_model,'forward','bert.model',bert_inputs)
    if hasattr(tts.bert_model,'bert'):hook(tts.bert_model.bert,'forward','bert.encoder')
    if hasattr(tts.bert_model,'cls'):hook(tts.bert_model.cls,'forward','bert.mlm_head')
    hook(upstream.torchaudio,'load','reference.audio_decode')
    hook(upstream,'load_audio_gpu','reference.load_audio_gpu')
    hook(upstream,'resample','reference.resample')
    hook(upstream,'_resampy_gpu_filter','reference.resample_filter')
    hook(tts.cnhuhbert_model.model,'forward','reference.hubert')
    hook(tts.vits_model,'extract_latent','reference.extract_latent')
