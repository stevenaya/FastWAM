"""Optional fixed-shape TRT video prefill; action denoising/VJP stays in Torch."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fastwam.models.wan22 import mot


VIDEO_INPUTS = ("tokens", "cos", "sin", "t_mod", "context", "context_mask", "attention_mask")


def video_inputs(kwargs):
    freqs = kwargs["video_freqs"]
    return (kwargs["video_tokens"], freqs.real.float(), freqs.imag.float(),
            kwargs["video_t_mod"], kwargs["video_context"],
            kwargs["video_context_mask"], kwargs["video_attention_mask"])


def real_rope(x, freqs, num_heads):
    # ONNX/TRT has no complex128 multiply. Keep rotation in FP32, then BF16.
    pair = x.float().reshape(*x.shape[:2], num_heads, -1, 2)
    cos, sin = freqs
    a, b = pair[..., 0], pair[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(2).to(x.dtype)


@contextmanager
def export_ops():
    original_rope, original_gelu, original_silu = mot.rope_apply, F.gelu, F.silu
    original_sdpa = F.scaled_dot_product_attention
    mot.rope_apply = real_rope
    # Preserve Torch BF16 activation's FP32 opmath instead of rounding every op.
    F.gelu = lambda x, approximate="none": original_gelu(x.float(), approximate=approximate).to(x.dtype)
    F.silu = lambda x, inplace=False: original_silu(x.float(), inplace=inplace).to(x.dtype)
    # Torch 2.7's ONNX SDPA decomposition promotes BF16 intermediates to FP32.
    # Explicitly restore the native attention output dtype before projections.
    def sdpa(q, k, v, **kwargs):
        return original_sdpa(q, k, v, **kwargs).to(q.dtype)
    F.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        mot.rope_apply, F.gelu, F.silu = original_rope, original_gelu, original_silu
        F.scaled_dot_product_attention = original_sdpa


class VideoPrefill(nn.Module):
    def __init__(self, model_mot):
        super().__init__()
        self.mot = model_mot

    def forward(self, tokens, cos, sin, t_mod, context, context_mask, attention_mask):
        keys, values = self.mot.prefill_video_cache_tensor(
            tokens, (cos, sin), t_mod, context, context_mask, attention_mask,
        )
        return tuple(keys + values)


class Engine:
    """Single-inflight runner. Fresh outputs remain valid for guided backward."""

    _logger = None

    def __init__(self, path):
        import tensorrt as trt

        if Engine._logger is None:
            Engine._logger = trt.Logger(trt.Logger.WARNING)
        self.logger = Engine._logger
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot load TRT engine: {path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.inputs, self.outputs = [], []
        self.dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16,
                       trt.float16: torch.float16, trt.bool: torch.bool, trt.int64: torch.int64}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            target = self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
            target.append(name)

    def __del__(self):
        # TensorRT contexts/engines must be destroyed before their runtime.
        self.context = None
        self.engine = None
        self.runtime = None

    def __call__(self, tensors):
        caller = torch.cuda.current_stream(next(iter(tensors.values())).device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            output = self._execute(tensors)
        caller.wait_stream(self.stream)
        for tensor in output.values():
            tensor.record_stream(caller)
        return output

    def _execute(self, tensors):
        buffers = {}
        for name in self.inputs:
            tensor = tensors[name].contiguous()
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = self.dtypes[self.engine.get_tensor_dtype(name)]
            if not tensor.is_cuda or tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(f"TRT {name} expects CUDA {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
            tensor.record_stream(self.stream)
            buffers[name] = tensor
        device = next(iter(buffers.values())).device
        for name in self.outputs:
            buffers[name] = torch.empty(tuple(self.engine.get_tensor_shape(name)), device=device,
                                       dtype=self.dtypes[self.engine.get_tensor_dtype(name)])
        for name, tensor in buffers.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream(device).cuda_stream):
            raise RuntimeError("TRT execution failed")
        return {name: buffers[name] for name in self.outputs}


def install_video_prefill(policy, directory):
    if policy.compile_action_infer:
        raise ValueError("TRT video prefill cannot be combined with compile-action-infer")
    path = Path(directory) / "video_prefill.engine"
    if not path.is_file():
        raise FileNotFoundError(path)
    # Keep prepare()/patch embedding; the replaced blocks need no Torch copy.
    policy.model.video_expert.blocks = nn.ModuleList()
    torch.cuda.empty_cache()
    engine = Engine(path)
    layers = policy.model.mot.num_layers

    def prefill(**kwargs):
        output = engine(dict(zip(VIDEO_INPUTS, video_inputs(kwargs))))
        return ([output[f"key_{i}"] for i in range(layers)],
                [output[f"value_{i}"] for i in range(layers)])

    policy.model.mot.prefill_video_cache_tensor = prefill
