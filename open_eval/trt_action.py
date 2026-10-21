"""Optional action forward and complete input-VJP TensorRT adapters."""

from pathlib import Path

import torch
from torch import nn

from fastwam.models.wan22.wan_video_dit import sinusoidal_embedding_1d
from open_eval.trt import Engine, export_ops


def input_names(layers):
    return ["action", "time_features", "cos", "sin", "context", "context_mask", "attention_mask"] + [
        f"{kind}_{i}" for kind in ("key", "value") for i in range(layers)]


def action_inputs(expert, kwargs):
    action = kwargs["latents_action"]
    freqs = expert.get_freqs(action.shape[1])
    return (action, sinusoidal_embedding_1d(expert.freq_dim, kwargs["timestep_action"]),
            freqs.real.float(), freqs.imag.float(), kwargs["context"], kwargs["context_mask"],
            kwargs["action_attention_mask"], *kwargs["video_cache_k"], *kwargs["video_cache_v"])


class ActionForward(nn.Module):
    def __init__(self, model_mot):
        super().__init__()
        self.mot = model_mot

    def forward(self, action, time_features, cos, sin, context, context_mask, attention_mask, *cache):
        expert = self.mot.mixtures["action"]
        t = expert.time_embedding(time_features)
        t_mod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim))
        tokens = expert.action_encoder(action)
        context_emb = expert.text_embedding(context)
        context_mask = context_mask.unsqueeze(1).expand(-1, action.shape[1], -1)
        layers = self.mot.num_layers
        tokens = self.mot.forward_action_with_video_cache_tensor(
            tokens, (cos, sin), t_mod, context_emb, context_mask,
            list(cache[:layers]), list(cache[layers:]), attention_mask,
        )
        return expert.post(tokens)


class ActionVJP(nn.Module):
    def __init__(self, forward):
        super().__init__()
        self.denoise = forward

    def forward(self, prior, weights, sigma, action, *inputs):
        def clean_estimate(x):
            velocity = self.denoise(x.to(action.dtype), *inputs)
            return x - sigma * velocity.float(), velocity

        clean, pullback, velocity = torch.func.vjp(clean_estimate, action.float(), has_aux=True)
        residual = ((prior - clean) * (1 - weights)).detach()
        correction, = pullback(residual)
        return velocity, correction


def tensor_to(x, **kwargs):
    return x.to(dtype=kwargs.get("dtype", x.dtype), device=kwargs.get("device", x.device))


def softmax(x, dim, half_to_float):
    return torch.softmax(x, dim, dtype=torch.float32 if half_to_float else x.dtype)


def layer_norm(x, shape, weight, bias, eps, *, stats_dtype):
    y = x.float()
    axes = tuple(range(-len(shape), 0))
    mean = y.mean(axes, keepdim=True)
    rstd = ((y - mean).square().mean(axes, keepdim=True) + eps).rsqrt()
    output = torch.nn.functional.layer_norm(
        y, shape, weight.float() if weight is not None else None,
        bias.float() if bias is not None else None, eps,
    ).to(x.dtype)
    return output, mean.to(stats_dtype), rstd.to(stats_dtype)


def trace_vjp(module, tensors):
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch._decomp import core_aten_decompositions
    from torch.nn.attention import sdpa_kernel, SDPBackend

    # Materialize backward as ordinary ATen ops; TRT does not run autograd.
    # Math SDPA avoids a fused FlashAttention backward operator in the graph.
    with export_ops(), sdpa_kernel(SDPBackend.MATH), torch.enable_grad():
        graph = make_fx(module, decomposition_table=core_aten_decompositions())(*tensors)
    for node in list(graph.graph.nodes):
        if node.target == torch.ops.aten._to_copy.default:
            node.target = tensor_to
        elif node.target == torch.ops.aten._softmax.default:
            node.target = softmax
        elif node.target == torch.ops.aten.native_layer_norm.default:
            node.target = layer_norm
            node.kwargs = dict(node.kwargs, stats_dtype=node.meta["val"][1].dtype)
        elif node.target == torch.ops.aten.alias.default:
            node.replace_all_uses_with(node.args[0])
            graph.graph.erase_node(node)
    graph.recompile()
    return graph


def install_action_engines(policy, directory, *, guided=False):
    directory = Path(directory)
    paths = [directory / "action_forward.engine"]
    if guided:
        paths.append(directory / "action_guided.engine")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    expert = policy.model.action_expert
    names = input_names(policy.model.mot.num_layers)
    # Keep only the positional frequencies/metadata needed to form engine inputs.
    for name in ("action_encoder", "text_embedding", "time_embedding", "time_projection", "head"):
        setattr(expert, name, nn.Identity())
    expert.blocks = nn.ModuleList()
    torch.cuda.empty_cache()
    forward_engine = Engine(paths[0])

    def denoise(**kwargs):
        if torch.is_grad_enabled() and kwargs["latents_action"].requires_grad:
            raise RuntimeError("Action forward TRT has no autograd; use trt-action=guided for guided RTC")
        output = forward_engine(dict(zip(names, action_inputs(expert, kwargs))))
        return output["velocity"]

    policy.model._denoise_action_with_video_cache = denoise
    if guided:
        guided_engine = Engine(paths[1])

        def vjp(*, prior, weights, sigma, **kwargs):
            inputs = dict(zip(names, action_inputs(expert, kwargs)))
            inputs.update(prior=prior, weights=weights, sigma=sigma.reshape(()))
            output = guided_engine(inputs)
            return output["velocity"], output["correction"]

        policy.model._action_vjp_with_video_cache = vjp
