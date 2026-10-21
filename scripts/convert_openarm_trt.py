"""Offline video-prefill TRT export/build/compare. Never starts robot nodes.

Pass the usual open_eval/policy_server.py model arguments after this script's args.
Action denoising stays in PyTorch, including the full guided RTC VJP.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from open_eval.trt import VIDEO_INPUTS, VideoPrefill, export_ops, install_video_prefill, video_inputs


def export_external(module, tensors, path, inputs, outputs):
    """Stream weights separately to avoid ONNX's 2 GiB protobuf limit."""
    import onnx

    with torch.no_grad(), export_ops():
        torch.onnx.export(module, tensors, str(path), export_params=False,
                          do_constant_folding=False, keep_initializers_as_inputs=True,
                          opset_version=19, input_names=list(inputs), output_names=outputs, dynamo=False)
    graph = onnx.load(str(path))
    state = module.state_dict()
    data_path = path.with_suffix(".onnx.data")
    with data_path.open("wb") as file:
        for value in list(graph.graph.input):
            if value.name in inputs:
                continue
            tensor = state[value.name].detach().cpu().contiguous()
            data = tensor.view(torch.uint8).numpy()
            init = graph.graph.initializer.add()
            init.name, init.data_type = value.name, value.type.tensor_type.elem_type
            init.dims.extend(tensor.shape)
            init.data_location = onnx.TensorProto.EXTERNAL
            for key, val in {"location": data_path.name, "offset": str(file.tell()),
                             "length": str(data.nbytes)}.items():
                item = init.external_data.add()
                item.key, item.value = key, val
            file.write(memoryview(data))
            graph.graph.input.remove(value)
    onnx.save_model(graph, str(path))
    onnx.checker.check_model(str(path))


def load_policy(server_args):
    from open_eval.policy_server import create_backend, parse_args

    options = parse_args(server_args)
    if options.compile_action_infer or options.trt_engine_dir:
        raise ValueError("Conversion/verification needs native Torch model arguments")
    if options.warmup_sample is None:
        raise ValueError("Provide --warmup-sample with a recorded observation")
    with np.load(options.warmup_sample, allow_pickle=False) as sample:
        observation = {key: sample[key].copy() for key in sample.files}
    return create_backend(options).policy, observation, options


def export(args, server_args):
    policy, observation, options = load_policy(server_args)
    captured = {}
    native = policy.model.mot.prefill_video_cache_tensor

    def capture(**kwargs):
        keys, values = native(**kwargs)
        captured["inputs"] = tuple(x.detach().clone() for x in video_inputs(kwargs))
        captured["expected"] = tuple(keys + values)
        return keys, values

    policy.model.mot.prefill_video_cache_tensor = capture
    policy.predict(observation)
    policy.model.mot.prefill_video_cache_tensor = native
    module = VideoPrefill(policy.model.mot).eval()
    with torch.no_grad(), export_ops():
        adapted = module(*captured["inputs"])
    errors = [compare(a, b) for a, b in zip(adapted, captured["expected"])]
    print("Export adaptation max KV relative L2:", max(x["relative_l2"] for x in errors), flush=True)
    captured = {key: tuple(t.cpu() for t in value) for key, value in captured.items()}
    torch.save(captured, args.output_dir / "video_prefill.sample.pt")
    outputs = [f"{kind}_{i}" for kind in ("key", "value") for i in range(policy.model.mot.num_layers)]
    export_external(module, tuple(t.cuda() for t in captured["inputs"]),
                    args.output_dir / "video_prefill.onnx", VIDEO_INPUTS, outputs)
    manifest = dict(checkpoint=str(options.checkpoint_file), torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(), inputs=VIDEO_INPUTS, outputs=outputs,
                    shapes=[list(t.shape) for t in captured["inputs"]], adaptation_errors=errors)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build(args, name="video_prefill"):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(args.output_dir / f"{name}.onnx")):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TRT build failed")
    (args.output_dir / f"{name}.engine").write_bytes(memoryview(plan))


def compare(actual, expected):
    a, b = torch.as_tensor(actual).float().cpu(), torch.as_tensor(expected).float().cpu()
    if not torch.isfinite(a).all():
        raise RuntimeError("Non-finite TRT/adapter output")
    return dict(relative_l2=float((a-b).norm() / b.norm().clamp_min(1e-8)),
                max_abs=float((a-b).abs().max()))


def measure(call, warmup, iterations):
    for _ in range(warmup):
        call()
    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = call()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return output, dict(mean_ms=float(np.mean(times)), p50_ms=float(np.median(times)),
                        p95_ms=float(np.quantile(times, .95)))


def verify(args, server_args):
    policy, observation, options = load_policy(server_args)
    policy.seed = 42
    prior = np.asarray(policy.predict(observation)["actions"], dtype=np.float32)
    policy.seed = 43
    weights = np.ones(len(prior), dtype=np.float32)
    # Match the latest rollout's typical frozen/ramp layout, not just bootstrap.
    weights[:16] = 0
    weights[16:28] = -np.expm1(-np.arange(12, dtype=np.float32)/12) / -np.expm1(-1.)
    def predict():
        return np.asarray(policy.predict(observation, action_prior=prior,
            action_update_weights=weights, rtc_mode="guided", rtc_max_guidance_weight=10)["actions"])

    expected, native_time = measure(predict, args.warmup, args.iterations)
    sample = torch.load(args.output_dir / "video_prefill.sample.pt", weights_only=True)
    install_video_prefill(policy, args.output_dir)
    # The installed callable owns the real engine. Capture its K/V using the
    # original recorded inputs without creating a second 10 GB weight copy.
    inputs = [x.cuda() for x in sample["inputs"]]
    keys, values = policy.model.mot.prefill_video_cache_tensor(
        video_tokens=inputs[0], video_freqs=torch.complex(inputs[1], inputs[2]),
        video_t_mod=inputs[3], video_context=inputs[4], video_context_mask=inputs[5],
        video_attention_mask=inputs[6],
    )
    kv_errors = [compare(a, b) for a, b in zip(keys + values, sample["expected"])]
    actual, trt_time = measure(predict, args.warmup, args.iterations)
    groups = {"right_arm": slice(0, 7), "right_gripper": slice(7, 8),
              "left_arm": slice(8, 15), "left_gripper": slice(15, 16)}
    errors = {name: compare(actual[16:, indices], expected[16:, indices]) for name, indices in groups.items()}
    full_errors = {name: compare(actual[:, indices], expected[:, indices]) for name, indices in groups.items()}
    report = dict(native=native_time, trt=trt_time, errors=errors, kv_errors=kv_errors,
                  full_chunk_errors=full_errors, action_window_start=16,
                  passed=all(item["relative_l2"] <= .02 for item in errors.values()),
                  steps=policy.steps, seed=policy.seed, rtc_mode="guided", max_guidance_weight=10,
                  timing_scope="policy.predict, recorded observation, no transport/actuator",
                  parameter_grads_absent=all(p.grad is None for p in policy.model.parameters()))
    np.savez(args.output_dir / "guided_comparison.npz", expected=expected, actual=actual, prior=prior, weights=weights)
    (args.output_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise RuntimeError("Guided qpos group relative L2 exceeds 2%; keep the native configuration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "build", "verify"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    args, server_args = parser.parse_known_args()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "build":
        build(args)
    elif args.stage == "export":
        export(args, server_args)
    else:
        verify(args, server_args)


if __name__ == "__main__":
    main()
