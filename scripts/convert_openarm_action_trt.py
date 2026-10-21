"""Build action forward and complete guided-VJP TRT engines, offline only."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from fastwam.openarm import encode_actions
from open_eval.trt import Engine, export_ops, install_video_prefill
from open_eval.trt_action import ActionForward, ActionVJP, action_inputs, input_names, trace_vjp
from scripts.convert_openarm_trt import build, compare, export_external, load_policy, measure


def rtc_weights(horizon):
    weights = np.ones(horizon, dtype=np.float32)
    weights[:16] = 0
    weights[16:28] = -np.expm1(-np.arange(12, dtype=np.float32)/12) / -np.expm1(-1.)
    return weights


def export(args, server_args):
    print("Loading native policy", flush=True)
    policy, observation, options = load_policy(server_args)
    policy.seed = 42
    prior = np.asarray(policy.predict(observation)["actions"], dtype=np.float32)
    policy.seed = 43
    weights = rtc_weights(len(prior))
    saved = []
    native = policy.model._denoise_action_with_video_cache
    index = 0

    def capture(**kwargs):
        nonlocal index
        output = native(**kwargs)
        if index in {0, policy.steps // 2, policy.steps - 1}:
            saved.append({k: [v.detach().clone() for v in value] if isinstance(value, list)
                          else value.detach().clone() for k, value in kwargs.items()})
        index += 1
        return output

    policy.model._denoise_action_with_video_cache = capture
    policy.predict(observation, action_prior=prior, action_update_weights=weights, rtc_mode="guided")
    policy.model._denoise_action_with_video_cache = native
    prior = encode_actions(prior, observation["state"], policy.processor).cuda()[None]
    weights = torch.from_numpy(weights).cuda().reshape(1, -1, 1)
    examples = []
    for kwargs in saved:
        sigma = (kwargs["timestep_action"].float() / policy.model.infer_action_scheduler.num_train_timesteps).reshape(())
        with torch.enable_grad():
            x = kwargs["latents_action"].float().requires_grad_(True)
            velocity = native(**dict(kwargs, latents_action=x.to(kwargs["latents_action"].dtype)))
            clean = x - sigma * velocity.float()
            correction, = torch.autograd.grad(clean, x, ((prior-clean)*(1-weights)).detach())
        examples.append(dict(inputs=action_inputs(policy.model.action_expert, kwargs),
                             guided_inputs=(prior, weights, sigma), expected=(velocity.detach(), correction)))
    module = ActionForward(policy.model.mot).eval()
    manifest = dict(checkpoint=str(options.checkpoint_file), gpu=torch.cuda.get_device_name(), components={})
    for component in args.components:
        name = "action_" + component
        inputs = examples[0]["inputs"]
        names, outputs = input_names(policy.model.mot.num_layers), ["velocity"]
        if component == "guided":
            inputs = examples[0]["guided_inputs"] + inputs
            names = ["prior", "weights", "sigma", *names]
            outputs.append("correction")
            print("Tracing full forward/VJP graph", flush=True)
            graph = trace_vjp(ActionVJP(module), inputs)
        else:
            graph = module
        errors = []
        with torch.no_grad(), export_ops():
            for example in examples:
                tensors = example["inputs"]
                if component == "guided":
                    tensors = example["guided_inputs"] + tensors
                actual = graph(*tensors)
                actual = actual if isinstance(actual, tuple) else (actual,)
                errors.append([compare(a, b) for a, b in zip(actual, example["expected"])])
        print(name, "adaptation errors", errors, flush=True)
        export_external(graph, inputs, args.output_dir / f"{name}.onnx", names, outputs)
        manifest["components"][name] = dict(inputs=names, outputs=outputs, adaptation_errors=errors)
        print("Exported", name, flush=True)
    examples = [{key: tuple(v.detach().cpu() for v in values) for key, values in x.items()} for x in examples]
    torch.save(examples, args.output_dir / "action.samples.pt")
    (args.output_dir / "action.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify(args, server_args):
    from open_eval.trt_action import install_action_engines

    # Test individual early/mid/late denoising steps before loading full policy.
    manifest = json.loads((args.output_dir / "action.manifest.json").read_text())
    examples = torch.load(args.output_dir / "action.samples.pt", weights_only=True)
    component_report = {}
    for component in args.components:
        name = "action_" + component
        entry = manifest["components"][name]
        engine = Engine(args.output_dir / f"{name}.engine")
        errors = []
        for example in examples:
            inputs = example["inputs"]
            if component == "guided":
                inputs = example["guided_inputs"] + inputs
            actual = engine(dict(zip(entry["inputs"], (x.cuda() for x in inputs))))
            errors.append({key: compare(actual[key], expected) for key, expected in zip(entry["outputs"], example["expected"])})
        component_report[name] = errors
        del actual, engine
        torch.cuda.empty_cache()
    print("Component errors", json.dumps(component_report), flush=True)
    policy, observation, _ = load_policy(server_args)
    policy.seed = 42
    prior = np.asarray(policy.predict(observation)["actions"], dtype=np.float32)
    policy.seed = 43
    weights = rtc_weights(len(prior))
    modes = ["ordinary", "inpaint", "clean"] + (["guided"] if "guided" in args.components else [])
    def predict(mode):
        kwargs = {} if mode == "ordinary" else dict(action_prior=prior, action_update_weights=weights, rtc_mode=mode)
        return np.asarray(policy.predict(observation, **kwargs)["actions"], dtype=np.float32)
    expected, baseline = {}, {}
    for mode in modes:
        expected[mode], baseline[mode] = measure(lambda: predict(mode), args.warmup, args.iterations)
    install_video_prefill(policy, args.output_dir)
    install_action_engines(policy, args.output_dir, guided="guided" in args.components)
    groups = {"right_arm": slice(0, 7), "right_gripper": slice(7, 8),
              "left_arm": slice(8, 15), "left_gripper": slice(15, 16)}
    report = dict(components=component_report, modes={}, passed=True)
    arrays = dict(prior=prior, weights=weights)
    for mode in modes:
        actual, timing = measure(lambda: predict(mode), args.warmup, args.iterations)
        start = 0 if mode == "ordinary" else 16
        errors = {key: compare(actual[start:, indices], expected[mode][start:, indices]) for key, indices in groups.items()}
        passed = all(error["relative_l2"] <= .02 for error in errors.values())
        report["modes"][mode] = dict(native=baseline[mode], trt=timing, errors=errors,
                                     frozen_prefix_max_abs=float(np.abs(actual[:16] - prior[:16]).max()) if mode != "ordinary" else None,
                                     action_window_start=start, passed=passed)
        report["passed"] &= passed
        arrays[mode + "_native"], arrays[mode + "_trt"] = expected[mode], actual
        print(mode, json.dumps(report["modes"][mode]), flush=True)
    report.update(denoising_steps=policy.steps, seed=policy.seed, torch_threads=torch.get_num_threads(),
                  scope="recorded policy.predict; no transport/actuator", vae="PyTorch")
    np.savez(args.output_dir / "action_comparison.npz", **arrays)
    (args.output_dir / "action.verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("Action group relative L2 exceeds 2%; do not enable this engine yet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "build", "verify"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--components", nargs="+", choices=("forward", "guided"), default=["forward", "guided"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    args, server_args = parser.parse_known_args()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "build":
        for component in args.components:
            print("Building", component, flush=True)
            build(args, "action_" + component)
    elif args.stage == "export":
        export(args, server_args)
    else:
        verify(args, server_args)


if __name__ == "__main__":
    main()
