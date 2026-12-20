"""Serve trained FastWAM on the OpenArm policy socket (protocol 4)."""

import argparse
import json
import logging
import math
import os
from pathlib import Path
import sys

import numpy as np

# Support the workspace launcher's `python open_eval/policy_server.py` invocation.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from openarm_policy_runtime import (
    ActionSpec,
    Backend,
    ImagesSpec,
    ModelCard,
    ModelSession,
    ObservationSpec,
    Param,
    Prediction,
    StateSpec,
    serve,
)
from open_eval.rtc import ExecutionRTC


def inspect_run(run_dir, checkpoint, text_cache_dir=None):
    """Read sidecars only; --dry-run must not load Torch or checkpoint tensors."""
    import yaml

    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    json.loads((run_dir / "dataset_stats.json").read_text())
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    train = config["data"]["train"]
    processor = train["processor"]
    cameras = processor["shape_meta"]["images"]
    if [m["key"] for m in cameras] != ["head_left", "wrist_left", "wrist_right"]:
        raise ValueError("Expected head_left/wrist_left/wrist_right in the trained mosaic order")
    if processor["action_output_dim"] != 16 or processor["proprio_output_dim"] != 16:
        raise ValueError("This OpenArm backend requires 16D joint action and state")
    cache = Path(text_cache_dir or train["text_embedding_cache_dir"])
    if not cache.is_dir():
        raise FileNotFoundError(f"Missing text embedding cache: {cache}; set --text-cache-dir")
    return {"run_dir": str(run_dir), "checkpoint": str(checkpoint),
            "camera_keys": [m["key"] for m in cameras], "action_horizon": train["num_frames"] - 1,
            "text_cache_dir": str(cache), "fps": 30}


# One state or action row: right arm 7 joints and gripper, then the left.
PARTS = {"right": 8, "left": 8}


class FastWAMBackend(Backend):
    def __init__(self, policy, *, warmup_sample=None, warmup_steps=0, rtc=None,
                 rtc_mode="inpaint", rtc_max_guidance_weight=10.0, checkpoint=None,
                 action_hz=30.0):
        self.policy = policy
        self.camera_shapes = {
            "camera_" + meta["key"]: tuple(meta["raw_shape"][1:]) + (3,)
            for meta in policy.processor.shape_meta["images"]
        }
        self.camera_fields = tuple(self.camera_shapes)
        self.action_horizon = int(policy.cfg.data.train.num_frames) - 1
        self.warmup_sample, self.warmup_steps = warmup_sample, warmup_steps
        self.rtc = rtc
        self.rtc_mode = rtc_mode
        self.rtc_max_guidance_weight = rtc_max_guidance_weight
        self.steps = int(policy.steps)
        params = (Param("denoising_steps", "int", self.steps, min=1),)
        if rtc is not None:
            params += (
                Param("rtc_ramp_steps", "int", int(rtc.ramp_steps), min=0),
                Param("rtc_ramp_rate", "float", float(rtc.ramp_rate), min=0),
            )
        self.card = ModelCard(
            name="fastwam",
            # This checkpoint reads the current frame and the current joint positions only.
            observation=ObservationSpec(
                state=StateSpec(parts=PARTS, fields=("qpos",)),
                images=ImagesSpec(cameras=self.camera_fields),
            ),
            action=ActionSpec(parts=PARTS, fields=("qpos",), hz=action_hz, horizon=self.action_horizon),
            checkpoint=None if checkpoint is None else str(checkpoint),
            params=params,
            # With executor RTC the caller sends the running trajectory as the prior.
            prior=rtc is not None,
        )

    def rtc_inputs(self, prior, weights):
        return dict(action_prior=prior, action_update_weights=weights, rtc_mode=self.rtc_mode,
                    rtc_max_guidance_weight=self.rtc_max_guidance_weight)

    def warmup(self):
        if not self.warmup_steps:
            return
        with np.load(self.warmup_sample, allow_pickle=False) as sample:
            observation = {name: sample[name].copy() for name in sample.files}
        rtc_inputs = {}
        for index in range(self.warmup_steps):
            result = self.policy.predict(observation, **rtc_inputs)
            if self.rtc is not None and index == 0:
                # Warm the constrained sampler too; none of these actions are published.
                rtc_inputs = self.rtc_inputs(
                    np.asarray(result["actions"], dtype=np.float32),
                    np.linspace(0, 1, self.action_horizon, dtype=np.float32),
                )

    def predict(self, observation):
        state = observation.state["qpos"][-1]
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("OpenArm requires 16 finite state values, right 7+1 then left 7+1")
        model_obs = {"state": state, "prompt": observation.prompt}
        for field, shape in self.camera_shapes.items():
            camera = observation.images[field][-1]
            if camera.shape != shape or camera.dtype != np.uint8:
                raise ValueError(f"{field}: expected original-resolution RGB uint8 {shape}, got {camera.shape}")
            model_obs[field.removeprefix("camera_")] = camera
        self.policy.steps = int(observation.params.get("denoising_steps", self.steps))
        rtc_inputs = {}
        if self.rtc is not None:
            prior, weights = self.rtc.prepare(observation.prior, observation.params)
            if prior is not None:
                rtc_inputs = self.rtc_inputs(prior, weights)
        result = self.policy.predict(model_obs, **rtc_inputs)
        positions = np.asarray(result["actions"], dtype=np.float32)
        if positions.shape != (self.action_horizon, 16) or not np.isfinite(positions).all():
            raise ValueError(f"Expected finite absolute actions [{self.action_horizon},16], got {positions.shape}")
        # decode_actions already undoes z-score normalization and rebases arm joints.
        return Prediction(
            {"qpos": positions},
            log={"fastwam_predict_ms": result["latency_ms"],
                 "denoising_steps": self.policy.steps,
                 "rtc": {"enabled": self.rtc is not None, "used": bool(rtc_inputs),
                         "mode": self.rtc_mode,
                         "max_guidance_weight": self.rtc_max_guidance_weight,
                         "frozen_steps": observation.prior.frozen if rtc_inputs else 0}},
        )

    def close(self):
        self.policy = None


def create_backend(args):
    # Model/environment stay private to this process; no dependency installation.
    if args.model_base_path is not None:
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    import torch
    from scripts.serve_openarm import OpenArmPolicy

    torch.set_num_threads(args.torch_num_threads)
    policy = OpenArmPolicy(
        args.run_dir, args.checkpoint_file, steps=args.denoising_steps, device=args.device,
        text_cache_dir=args.text_cache_dir, compile_action_infer=args.compile_action_infer,
        seed=args.seed,
    )
    if args.trt_engine_dir is not None:
        from open_eval.trt import install_video_prefill

        install_video_prefill(policy, args.trt_engine_dir)
        if args.trt_action != "none":
            from open_eval.trt_action import install_action_engines

            install_action_engines(policy, args.trt_engine_dir, guided=args.trt_action == "guided")
            logging.info("Action TRT mode: %s", args.trt_action)
    logging.info("Loaded FastWAM step %s on %s", policy.checkpoint_step, args.device)
    rtc = ExecutionRTC(
        int(policy.cfg.data.train.num_frames) - 1,
        ramp_steps=args.rtc_ramp_steps, ramp_rate=args.rtc_ramp_rate,
    ) if args.rtc_source == "executor" else None
    return FastWAMBackend(policy, warmup_sample=args.warmup_sample,
                          warmup_steps=args.warmup_steps, rtc=rtc, rtc_mode=args.rtc_mode,
                          rtc_max_guidance_weight=args.rtc_max_guidance_weight,
                          checkpoint=args.checkpoint_file, action_hz=args.action_hz)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-file", "--checkpoint", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path)
    parser.add_argument("--text-cache-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--socket-path", default="/dev/shm/fastwam-policy.socket")
    parser.add_argument("--local-server", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--action-hz", type=float, default=30.0,
                        help="Rate of the action rows the checkpoint was trained to predict")
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--compile-action-infer", action="store_true")
    parser.add_argument("--trt-engine-dir", type=Path,
                        help="TRT engine directory; video prefill by default, action engines are opt-in")
    parser.add_argument("--trt-action", choices=("none", "forward", "guided"), default="none",
                        help="Optional action forward TRT, or forward plus full input VJP for guided RTC")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-sample", type=Path, help="Recorded RGB/state/prompt NPZ, never executed")
    parser.add_argument("--rtc-source", choices=("none", "executor"), default="none")
    parser.add_argument("--rtc-mode", choices=("inpaint", "clean", "guided"), default="inpaint",
                        help="inpaint: noisy-prior projection; clean: weighted velocity; guided: action-input VJP")
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=10.0,
                        help="Guided RTC correction cap; 0 disables guidance (default: 10)")
    parser.add_argument("--rtc-ramp-steps", type=int, default=6)
    parser.add_argument("--rtc-ramp-rate", type=float, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.trt_action != "none" and (args.trt_engine_dir is None or args.compile_action_infer):
        parser.error("trt-action requires trt-engine-dir and compile-action-infer=False")
    if args.trt_action == "forward" and args.rtc_source == "executor" and args.rtc_mode == "guided":
        parser.error("guided RTC requires trt-action=guided, not the forward-only engine")
    if args.denoising_steps <= 0 or args.torch_num_threads <= 0:
        parser.error("denoising-steps and torch-num-threads must be positive")
    if args.warmup_steps < 0 or (args.warmup_steps and args.warmup_sample is None):
        parser.error("positive warmup-steps requires --warmup-sample")
    if not math.isfinite(args.rtc_max_guidance_weight) or args.rtc_max_guidance_weight < 0:
        parser.error("rtc-max-guidance-weight must be finite and nonnegative")
    if args.rtc_mode == "guided" and args.compile_action_infer:
        parser.error("guided RTC requires compile-action-infer disabled")
    if args.rtc_ramp_steps < 0 or not math.isfinite(args.rtc_ramp_rate) or args.rtc_ramp_rate < 0:
        parser.error("RTC ramp steps and rate must be finite and nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    contract = inspect_run(args.run_dir, args.checkpoint_file, args.text_cache_dir)
    logging.info("Inference contract: %s", json.dumps(contract))
    if args.dry_run:
        print(json.dumps({**contract, "device": args.device}, indent=2))
        return
    backend = create_backend(args)
    try:
        backend.warmup()
        serve(args.socket_path, lambda: ModelSession(backend), listen=args.local_server)
    finally:
        backend.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.info("FastWAM server stopped")
