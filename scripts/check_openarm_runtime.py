"""Offline GPU/socket smoke test with a recorded sample. No Dora or robot control."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np


def write_ring(path, fields):
    """Write one shared-memory slot holding ``fields``; return its wire description."""
    payload, described = bytearray(), []
    for name, array in fields.items():
        described.append({"name": name, "dtype": array.dtype.str, "shape": list(array.shape),
                          "offset": len(payload)})
        payload.extend(array.tobytes())
    Path(path).write_bytes(payload)
    store = {"path": str(path), "ring_size": len(payload), "slot_count": 1,
             "slot_size": len(payload), "slot": 0, "payload_size": len(payload)}
    return store, described


def build_request(store, fields, prompt, sequence, *, reset=False, prior=None, frozen=0):
    """One protocol 3 request for the current frame; ``prior`` continues a running trajectory."""
    value = {"id": str(sequence), "reset": reset,
             "obs": {"prompt": prompt, "history": {"dt_ns": [0]},
                     "arrays": {"store": {**store, "sequence": sequence}, "fields": fields}}}
    if prior is not None:
        value["prior"] = {"actions": prior, "frozen": frozen}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--text-cache-dir", type=Path, required=True)
    parser.add_argument("--trt-engine-dir", type=Path)
    parser.add_argument("--trt-action", choices=("none", "forward", "guided"), default="none")
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--rtc", action="store_true", help="Also verify a simulated executor handoff")
    parser.add_argument("--rtc-mode", choices=("inpaint", "clean", "guided"), default="inpaint")
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=10.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    with np.load(args.sample, allow_pickle=False) as sample:
        fields = {"position": sample["state"].astype(np.float32)[None]}
        prompt = str(sample["prompt"].item())
        for key in ("head_left", "wrist_left", "wrist_right"):
            fields["camera_" + key] = sample[key][None].copy()
    with tempfile.TemporaryDirectory(prefix="fastwam-socket-") as temp:
        temp = Path(temp)
        store, described = write_ring(temp / "ring", fields)
        address = str(temp / "policy.socket")
        command = [sys.executable, str(root / "open_eval/policy_server.py"),
                   "--run-dir", str(args.run_dir), "--checkpoint", str(args.checkpoint),
                   "--model-base-path", str(args.model_base_path), "--text-cache-dir", str(args.text_cache_dir),
                   "--socket-path", address, "--local-server", "--seed", "42",
                   "--torch-num-threads", str(args.torch_num_threads),
                   "--warmup-steps", "4", "--warmup-sample", str(args.sample)]
        if args.trt_engine_dir is not None:
            command += ["--trt-engine-dir", str(args.trt_engine_dir), "--trt-action", args.trt_action]
        if args.rtc:
            command += ["--rtc-source", "executor", "--rtc-mode", args.rtc_mode,
                        "--rtc-max-guidance-weight", str(args.rtc_max_guidance_weight)]
        with (args.output_dir / "server.log").open("w") as log:
            process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 600
                while not Path(address).exists():
                    if process.poll() is not None:
                        raise RuntimeError(f"Server exited {process.returncode}; see {args.output_dir / 'server.log'}")
                    if time.monotonic() > deadline:
                        raise TimeoutError("Server did not become ready within 600s")
                    time.sleep(0.5)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(120)
                    client.connect(address)
                    with client.makefile("rw") as io:
                        def request(value):
                            io.write(json.dumps(value) + "\n")
                            io.flush()
                            response = json.loads(io.readline())
                            if "error" in response:
                                raise RuntimeError(response["error"])
                            return response

                        ready = request({"ping": True})
                        card = ready["card"]
                        assert ready["ready"] and ready["protocol"] == card["protocol"] == 3
                        assert card["action"] == {"horizon": 32, "hz": 30, "origin_lag": 0.0}
                        assert card["capabilities"]["prior"] == args.rtc
                        responses = []
                        def infer(sequence, **options):
                            result = request(build_request(store, described, prompt, sequence, **options))
                            assert result["id"] == str(sequence) and sequence in result["released"]
                            values = np.asarray(result["actions"])
                            assert values.shape == (32, 16) and np.isfinite(values).all()
                            responses.append(result)
                            return result

                        first = infer(1, reset=True)
                        repeat = infer(2, reset=True)
                        difference = float(np.max(np.abs(np.asarray(first["actions"]) - repeat["actions"])))
                        rtc_error = None
                        if args.rtc:
                            # Continue the trajectory just predicted: same origin, three rows executed.
                            frozen = 3
                            timed = infer(3, prior=repeat["actions"], frozen=frozen)
                            assert timed["debug"]["log"]["rtc"] == {
                                "enabled": True, "used": True, "mode": args.rtc_mode,
                                "max_guidance_weight": args.rtc_max_guidance_weight, "frozen_steps": frozen}
                            # The frozen prefix must decode back to the prior.
                            rtc_error = float(np.max(np.abs(np.asarray(timed["actions"])[:frozen] -
                                                           np.asarray(repeat["actions"])[:frozen])))
                            if args.rtc_mode != "guided":
                                assert rtc_error < 1e-5, rtc_error
                        fresh = infer(4, reset=True)
                        assert not fresh["debug"]["log"]["rtc"]["used"]
                        report = {"checkpoint": str(args.checkpoint), "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                                  "action_shape": [32, 16], "repeat_max_abs_diff": difference,
                                  "policy_ms": [r["debug"]["timing"]["policy_ms"] for r in responses],
                                  "rtc": args.rtc, "rtc_mode": args.rtc_mode if args.rtc else None,
                                  "rtc_frozen_max_abs_diff": rtc_error,
                                  "ping": True, "shm_release": True, "reset": True,
                                  "robot_connected": False}
                        (args.output_dir / "responses.json").write_text(json.dumps(responses) + "\n")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            if process.returncode not in (0, -signal.SIGINT):
                raise RuntimeError(f"Server shutdown failed with exit code {process.returncode}")
            report.update(passed=True, server_exit_code=process.returncode)
            (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
