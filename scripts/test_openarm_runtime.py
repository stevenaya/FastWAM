"""CPU contract tests against the OpenArm runtime (protocol 3) and the real policy node."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openarm_policy_runtime import ModelSession, Observation, serve_connection
from openarm_policy_runtime.logging import json_default
from open_eval.policy_server import FastWAMBackend, parse_args
from open_eval.rtc import ExecutionRTC
from scripts.check_openarm_runtime import build_request, write_ring

try:  # The workspace policy node; its tests are skipped where it is not importable.
    import pyarrow as pa
    from dora_openarm_local_policy_server import protocol
    from dora_openarm_local_policy_server.config import Config
    from dora_openarm_local_policy_server.session import Session
    from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter
except ImportError:
    Session = None

CAMERAS = ("head_left", "wrist_left", "wrist_right")
STEP, MS = 33_333_333, 1_000_000
T0 = 1_800_000_000_000_000_000


class FakePolicy:
    def __init__(self):
        self.processor = SimpleNamespace(shape_meta={"images": [
            {"key": key, "raw_shape": [3, 2, 3]} for key in CAMERAS
        ]})
        self.cfg = SimpleNamespace(data=SimpleNamespace(train=SimpleNamespace(num_frames=33)))
        self.steps = 10
        self.observations, self.priors, self.used_steps = [], [], []

    def predict(self, obs, **rtc):
        self.observations.append(obs)
        self.priors.append(rtc)
        self.used_steps.append(self.steps)
        actions = obs["state"] + np.arange(32, dtype=np.float32)[:, None] * 0.001
        return {"actions": actions.tolist(), "fps": 30, "checkpoint_step": 100000, "latency_ms": 1.0}


def observation(**extra):
    """Two history rows, oldest first; the model must read the last one."""
    return Observation(
        qpos=np.stack([np.full(16, 0.1), np.full(16, 0.2)]).astype(np.float32),
        cameras={"camera_" + key: np.stack([np.zeros((2, 3, 3), np.uint8),
                                            np.full((2, 3, 3), i + 1, np.uint8)])
                 for i, key in enumerate(CAMERAS)},
        prompt="task", history_dt_ns=(-STEP, 0), **extra,
    )


class Duplex(io.StringIO):
    def __init__(self, requests):
        super().__init__("".join(json.dumps(request) + "\n" for request in requests))
        self.responses = []

    def write(self, value):
        self.responses.append(json.loads(value))


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.policy = FakePolicy()
        self.backend = FastWAMBackend(self.policy, checkpoint="/run/weights.pt")

    def rtc_backend(self, **options):
        return FastWAMBackend(self.policy, rtc=ExecutionRTC(32, **options))

    def test_current_frame_full_absolute_actions_and_steps(self):
        result = self.backend.predict(observation(params={"denoising_steps": 4}))
        seen = self.policy.observations[0]
        self.assertEqual(list(seen), ["state", "prompt", "head_left", "wrist_left", "wrist_right"])
        np.testing.assert_array_equal(seen["state"], np.full(16, 0.2, np.float32))
        np.testing.assert_array_equal(seen["wrist_right"], np.full((2, 3, 3), 3, np.uint8))
        self.assertEqual(result.actions.shape, (32, 16))
        self.assertIsNone(result.dt_ns)
        self.assertEqual(result.log["denoising_steps"], 4)
        self.assertEqual(self.policy.priors, [{}])
        # A request that does not name the setting uses the configured value again.
        self.backend.predict(observation())
        self.assertEqual(self.policy.used_steps, [4, 10])

    def test_card(self):
        card = ModelSession(self.backend).card
        self.assertEqual(card["name"], "fastwam")
        self.assertEqual(card["checkpoint"], "/run/weights.pt")
        self.assertEqual(card["action"], {"horizon": 32, "hz": 30, "origin_lag": 0.0})
        self.assertEqual(card["observation"]["cameras"], ["camera_" + key for key in CAMERAS])
        self.assertEqual(card["observation"]["history_delta_indices"], [0])
        self.assertFalse(card["observation"]["timestamp"])
        self.assertEqual(card["capabilities"], {"stop_and_go": True, "prior": False})
        self.assertEqual([param["name"] for param in card["params"]], ["denoising_steps"])
        card = ModelSession(self.rtc_backend(ramp_steps=12, ramp_rate=1)).card
        self.assertTrue(card["capabilities"]["prior"])
        self.assertEqual({param["name"]: param["default"] for param in card["params"]},
                         {"denoising_steps": 10, "rtc_ramp_steps": 12, "rtc_ramp_rate": 1.0})

    def test_invalid_inputs_fail_before_model(self):
        with self.assertRaises(KeyError):
            self.backend.predict(Observation(np.zeros((1, 16), np.float32), {}, "task", (0,)))
        wrong = observation()
        wrong.cameras["camera_head_left"] = np.zeros((2, 4, 4, 3), np.uint8)
        with self.assertRaises(ValueError):
            self.backend.predict(wrong)
        wrong = observation()
        wrong.qpos[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.backend.predict(wrong)
        self.assertEqual(self.policy.observations, [])

    def test_prior_becomes_targets_and_update_weights(self):
        backend = self.rtc_backend(ramp_steps=3, ramp_rate=0)
        prior = np.repeat(np.arange(32, dtype=np.float32)[:, None], 16, axis=1)
        result = backend.predict(observation(prior=prior, frozen=2))
        passed = self.policy.priors[-1]
        np.testing.assert_array_equal(passed["action_prior"], prior)
        # Exactly two rows are frozen: the ramp's zero point is the last of them.
        np.testing.assert_allclose(passed["action_update_weights"][:6], [0, 0, 1/3, 2/3, 1, 1])
        self.assertEqual((passed["rtc_mode"], passed["rtc_max_guidance_weight"]), ("inpaint", 10.0))
        self.assertEqual(result.log["rtc"]["frozen_steps"], 2)
        self.assertTrue(result.log["rtc"]["used"])

    def test_ramp_settings_per_request_and_exponential_shape(self):
        rtc = ExecutionRTC(32, ramp_steps=6, ramp_rate=5)
        prior = np.zeros((32, 16), np.float32)
        _, weights = rtc.prepare(prior, 4, {})
        self.assertEqual(np.count_nonzero(weights == 0), 4)
        self.assertTrue((np.diff(weights[3:10]) >= 0).all() and weights[9] == 1)
        linear = np.arange(6) / 6
        self.assertTrue((weights[3:9][1:] > linear[1:]).all())  # Rate 5 rises faster than linear.
        _, weights = rtc.prepare(prior, 4, {"rtc_ramp_steps": 0})
        np.testing.assert_array_equal(weights, [0] * 4 + [1] * 28)
        _, weights = rtc.prepare(prior, 0, {"rtc_ramp_steps": 2, "rtc_ramp_rate": 0})
        np.testing.assert_array_equal(weights[:3], [0, 0.5, 1])  # Nothing frozen: start on the prior.
        _, weights = rtc.prepare(prior, 31, {})
        np.testing.assert_array_equal(weights[:30], np.zeros(30))
        self.assertEqual(weights[30], 0)

    def test_short_prior_holds_its_last_row_and_bad_priors_are_refused(self):
        rtc = ExecutionRTC(32)
        short = np.repeat(np.arange(5, dtype=np.float32)[:, None], 16, axis=1)
        targets, _ = rtc.prepare(short, 2, {})
        np.testing.assert_array_equal(targets[:, 0], [0, 1, 2, 3] + [4] * 28)
        for prior, frozen in ((np.zeros((32, 16)), 32), (np.zeros((32, 14)), 2), (np.zeros((0, 16)), 0)):
            with self.assertRaises(ValueError):
                rtc.prepare(prior, frozen, {})
        self.assertEqual(rtc.prepare(None, 0, {}), (None, None))

    def test_no_prior_constrains_nothing(self):
        backend = self.rtc_backend()
        result = backend.predict(observation())
        self.assertEqual(self.policy.priors, [{}])
        self.assertEqual(result.log["rtc"], {"enabled": True, "used": False, "mode": "inpaint",
                                             "max_guidance_weight": 10.0, "frozen_steps": 0})

    def test_warmup_exercises_the_constrained_sampler(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.npz"
            np.savez(path, state=np.full(16, 0.2, np.float32), prompt="task")
            backend = FastWAMBackend(self.policy, warmup_steps=2, warmup_sample=path,
                                      rtc=ExecutionRTC(32), rtc_mode="guided",
                                      rtc_max_guidance_weight=3.)
            backend.warmup()
        self.assertEqual(len(self.policy.observations), 2)
        self.assertEqual(self.policy.priors[0], {})
        self.assertEqual(self.policy.priors[1]["action_prior"].shape, (32, 16))
        self.assertEqual(self.policy.priors[1]["rtc_mode"], "guided")
        self.assertEqual(self.policy.priors[1]["rtc_max_guidance_weight"], 3.)
        np.testing.assert_array_equal(
            self.policy.priors[1]["action_update_weights"], np.linspace(0, 1, 32, dtype=np.float32)
        )

    def test_socket_loop_with_the_smoke_check_requests(self):
        """The offline GPU check's request builder is valid protocol 3 for this backend."""
        backend = self.rtc_backend()
        session = ModelSession(backend)
        self.addCleanup(session.close)
        single = observation()
        fields = {"position": single.qpos[-1:], **{k: v[-1:] for k, v in single.cameras.items()}}
        with tempfile.TemporaryDirectory() as temp:
            store, described = write_ring(Path(temp) / "ring", fields)
            first = build_request(store, described, "task", 8, reset=True)
            prior = (np.full((32, 16), 0.2, np.float32) + 0.5).tolist()
            stream = Duplex([{"ping": True}, first,
                             build_request(store, described, "task", 9, prior=prior, frozen=3),
                             {**build_request(store, described, "task", 10), "restart_execution": True}])
            serve_connection(stream, session)
        ready, result, timed, refused = stream.responses
        self.assertTrue(ready["ready"])
        self.assertEqual((ready["protocol"], ready["card"]["protocol"]), (3, 3))
        self.assertEqual(set(result), {"id", "actions", "released", "debug"})
        self.assertEqual((result["id"], result["released"]), ("8", [8]))
        np.testing.assert_allclose(result["actions"], backend.predict(observation()).actions)
        self.assertEqual(result["debug"]["log"]["rtc"]["used"], False)
        self.assertEqual(timed["debug"]["log"]["rtc"]["frozen_steps"], 3)
        self.assertIn("fastwam_predict_ms", timed["debug"]["timing"])
        # A key the protocol does not know is an error, and the input is still released.
        self.assertIn("restart_execution", refused["error"])
        self.assertEqual((refused["id"], refused["released"]), ("10", [10]))

    def test_cli_rejects_invalid_and_removed_options(self):
        required = ["--run-dir", "/tmp/run", "--checkpoint", "/tmp/step.pt"]
        guided = parse_args([*required, "--rtc-mode", "guided", "--rtc-max-guidance-weight", "3"])
        self.assertEqual((guided.rtc_mode, guided.rtc_max_guidance_weight), ("guided", 3.))
        forward = parse_args([*required, "--trt-engine-dir", "/tmp/engines", "--trt-action", "forward"])
        self.assertEqual(forward.trt_action, "forward")
        executor = parse_args([*required, "--rtc-source", "executor", "--rtc-ramp-steps", "12",
                               "--rtc-ramp-rate", "1"])
        self.assertEqual((executor.rtc_ramp_steps, executor.rtc_ramp_rate), (12, 1.0))
        for extra in (["--denoising-steps", "0"], ["--warmup-steps", "1"],
                      ["--rtc-ramp-steps", "-1"], ["--rtc-ramp-rate", "nan"],
                      ["--rtc-max-guidance-weight", "-1"], ["--rtc-max-guidance-weight", "nan"],
                      ["--rtc-mode", "guided", "--compile-action-infer"],
                      ["--trt-action", "forward"],
                      ["--trt-engine-dir", "/tmp/engines", "--trt-action", "guided", "--compile-action-infer"],
                      ["--trt-engine-dir", "/tmp/engines", "--trt-action", "forward",
                       "--rtc-source", "executor", "--rtc-mode", "guided"],
                      # Execution settings belong to the policy node, not to the model.
                      ["--action-window-size", "0"], ["--arrow-memory-map"],
                      ["--transport", "dora"], ["--time-align-actions"],
                      ["--rtc-margin-ms", "10"], ["--rtc-max-lateness-ms", "50"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args([*required, *extra])


@unittest.skipIf(Session is None, "needs the workspace policy node and pyarrow on the import path")
class NodeWireTest(unittest.TestCase):
    """The node's real session against this backend through the real runtime."""

    def loop(self, *, rtc, **node):
        self.policy = FakePolicy()
        self.backend = FastWAMBackend(self.policy, rtc=ExecutionRTC(32, ramp_steps=4) if rtc else None)
        self.model = ModelSession(self.backend)
        self.handshake = protocol.parse_handshake(json.loads(json.dumps(self.model.handle({"ping": True}))))
        self.now = T0
        self.session = Session(Config(socket="unused", reset_gap=None, **node),
                               self.handshake.card, clock=lambda: self.now)
        temp = tempfile.TemporaryDirectory()
        self.ring = SharedMemoryRingWriter(temp.name)
        for cleanup in (temp.cleanup, self.ring.close, self.model.close):
            self.addCleanup(cleanup)

    def request(self, value, *, latency_ms=60, **extra):
        """One observation taken 15 ms ago: the node's context, the wire reply and the chunk."""
        image = pa.array([[0] * 18], type=pa.list_(pa.uint8()))
        row = pa.StructArray.from_arrays(
            [pa.array([1]), pa.array([[float(value)] * 16], type=pa.list_(pa.float32())),
             image, image, image, pa.array(["fold the towel"])],
            names=["id", "position", *("camera_" + key for key in CAMERAS), "task_prompt"],
        )
        timestamp = self.now - 15 * MS
        meta = {"timestamp": timestamp, "history_timestamps": [timestamp], "episode_number": 1,
                "episode_attempt_id": "attempt", **extra}
        for key in CAMERAS:
            meta.update({f"camera_{key}.height": 2, f"camera_{key}.width": 3})
        written = self.ring.write(row, meta)
        context = self.session.prepare(1, meta, written.prompt, written.store, written.fields)
        reply = self.model.handle(json.loads(json.dumps(context.wire)))
        # Encoded the way the socket loop encodes it.
        reply = json.loads(json.dumps(reply, default=json_default, allow_nan=False))
        chunk = self.session.complete(context, reply, self.now + latency_ms * MS)
        self.session.sent(chunk)
        return context, reply, chunk

    def executor_adopts(self, context, chunk, *, latency_ms=62):
        """Feed back the plan a real executor would publish for this chunk at 250 Hz."""
        rows = np.asarray(chunk["positions"], dtype=np.float32)
        times = np.asarray(chunk["metadata"]["row_timestamps_ns"], dtype=np.int64)
        received = context.sent_ns + latency_ms * MS
        start = received if times[0] == 0 else int(times[0])
        offsets = times - times[0]
        grid = np.arange(0, int(offsets[-1]) + 1, 4 * MS)
        positions = np.stack([np.interp(grid, offsets, column) for column in rows.T], axis=1)
        self.session.observe_plans([{
            "chunk_id": context.request_id, "positions": positions.tolist(),
            "row_timestamps_ns": (start + grid).tolist(), "start_timestamp_ns": start,
            "sample_chunk_id": context.request_id, "execution_status": "adopted",
            "feedback_timestamp_ns": received, "received_timestamp_ns": received,
        }])
        return start, positions

    def test_card_is_what_the_node_acts_on(self):
        self.loop(rtc=True)
        card = self.handshake.card
        self.assertEqual((card.name, card.action_hz, card.horizon), ("fastwam", 30, 32))
        self.assertTrue(card.wants_prior)
        self.assertFalse(card.wants_timestamp)
        self.assertEqual(card.origin_lag, 0)
        self.assertEqual(card.params, ("denoising_steps", "rtc_ramp_steps", "rtc_ramp_rate"))
        self.assertEqual(self.session.mode, "timed")
        self.loop(rtc=False)
        self.assertFalse(self.handshake.card.wants_prior)
        self.assertEqual(self.session.mode, "aligned")

    def test_the_executed_trajectory_reaches_the_sampler_as_the_prior(self):
        self.loop(rtc=True)
        # First chunk: a fresh start. No prior on the wire, nothing constrained.
        context, reply, chunk = self.request(0.0, denoising_steps=6)
        self.assertTrue(context.restart)
        self.assertNotIn("prior", context.wire)
        self.assertNotIn("t_ns", context.wire["obs"])
        self.assertEqual(context.wire["params"], {"denoising_steps": 6})
        self.assertEqual(np.shape(reply["actions"]), (32, 16))
        self.assertEqual((self.policy.priors, self.policy.used_steps), ([{}], [6]))
        start, executed = self.executor_adopts(context, chunk)

        # Second chunk: the node times the takeover and sends what the arms are doing.
        self.now = start + 300 * MS
        context, reply, chunk = self.request(0.09, rtc_ramp_rate=0)
        self.assertFalse(context.restart)
        prior = np.asarray(context.wire["prior"]["actions"], dtype=np.float32)
        frozen = context.wire["prior"]["frozen"]
        self.assertEqual(frozen, -(-(context.takeover_ns - context.origin_ns) // STEP))
        self.assertEqual(frozen, 3)
        # Row r of the prior is the executed trajectory at the observation time plus r intervals.
        when = context.origin_ns - start + np.arange(len(prior)) * STEP
        expected = np.interp(when, np.arange(len(executed)) * 4 * MS, executed[:, 0])
        np.testing.assert_allclose(prior[:, 0], expected, atol=1e-5)

        # The model froze exactly those rows on exactly that trajectory.
        passed = self.policy.priors[-1]
        np.testing.assert_allclose(passed["action_prior"][: len(prior)], prior)
        np.testing.assert_allclose(passed["action_update_weights"][:7], [0, 0, 0, .25, .5, .75, 1])
        self.assertEqual(reply["debug"]["log"]["rtc"]["frozen_steps"], frozen)
        self.assertEqual(self.policy.used_steps[-1], 10)

        # And the node hands the executor a chunk that takes over at that time.
        meta = chunk["metadata"]
        self.assertEqual(meta["takeover_timestamp_ns"], context.takeover_ns)
        self.assertTrue(meta["based_on_chunk_id"])
        self.assertFalse(meta["reset"])

    def test_aligned_model_gets_no_prior_and_no_undeclared_setting(self):
        self.loop(rtc=False)
        context, reply, _ = self.request(0.0, rtc_ramp_steps=4, cutoff_hz=15)
        self.assertNotIn("params", context.wire)
        self.assertNotIn("prior", context.wire)
        self.assertEqual(len(reply["actions"]), 32)


if __name__ == "__main__":
    unittest.main()
